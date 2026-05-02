from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence
from uuid import UUID, uuid1

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort


DEFAULT_OCR_REPO_ID = "BDRC/Norbuketaka_E_v1"
DEFAULT_LINE_REPO_ID = "BDRC/PhotiLines_v2"


class Encoding(Enum):
    Unicode = "unicode"
    Wylie = "wylie"


class CharsetEncoder(Enum):
    Wylie = "wylie"
    Stack = "stack"


@dataclass(frozen=True)
class BBox:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class Line:
    guid: UUID
    contour: npt.NDArray[np.int32]
    bbox: BBox
    center: tuple[int, int]


@dataclass(frozen=True)
class OCRLine:
    guid: UUID
    text: str
    encoding: Encoding


@dataclass(frozen=True)
class LineDetectionConfig:
    model_file: Path
    patch_size: int


@dataclass(frozen=True)
class OCRModelConfig:
    model_file: Path
    input_width: int
    input_height: int
    input_layer: str
    output_layer: str
    squeeze_channel: bool
    swap_hw: bool
    encoder: CharsetEncoder
    charset: list[str]
    add_blank: bool
    version: str


@dataclass(frozen=True)
class ModernPageResult:
    text: str
    lines: list[OCRLine]
    angle: float


class ModernOCRPipeline:
    """Minimal command-line version of tibetan-ocr-app's Modern line pipeline."""

    def __init__(
        self,
        *,
        ocr_config: OCRModelConfig,
        line_config: LineDetectionConfig,
        providers: Sequence[str] | None = None,
    ) -> None:
        providers = list(providers) if providers is not None else default_execution_providers()
        self.ocr_config = ocr_config
        self.line_config = line_config
        self.line_detector = LineDetection(line_config, providers)
        self.ocr = OCRInference(ocr_config, providers)

        self._converter = None
        if ocr_config.encoder == CharsetEncoder.Wylie:
            import pyewts

            self._converter = pyewts.pyewts()

    def run_page(
        self,
        image: npt.NDArray[np.uint8],
        *,
        k_factor: float = 2.5,
        bbox_tolerance: float = 3.0,
        merge_lines: bool = False,
        target_encoding: Encoding = Encoding.Unicode,
    ) -> ModernPageResult:
        if image is None:
            raise ValueError("Input image is empty")

        line_mask = self.line_detector.predict(image)
        rot_img, rot_mask, line_contours, page_angle = build_raw_line_data(image, line_mask)
        if not line_contours:
            raise RuntimeError("No lines detected")

        filtered_contours = filter_line_contours(rot_mask, line_contours)
        if not filtered_contours:
            raise RuntimeError("No valid lines after filtering")

        line_data = [build_line_data(contour) for contour in filtered_contours]
        sorted_lines, _ = sort_lines_by_threshold(
            rot_mask,
            line_data,
            group_lines=merge_lines,
        )
        line_images = extract_line_images(
            rot_img,
            sorted_lines,
            default_k=k_factor,
            bbox_tolerance=bbox_tolerance,
        )

        ocr_lines: list[OCRLine] = []
        page_text: list[str] = []
        for line_image, line_info in zip(line_images, sorted_lines, strict=True):
            pred = self.ocr.run(line_image).strip().replace("§", " ")
            if self.ocr_config.encoder == CharsetEncoder.Wylie and target_encoding == Encoding.Unicode:
                if self._converter is None:
                    raise RuntimeError("pyewts is required to convert Wylie output to Unicode")
                pred = self._converter.toUnicode(pred)
            elif self.ocr_config.encoder == CharsetEncoder.Stack and target_encoding == Encoding.Wylie:
                if self._converter is None:
                    raise RuntimeError("pyewts is required to convert Unicode output to Wylie")
                pred = self._converter.toWylie(pred)

            ocr_line = OCRLine(guid=line_info.guid, text=pred, encoding=target_encoding)
            ocr_lines.append(ocr_line)
            page_text.append(pred)

        return ModernPageResult(text="\n".join(page_text), lines=ocr_lines, angle=page_angle)


class CTCDecoder:
    def __init__(self, charset: list[str], add_blank: bool) -> None:
        self.charset = charset
        self.add_blank = add_blank
        self.ctc_vocab = charset.copy()
        if add_blank:
            self.ctc_vocab.insert(0, " ")

        try:
            from pyctcdecode import build_ctcdecoder

            self._decoder = build_ctcdecoder(self.ctc_vocab)
        except Exception:
            self._decoder = None

    def decode(self, logits: npt.NDArray[np.float32]) -> str:
        if self._decoder is not None:
            return self._decoder.decode(logits).replace(" ", "")
        return self._greedy_decode(logits)

    def _greedy_decode(self, logits: npt.NDArray[np.float32]) -> str:
        ids = np.argmax(logits, axis=1).tolist()
        pieces: list[str] = []
        last_id: int | None = None
        for token_id in ids:
            if token_id == last_id:
                continue
            last_id = token_id
            if self.add_blank:
                if token_id == 0:
                    continue
                char_index = token_id - 1
            else:
                char_index = token_id
            if 0 <= char_index < len(self.charset):
                pieces.append(self.charset[char_index])
        return "".join(pieces).replace(" ", "")


class LineDetection:
    def __init__(self, config: LineDetectionConfig, providers: Sequence[str]) -> None:
        self.config = config
        self._session = ort.InferenceSession(str(config.model_file), providers=list(providers))
        self._input_layer = self._session.get_inputs()[0].name
        self._output_layer = self._session.get_outputs()[0].name

    def predict(self, image: npt.NDArray[np.uint8], class_threshold: float = 0.9) -> npt.NDArray[np.uint8]:
        _, tiles, y_steps, pad_x, pad_y = preprocess_for_tiling(image, self.config.patch_size)
        image_batch = np.transpose(tiles, axes=[0, 3, 1, 2])
        ort_batch = ort.OrtValue.ortvalue_from_numpy(image_batch)
        prediction = self._session.run_with_ort_values([self._output_layer], {self._input_layer: ort_batch})[0].numpy()
        prediction = np.squeeze(prediction, axis=1)
        prediction = sigmoid(prediction)
        prediction = np.where(prediction > class_threshold, 1.0, 0.0)
        merged = stitch_predictions(prediction, y_steps=y_steps)
        merged = crop_prediction(image, merged, pad_x, pad_y)
        return (merged.astype(np.uint8) * 255)


class OCRInference:
    def __init__(self, config: OCRModelConfig, providers: Sequence[str]) -> None:
        self.config = config
        self._session = ort.InferenceSession(str(config.model_file), providers=list(providers))
        self.decoder = CTCDecoder(config.charset, config.add_blank)

    def run(self, line_image: npt.NDArray[np.uint8], pre_pad: bool = True) -> str:
        if pre_pad:
            line_image = pre_pad_line(line_image)
        line_image = self._prepare_line(line_image)

        if self.config.swap_hw:
            line_image = np.transpose(line_image, axes=[0, 2, 1])

        if not self.config.squeeze_channel:
            line_image = np.expand_dims(line_image, axis=1)

        ort_batch = ort.OrtValue.ortvalue_from_numpy(line_image.astype(np.float32))
        logits = self._session.run_with_ort_values(
            [self.config.output_layer],
            {self.config.input_layer: ort_batch},
        )[0].numpy()
        logits = np.squeeze(logits)
        if logits.shape[0] == len(self.decoder.ctc_vocab):
            logits = np.transpose(logits, axes=[1, 0])
        return self.decoder.decode(logits)

    def _prepare_line(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        line_image = pad_ocr_line(
            image,
            target_width=self.config.input_width,
            target_height=self.config.input_height,
            padding="black",
        )
        line_image = binarize(line_image)
        if len(line_image.shape) == 3:
            line_image = cv2.cvtColor(line_image, cv2.COLOR_RGB2GRAY)
        line_image = line_image.reshape((1, self.config.input_height, self.config.input_width))
        line_image = (line_image / 127.5) - 1.0
        return line_image.astype(np.float32)


def load_modern_ocr_config(model_dir: Path) -> OCRModelConfig:
    config_file = first_existing_file(model_dir, ("model_config.json", "config.json"))
    if config_file is None:
        raise FileNotFoundError(f"Modern OCR config not found in {model_dir}")

    content = json.loads(config_file.read_text(encoding="utf-8"))
    model_file = model_dir / get_onnx_model_name(content)
    ensure_real_model_file(model_file, "Modern OCR model")
    download_onnx_external_data_for_local_file(model_file)

    return build_ocr_model_config(content, model_file)


def load_modern_ocr_config_from_hub(
    repo_id: str = DEFAULT_OCR_REPO_ID,
    *,
    cache_dir: Path | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> OCRModelConfig:
    config_path, repo_files = download_hub_config(
        repo_id,
        ("model_config.json", "config.json"),
        cache_dir=cache_dir,
        revision=revision,
        local_files_only=local_files_only,
    )
    content = json.loads(config_path.read_text(encoding="utf-8"))
    model_name = get_onnx_model_name(content, repo_files=repo_files)
    model_file = hub_download(
        repo_id,
        model_name,
        cache_dir=cache_dir,
        revision=revision,
        local_files_only=local_files_only,
    )
    ensure_real_model_file(model_file, "Modern OCR model")
    download_onnx_external_data_from_hub(
        repo_id,
        model_name,
        repo_files,
        cache_dir=cache_dir,
        revision=revision,
        local_files_only=local_files_only,
    )
    return build_ocr_model_config(content, model_file)


def load_line_detection_config(model_dir: Path) -> LineDetectionConfig:
    config_file = model_dir / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"Line detection config not found: {config_file}")

    content = json.loads(config_file.read_text(encoding="utf-8"))
    model_file = model_dir / get_onnx_model_name(content)
    ensure_real_model_file(model_file, "line detection model")
    download_onnx_external_data_for_local_file(model_file)
    return build_line_detection_config(content, model_file)


def load_line_detection_config_from_hub(
    repo_id: str = DEFAULT_LINE_REPO_ID,
    *,
    cache_dir: Path | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> LineDetectionConfig:
    config_path, repo_files = download_hub_config(
        repo_id,
        ("config.json",),
        cache_dir=cache_dir,
        revision=revision,
        local_files_only=local_files_only,
    )
    content = json.loads(config_path.read_text(encoding="utf-8"))
    model_name = get_onnx_model_name(content, repo_files=repo_files)
    model_file = hub_download(
        repo_id,
        model_name,
        cache_dir=cache_dir,
        revision=revision,
        local_files_only=local_files_only,
    )
    ensure_real_model_file(model_file, "line detection model")
    download_onnx_external_data_from_hub(
        repo_id,
        model_name,
        repo_files,
        cache_dir=cache_dir,
        revision=revision,
        local_files_only=local_files_only,
    )
    return build_line_detection_config(content, model_file)


def build_ocr_model_config(content: dict, model_file: Path) -> OCRModelConfig:
    return OCRModelConfig(
        model_file=model_file,
        input_width=int(content["input_width"]),
        input_height=int(content["input_height"]),
        input_layer=content.get("input_layer", "input"),
        output_layer=content.get("output_layer", "output"),
        squeeze_channel=as_bool(content.get("squeeze_channel_dim", content.get("squeeze_channel", "yes"))),
        swap_hw=as_bool(content.get("swap_hw", "no")),
        encoder=CharsetEncoder(str(content.get("encoder", "wylie")).lower()),
        charset=list(content["charset"]),
        add_blank=as_bool(content.get("add_blank", "yes")),
        version=str(content.get("version", "")),
    )


def build_line_detection_config(content: dict, model_file: Path) -> LineDetectionConfig:
    return LineDetectionConfig(
        model_file=model_file,
        patch_size=int(content.get("patch_size", 512)),
    )


def first_existing_file(directory: Path, names: Sequence[str]) -> Path | None:
    for name in names:
        path = directory / name
        if path.is_file():
            return path
    return None


def get_onnx_model_name(content: dict, *, repo_files: Sequence[str] | None = None) -> str:
    for key in ("onnx-model", "onnx_model", "onnx-file", "onnx_file", "onnx", "model_file", "model"):
        value = content.get(key)
        if isinstance(value, str) and value.endswith(".onnx"):
            return value

    if repo_files is not None:
        onnx_files = sorted(path for path in repo_files if path.endswith(".onnx"))
        if len(onnx_files) == 1:
            return onnx_files[0]
        if onnx_files:
            raise RuntimeError(f"Could not choose one ONNX model from: {', '.join(onnx_files)}")

    raise RuntimeError("Model config does not identify an ONNX model file")


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return bool(value)


def download_hub_config(
    repo_id: str,
    names: Sequence[str],
    *,
    cache_dir: Path | None,
    revision: str | None,
    local_files_only: bool,
) -> tuple[Path, list[str]]:
    if local_files_only:
        for name in names:
            try:
                config_path = hub_download(
                    repo_id,
                    name,
                    cache_dir=cache_dir,
                    revision=revision,
                    local_files_only=True,
                )
                return (
                    config_path,
                    list_snapshot_files(config_path.parent),
                )
            except Exception:
                continue
        raise FileNotFoundError(f"No supported config file found in local cache for Hugging Face repo {repo_id}")

    repo_files = list_hub_files(
        repo_id,
        cache_dir=cache_dir,
        revision=revision,
        local_files_only=local_files_only,
    )
    for name in names:
        if name in repo_files:
            return (
                hub_download(
                    repo_id,
                    name,
                    cache_dir=cache_dir,
                    revision=revision,
                    local_files_only=local_files_only,
                ),
                repo_files,
            )
    raise FileNotFoundError(f"No supported config file found in Hugging Face repo {repo_id}")


def list_hub_files(
    repo_id: str,
    *,
    cache_dir: Path | None,
    revision: str | None,
    local_files_only: bool,
) -> list[str]:
    from huggingface_hub import list_repo_files

    return list(
        list_repo_files(
            repo_id,
            revision=revision,
            token=False,
        )
    )


def list_snapshot_files(snapshot_dir: Path) -> list[str]:
    return sorted(
        str(path.relative_to(snapshot_dir))
        for path in snapshot_dir.rglob("*")
        if path.is_file()
    )


def hub_download(
    repo_id: str,
    filename: str,
    *,
    cache_dir: Path | None,
    revision: str | None,
    local_files_only: bool,
) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id,
            filename,
            cache_dir=str(cache_dir) if cache_dir else None,
            revision=revision,
            local_files_only=local_files_only,
            token=False,
        )
    )


def download_onnx_external_data_from_hub(
    repo_id: str,
    model_name: str,
    repo_files: Sequence[str],
    *,
    cache_dir: Path | None,
    revision: str | None,
    local_files_only: bool,
) -> None:
    filenames = external_data_filenames(model_name, repo_files) if repo_files else [f"{model_name}.data"]
    for filename in filenames:
        try:
            hub_download(
                repo_id,
                filename,
                cache_dir=cache_dir,
                revision=revision,
                local_files_only=local_files_only,
            )
        except Exception:
            if filename != f"{model_name}.data":
                raise


def download_onnx_external_data_for_local_file(model_file: Path) -> None:
    expected = model_file.with_name(f"{model_file.name}.data")
    if not expected.exists():
        return


def external_data_filenames(model_name: str, repo_files: Sequence[str]) -> list[str]:
    model_path = Path(model_name)
    candidates = []
    for filename in repo_files:
        path = Path(filename)
        if path.name == f"{model_path.name}.data" and path.parent == model_path.parent:
            candidates.append(filename)
        elif path.parent == model_path.parent and path.name.startswith(f"{model_path.name}."):
            candidates.append(filename)
    return sorted(candidates)


def ensure_real_model_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")

    with path.open("rb") as file:
        prefix = file.read(64)
    if prefix.startswith(b"version https://git-lfs.github.com/spec"):
        raise RuntimeError(
            f"{label} at {path} is a Git LFS pointer, not the model data. "
            "Install Git LFS and fetch the model, or pass a directory containing the real ONNX file."
        )


def image_path_to_array(path: Path) -> npt.NDArray[np.uint8]:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def markdown_for_pages(page_texts: Sequence[Sequence[str] | str], *, line_breaks: str = "unwrap") -> str:
    pages = [format_page_text(page_text, line_breaks=line_breaks) for page_text in page_texts]
    return "\n\n---\n\n".join(text.rstrip() for text in pages).rstrip() + "\n"


def format_page_text(page_text: Sequence[str] | str, *, line_breaks: str = "unwrap") -> str:
    if isinstance(page_text, str):
        lines = page_text.splitlines()
    else:
        lines = list(page_text)

    cleaned = [line.strip() for line in lines if line.strip()]
    if line_breaks == "preserve":
        return "\n".join(cleaned)
    if line_breaks == "unwrap":
        return join_wrapped_lines(cleaned)
    raise ValueError(f"Unsupported line break mode: {line_breaks}")


def join_wrapped_lines(lines: Sequence[str]) -> str:
    if not lines:
        return ""

    text = lines[0]
    for line in lines[1:]:
        text += wrap_separator(text, line)
        text += line
    return text


def wrap_separator(left: str, right: str) -> str:
    if not left or not right:
        return ""

    left_char = left[-1]
    right_char = right[0]
    if left_char.isspace() or right_char.isspace():
        return ""
    if left_char in {"་", "༌", "།", "༎", "༏", "༐", "༑", "༔", "(", "[", "{"}:
        return ""
    if right_char in {"་", "༌", "།", "༎", "༏", "༐", "༑", "༔", ")", "]", "}", ",", ".", ";", ":"}:
        return ""
    if is_tibetan_text_char(left_char) and is_tibetan_text_char(right_char):
        return "་"
    if left_char.isalnum() and right_char.isalnum():
        return " "
    return ""


def is_tibetan_text_char(char: str) -> bool:
    return "\u0f00" <= char <= "\u0fff" and char not in {"་", "༌", "།", "༎", "༏", "༐", "༑", "༔"}


def sigmoid(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    x = np.clip(x, -80.0, 80.0)
    return 1 / (1 + np.exp(-x))


def default_execution_providers() -> list[str]:
    available = ort.get_available_providers()
    if "CPUExecutionProvider" in available:
        return ["CPUExecutionProvider"]
    return available


def resize_to_height(image: npt.NDArray[np.uint8], target_height: int) -> tuple[npt.NDArray[np.uint8], float]:
    scale_ratio = target_height / image.shape[0]
    resized = cv2.resize(
        image,
        (int(image.shape[1] * scale_ratio), target_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return resized, scale_ratio


def resize_to_width(image: npt.NDArray[np.uint8], target_width: int) -> tuple[npt.NDArray[np.uint8], float]:
    scale_ratio = target_width / image.shape[1]
    resized = cv2.resize(
        image,
        (target_width, int(image.shape[0] * scale_ratio)),
        interpolation=cv2.INTER_LINEAR,
    )
    return resized, scale_ratio


def get_paddings(image: npt.NDArray[np.uint8], patch_size: int = 512) -> tuple[int, int]:
    max_x = math.ceil(image.shape[1] / patch_size) * patch_size
    max_y = math.ceil(image.shape[0] / patch_size) * patch_size
    return max_x - image.shape[1], max_y - image.shape[0]


def pad_image(
    image: npt.NDArray[np.uint8],
    pad_x: int,
    pad_y: int,
    pad_value: int = 0,
) -> npt.NDArray[np.uint8]:
    return np.pad(
        image,
        pad_width=((0, pad_y), (0, pad_x), (0, 0)),
        mode="constant",
        constant_values=pad_value,
    )


def preprocess_for_tiling(
    image: npt.NDArray[np.uint8],
    patch_size: int = 512,
    clamp_width: int = 4096,
    clamp_height: int = 2048,
    clamp_size: bool = True,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32], int, int, int]:
    if clamp_size and image.shape[1] > image.shape[0] and image.shape[1] > clamp_width:
        image, _ = resize_to_width(image, clamp_width)
    elif clamp_size and image.shape[0] > image.shape[1] and image.shape[0] > clamp_height:
        image, _ = resize_to_height(image, clamp_height)
    elif image.shape[0] < patch_size:
        image, _ = resize_to_height(image, patch_size)

    pad_x, pad_y = get_paddings(image, patch_size)
    padded = pad_image(image, pad_x, pad_y, pad_value=255)
    patches, y_steps = tile_image(padded, patch_size)
    patches = [normalize(binarize(patch)) for patch in patches]
    return padded, np.array(patches), y_steps, pad_x, pad_y


def tile_image(padded_img: npt.NDArray[np.uint8], patch_size: int = 512) -> tuple[list[npt.NDArray[np.uint8]], int]:
    x_steps = int(padded_img.shape[1] / patch_size)
    y_steps = int(padded_img.shape[0] / patch_size)
    y_splits = np.split(padded_img, y_steps, axis=0)
    patches = [np.split(split, x_steps, axis=1) for split in y_splits]
    return [patch for row in patches for patch in row], y_steps


def stitch_predictions(prediction: npt.NDArray[np.float32], y_steps: int) -> npt.NDArray[np.float32]:
    pred_y_split = np.split(prediction, y_steps, axis=0)
    x_slices = [np.hstack(row) for row in pred_y_split]
    return np.vstack(x_slices)


def crop_prediction(
    image: npt.NDArray[np.uint8],
    prediction: npt.NDArray[np.float32],
    pad_x: int,
    pad_y: int,
) -> npt.NDArray[np.float32]:
    x_lim = prediction.shape[1] - pad_x
    y_lim = prediction.shape[0] - pad_y
    prediction = prediction[:y_lim, :x_lim]
    return cv2.resize(prediction, dsize=(image.shape[1], image.shape[0]))


def normalize(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    image = image.astype(np.float32)
    image /= 255.0
    return image


def binarize(img: npt.NDArray[np.uint8], adaptive: bool = True, block_size: int = 51, c: int = 13) -> npt.NDArray[np.uint8]:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if adaptive:
        bw = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c,
        )
    else:
        _, bw = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)


def rotate_from_angle(image: npt.NDArray[np.uint8], angle: float) -> npt.NDArray[np.uint8]:
    rows, cols = image.shape[:2]
    rot_matrix = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    return cv2.warpAffine(image, rot_matrix, (cols, rows), borderValue=(0, 0, 0))


def get_contours(image: npt.NDArray[np.uint8]) -> Sequence[npt.NDArray[np.int32]]:
    contours, _ = cv2.findContours(image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def optimize_contour(contour: npt.NDArray[np.int32], e: float = 0.001) -> npt.NDArray[np.int32]:
    epsilon = e * cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, epsilon, True)


def generate_guid(clock_seq: int) -> UUID:
    return uuid1(clock_seq=clock_seq)


def build_line_data(contour: npt.NDArray[np.int32], optimize: bool = True) -> Line:
    if optimize:
        contour = optimize_contour(contour)
    x, y, w, h = cv2.boundingRect(contour)
    bbox = BBox(x, y, w, h)
    return Line(
        guid=generate_guid(clock_seq=23),
        contour=contour,
        bbox=bbox,
        center=(x + (w // 2), y + (h // 2)),
    )


def get_rotation_angle_from_lines(
    line_mask: npt.NDArray[np.uint8],
    max_angle: float = 5.0,
) -> float:
    contours, _ = cv2.findContours(line_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    mask_threshold = (line_mask.shape[0] * line_mask.shape[1]) * 0.001
    contours = [contour for contour in contours if cv2.contourArea(contour) > mask_threshold]
    angles = [cv2.minAreaRect(contour)[2] for contour in contours]
    low_angles = [angle for angle in angles if abs(angle) != 0.0 and angle < max_angle]
    high_angles = [angle for angle in angles if abs(angle) != 90.0 and angle > (90 - max_angle)]

    if len(low_angles) > len(high_angles) and low_angles:
        return float(np.mean(low_angles))
    if high_angles:
        return float(-(90 - np.mean(high_angles)))
    return 0.0


def build_raw_line_data(
    image: npt.NDArray[np.uint8],
    line_mask: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8], list[npt.NDArray[np.int32]], float]:
    if len(line_mask.shape) == 3:
        line_mask = cv2.cvtColor(line_mask, cv2.COLOR_RGB2GRAY)

    angle = get_rotation_angle_from_lines(line_mask)
    rot_mask = rotate_from_angle(line_mask, angle)
    rot_img = rotate_from_angle(image, angle)
    line_contours = [contour for contour in get_contours(rot_mask) if cv2.contourArea(contour) > 10]
    return rot_img, cv2.cvtColor(rot_mask, cv2.COLOR_GRAY2RGB), line_contours, angle


def filter_line_contours(
    image: npt.NDArray[np.uint8],
    line_contours: Sequence[npt.NDArray[np.int32]],
    threshold: float = 0.01,
) -> list[npt.NDArray[np.int32]]:
    filtered = []
    for contour in line_contours:
        _, _, width, height = cv2.boundingRect(contour)
        if width > image.shape[1] * threshold and height > 10:
            filtered.append(contour)
    return filtered


def get_line_threshold(line_prediction: npt.NDArray[np.uint8], slice_width: int = 20) -> float:
    if len(line_prediction.shape) == 3:
        line_prediction = cv2.cvtColor(line_prediction, cv2.COLOR_RGB2GRAY)

    x, y, w, h = cv2.boundingRect(line_prediction)
    x_steps = (w // slice_width) // 2
    bbox_numbers = []
    for step in range(1, x_steps + 1):
        x_offset = x_steps * step
        line_slice = line_prediction[y : y + h, x + x_offset : x + x_offset + slice_width]
        contours, _ = cv2.findContours(line_slice, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        bbox_numbers.append((len(contours), contours))

    sorted_list = sorted(bbox_numbers, key=lambda item: item[0], reverse=True)
    if not sorted_list:
        return 0.0

    n_contours, contours = sorted_list[0]
    if n_contours == 0:
        return 0.0

    y_points = []
    for contour in contours:
        _, contour_y, _, contour_h = cv2.boundingRect(contour)
        y_points.append(contour_y + (contour_h // 2))
    if not y_points:
        return 0.0
    return float(np.median(y_points) // n_contours)


def sort_bbox_centers(bbox_centers: list[tuple[int, int]], line_threshold: float = 20) -> list[list[tuple[int, int]]]:
    if not bbox_centers:
        return []

    sorted_bbox_centers = []
    tmp_line: list[tuple[int, int]] = []
    for center in bbox_centers:
        if tmp_line:
            mean_y = np.mean([point[1] for point in tmp_line])
            if abs(mean_y - center[1]) > line_threshold:
                tmp_line.sort(key=lambda point: point[0])
                sorted_bbox_centers.append(tmp_line.copy())
                tmp_line.clear()
        tmp_line.append(center)

    if tmp_line:
        tmp_line.sort(key=lambda point: point[0])
        sorted_bbox_centers.append(tmp_line)
    return list(reversed(sorted_bbox_centers))


def group_line_chunks(sorted_bbox_centers: list[list[tuple[int, int]]], lines: list[Line]) -> list[Line]:
    new_line_data: list[Line] = []
    for bbox_centers in sorted_bbox_centers:
        if len(bbox_centers) > 1:
            contour_stack = []
            for center in bbox_centers:
                for line_data in lines:
                    if center == line_data.center:
                        contour_stack.append(line_data.contour)
                        break

            stacked_contour = cv2.convexHull(np.vstack(contour_stack))
            x, y, w, h = cv2.boundingRect(stacked_contour)
            bbox = BBox(x, y, w, h)
            new_line_data.append(
                Line(
                    guid=generate_guid(clock_seq=23),
                    contour=stacked_contour,
                    bbox=bbox,
                    center=(bbox.x + (bbox.w // 2), bbox.y + (bbox.h // 2)),
                )
            )
        else:
            for center in bbox_centers:
                for line_data in lines:
                    if center == line_data.center:
                        new_line_data.append(line_data)
                        break
    return new_line_data


def sort_lines_by_threshold(
    line_mask: npt.NDArray[np.uint8],
    lines: list[Line],
    threshold: int = 20,
    calculate_threshold: bool = True,
    group_lines: bool = True,
) -> tuple[list[Line], float]:
    bbox_centers = [line.center for line in lines]
    line_threshold = get_line_threshold(line_mask) if calculate_threshold else threshold
    sorted_centers = sort_bbox_centers(bbox_centers, line_threshold=line_threshold)

    if group_lines:
        return group_line_chunks(sorted_centers, lines), line_threshold

    flattened = [center for row in sorted_centers for center in row]
    sorted_lines = []
    for center in flattened:
        for line in lines:
            if center == line.center:
                sorted_lines.append(line)
                break
    return sorted_lines, line_threshold


def mask_n_crop(image: npt.NDArray[np.uint8], mask: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    image = image.astype(np.uint8)
    mask = mask.astype(np.uint8)
    if len(image.shape) == 2:
        image = np.expand_dims(image, axis=-1)

    image_masked = cv2.bitwise_and(image, image, mask=mask)
    image_masked = np.delete(image_masked, np.where(~image_masked.any(axis=1))[0], axis=0)
    image_masked = np.delete(image_masked, np.where(~image_masked.any(axis=0))[0], axis=1)
    return image_masked


def extract_line(
    image: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
    bbox_h: int,
    k_factor: float = 1.2,
) -> npt.NDArray[np.uint8]:
    k_size = max(1, int(bbox_h * k_factor))
    morph_rect = cv2.getStructuringElement(
        shape=cv2.MORPH_RECT,
        ksize=(k_size, int(k_size * k_factor)),
    )
    dilated_mask = cv2.dilate(mask, kernel=morph_rect, iterations=1)
    return mask_n_crop(image, dilated_mask)


def get_line_image(
    image: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
    bbox_h: int,
    bbox_tolerance: float = 2.5,
    k_factor: float = 1.2,
) -> tuple[npt.NDArray[np.uint8], float]:
    tmp_k = k_factor
    line_img = extract_line(image, mask, bbox_h, k_factor=tmp_k)
    attempts = 0
    while line_img.shape[0] > bbox_h * bbox_tolerance and attempts < 10:
        tmp_k -= 0.1
        if tmp_k <= 0.1:
            break
        line_img = extract_line(image, mask, bbox_h, k_factor=tmp_k)
        attempts += 1
    return line_img, tmp_k


def extract_line_images(
    image: npt.NDArray[np.uint8],
    line_data: list[Line],
    default_k: float = 1.7,
    bbox_tolerance: float = 3,
) -> list[npt.NDArray[np.uint8]]:
    current_k = default_k
    line_images = []
    for line in line_data:
        _, _, _, h = cv2.boundingRect(line.contour)
        tmp_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        cv2.drawContours(tmp_mask, [line.contour], -1, (255, 255, 255), -1)
        line_img, adapted_k = get_line_image(
            image,
            tmp_mask,
            h,
            bbox_tolerance=bbox_tolerance,
            k_factor=current_k,
        )
        line_images.append(line_img)
        if current_k != adapted_k:
            current_k = adapted_k
    return line_images


def pre_pad_line(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    h, _, channels = image.shape
    patch = np.ones(shape=(h, h, channels), dtype=np.uint8) * 255
    return np.hstack([patch, image, patch])


def pad_to_width(
    img: npt.NDArray[np.uint8],
    target_width: int,
    target_height: int,
    padding: str,
) -> npt.NDArray[np.uint8]:
    _, width, channels = img.shape
    tmp_img, _ = resize_to_width(img, target_width)
    height = tmp_img.shape[0]
    middle = (target_height - height) // 2
    fill = 255 if padding == "white" else 0
    upper_stack = np.full((middle, target_width, channels), fill, dtype=np.uint8)
    lower_stack = np.full((target_height - height - middle, target_width, channels), fill, dtype=np.uint8)
    return np.vstack([upper_stack, tmp_img, lower_stack])


def pad_to_height(
    img: npt.NDArray[np.uint8],
    target_width: int,
    target_height: int,
    padding: str,
) -> npt.NDArray[np.uint8]:
    height, _, channels = img.shape
    tmp_img, _ = resize_to_height(img, target_height)
    width = tmp_img.shape[1]
    middle = (target_width - width) // 2
    fill = 255 if padding == "white" else 0
    left_stack = np.full((target_height, middle, channels), fill, dtype=np.uint8)
    right_stack = np.full((target_height, target_width - width - middle, channels), fill, dtype=np.uint8)
    return np.hstack([left_stack, tmp_img, right_stack])


def pad_ocr_line(
    img: npt.NDArray[np.uint8],
    target_width: int = 3000,
    target_height: int = 80,
    padding: str = "black",
) -> npt.NDArray[np.uint8]:
    width_ratio = target_width / img.shape[1]
    height_ratio = target_height / img.shape[0]
    if width_ratio < height_ratio:
        out_img = pad_to_width(img, target_width, target_height, padding)
    else:
        out_img = pad_to_height(img, target_width, target_height, padding)
    return cv2.resize(out_img, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
