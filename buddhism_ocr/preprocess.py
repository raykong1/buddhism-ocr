from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from tqdm import tqdm


@dataclass(frozen=True)
class PageImage:
    page_number: int
    path: Path
    width: int
    height: int


def render_pdf_pages(
    pdf_path: Path,
    pages_dir: Path,
    *,
    max_side: int = 1540,
    limit: int | None = None,
) -> list[PageImage]:
    """Render PDF pages to RGB PNGs with the requested longest side."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    page_count = len(doc) if limit is None else min(limit, len(doc))
    rendered: list[PageImage] = []

    for index in tqdm(range(page_count), desc="Rendering PDF pages"):
        page = doc[index]
        scale = max_side / max(page.rect.width, page.rect.height)
        matrix = fitz.Matrix(scale, scale)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        output_path = pages_dir / f"page_{index + 1:04d}.png"
        pixmap.save(output_path)
        rendered.append(
            PageImage(
                page_number=index + 1,
                path=output_path,
                width=pixmap.width,
                height=pixmap.height,
            )
        )

    doc.close()
    return rendered


def reduce_bleed_through(
    image: Image.Image,
    *,
    bleed_strength: float = 0.65,
    background_radius: int = 21,
    binarize: bool = False,
) -> Image.Image:
    """Suppress faint show-through while preserving darker foreground text."""
    rgb = image.convert("RGB")
    gray = ImageOps.grayscale(rgb)

    # Estimate paper/background with a broad blur, then divide it out. This
    # reduces uneven illumination and light ink from the opposite side.
    radius = max(3, int(background_radius))
    if radius % 2 == 0:
        radius += 1
    background = gray.filter(ImageFilter.GaussianBlur(radius=radius))

    foreground = np.asarray(gray).astype(np.float32)
    paper = np.asarray(background).astype(np.float32)
    normalized = foreground / np.maximum(paper, 1.0) * 255.0

    low = float(np.percentile(normalized, 2))
    high = float(np.percentile(normalized, 98))
    if high <= low:
        high = low + 1.0
    normalized = (normalized - low) * 255.0 / (high - low)
    normalized = np.clip(normalized, 0, 255)

    strength = min(1.0, max(0.0, bleed_strength))
    paper_threshold = 210 - (strength * 45)
    ink_core_threshold = 135 - (strength * 25)
    ink_context = _dilate_mask(foreground <= ink_core_threshold, iterations=2)

    # Detached gray marks are usually bleed-through. Keep soft gray edges only
    # when they are close enough to darker foreground ink to be real strokes.
    detached_mark_mask = (normalized < paper_threshold) & ~ink_context
    paper_mask = normalized >= paper_threshold
    normalized[detached_mark_mask | paper_mask] = 255

    if binarize:
        threshold = _otsu_threshold(normalized.astype(np.uint8))
        normalized = np.where(normalized <= threshold, 0, 255)

    cleaned = Image.fromarray(normalized.astype(np.uint8), mode="L")
    cleaned = ImageOps.autocontrast(cleaned, cutoff=0.2)
    return cleaned.convert("RGB")


def _dilate_mask(mask: np.ndarray, *, iterations: int) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    for _ in range(max(0, iterations)):
        image = image.filter(ImageFilter.MaxFilter(3))
    return np.asarray(image) > 0


def preprocess_page_images(
    source_pages: list[PageImage],
    output_dir: Path,
    *,
    bleed_strength: float = 0.65,
    background_radius: int = 21,
    binarize: bool = False,
) -> list[PageImage]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned: list[PageImage] = []

    for page in tqdm(source_pages, desc="Cleaning bleed-through"):
        image = Image.open(page.path)
        cleaned_image = reduce_bleed_through(
            image,
            bleed_strength=bleed_strength,
            background_radius=background_radius,
            binarize=binarize,
        )
        output_path = output_dir / page.path.name
        cleaned_image.save(output_path, optimize=True)
        cleaned.append(
            PageImage(
                page_number=page.page_number,
                path=output_path,
                width=cleaned_image.width,
                height=cleaned_image.height,
            )
        )

    return cleaned


def list_image_pages(input_dir: Path, *, limit: int | None = None) -> list[PageImage]:
    paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
    )
    if limit is not None:
        paths = paths[:limit]

    pages: list[PageImage] = []
    for index, path in enumerate(paths, start=1):
        with Image.open(path) as image:
            width, height = image.size
        pages.append(PageImage(page_number=index, path=path, width=width, height=height))
    return pages


def _otsu_threshold(values: np.ndarray) -> int:
    histogram = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = values.size
    sum_total = np.dot(np.arange(256), histogram)

    sum_background = 0.0
    weight_background = 0.0
    max_variance = -1.0
    threshold = 127

    for level in range(256):
        weight_background += histogram[level]
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break

        sum_background += level * histogram[level]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground
        variance = weight_background * weight_foreground * (
            mean_background - mean_foreground
        ) ** 2

        if variance > max_variance:
            max_variance = variance
            threshold = level

    return threshold
