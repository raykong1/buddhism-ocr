from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from buddhism_ocr.preprocess import (
    PageImage,
    list_image_pages,
    preprocess_page_images,
    render_pdf_pages,
)

DEFAULT_OCR_REPO_ID = "BDRC/Norbuketaka_E_v1"
DEFAULT_LINE_REPO_ID = "BDRC/PhotiLines_v2"


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="buddhism-ocr",
        description="Preprocess scanned Tibetan Buddhist PDFs and run the tibetan-ocr-app Modern OCR pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_preprocess_parser(subparsers)
    add_modern_parser(subparsers, "modern")
    add_modern_parser(subparsers, "run")
    return parser


def add_preprocess_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("preprocess", help="Render a PDF and remove gray bleed-through.")
    parser.add_argument("pdf", type=Path, help="Input PDF path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for cleaned page images.")
    parser.add_argument("--max-side", type=int, default=2048, help="Longest rendered page side in pixels.")
    parser.add_argument("--bleed-strength", type=float, default=0.65, help="Strength of bleed-through removal.")
    parser.add_argument("--background-radius", type=int, default=21, help="Background blur radius.")
    parser.add_argument("--binarize", action="store_true", help="Convert cleaned pages to black and white.")
    parser.add_argument("--limit", type=int, help="Only process the first N pages.")
    parser.set_defaults(func=run_preprocess)


def add_modern_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser], name: str) -> None:
    parser = subparsers.add_parser(
        name,
        help="Convert a PDF or image folder to Markdown with tibetan-ocr-app's Modern pipeline.",
    )
    parser.add_argument("input", type=Path, help="Input PDF, image file, or directory of page images.")
    parser.add_argument("--output", type=Path, help="Markdown output path.")
    parser.add_argument("--output-dir", type=Path, default=Path("output/modern"), help="Working/output directory.")
    parser.add_argument(
        "--ocr-repo-id",
        default=DEFAULT_OCR_REPO_ID,
        help="Hugging Face repo for the Modern OCR model.",
    )
    parser.add_argument(
        "--line-repo-id",
        default=DEFAULT_LINE_REPO_ID,
        help="Hugging Face repo for the Photi line detection model.",
    )
    parser.add_argument(
        "--ocr-model-dir",
        type=Path,
        help="Use a local Modern model directory instead of Hugging Face.",
    )
    parser.add_argument(
        "--line-model-dir",
        type=Path,
        help="Use a local Photi line model directory instead of Hugging Face.",
    )
    parser.add_argument("--model-cache-dir", type=Path, default=Path(".hf-cache/hub"), help="Hugging Face model cache.")
    parser.add_argument("--model-revision", help="Optional Hugging Face revision for both model repos.")
    parser.add_argument("--local-files-only", action="store_true", help="Load Hugging Face models from cache only.")
    parser.add_argument("--max-side", type=int, default=2048, help="Longest rendered PDF page side in pixels.")
    parser.add_argument("--bleed-strength", type=float, default=0.65, help="Strength of bleed-through removal.")
    parser.add_argument("--background-radius", type=int, default=21, help="Background blur radius.")
    parser.add_argument("--binarize", action="store_true", help="Convert cleaned pages to black and white before OCR.")
    parser.add_argument("--limit", type=int, help="Only process the first N pages/images.")
    parser.add_argument("--k-factor", type=float, default=2.5, help="Modern line extraction k-factor.")
    parser.add_argument("--bbox-tolerance", type=float, default=3.0, help="Modern line extraction bbox tolerance.")
    parser.add_argument("--merge-lines", action="store_true", help="Merge detected line chunks before OCR.")
    parser.add_argument(
        "--line-breaks",
        choices=["unwrap", "preserve"],
        default="unwrap",
        help="Write prose Markdown without physical OCR line breaks, or preserve one OCR line per Markdown line.",
    )
    parser.add_argument(
        "--encoding",
        choices=["unicode", "wylie"],
        default="unicode",
        help="Markdown output encoding.",
    )
    parser.set_defaults(func=run_modern)


def run_preprocess(args: argparse.Namespace) -> None:
    raw_dir = args.output_dir / "raw"
    pages_dir = args.output_dir / "pages"
    rendered = render_pdf_pages(args.pdf, raw_dir, max_side=args.max_side, limit=args.limit)
    preprocess_page_images(
        rendered,
        pages_dir,
        bleed_strength=args.bleed_strength,
        background_radius=args.background_radius,
        binarize=args.binarize,
    )
    print(f"Wrote cleaned pages to {pages_dir}")


def run_modern(args: argparse.Namespace) -> None:
    from buddhism_ocr.modern_ocr import (
        Encoding,
        ModernOCRPipeline,
        image_path_to_array,
        load_line_detection_config,
        load_line_detection_config_from_hub,
        load_modern_ocr_config,
        load_modern_ocr_config_from_hub,
        markdown_for_pages,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output or output_dir / f"{args.input.stem}.md"

    if args.ocr_model_dir:
        ocr_config = load_modern_ocr_config(args.ocr_model_dir)
    else:
        ocr_config = load_modern_ocr_config_from_hub(
            args.ocr_repo_id,
            cache_dir=args.model_cache_dir,
            revision=args.model_revision,
            local_files_only=args.local_files_only,
        )

    if args.line_model_dir:
        line_config = load_line_detection_config(args.line_model_dir)
    else:
        line_config = load_line_detection_config_from_hub(
            args.line_repo_id,
            cache_dir=args.model_cache_dir,
            revision=args.model_revision,
            local_files_only=args.local_files_only,
        )
    pipeline = ModernOCRPipeline(ocr_config=ocr_config, line_config=line_config)

    pages = prepare_input_pages(args)
    if not pages:
        raise SystemExit(f"No pages found in {args.input}")

    page_texts = []
    for page in tqdm(pages, desc="Running Modern OCR"):
        image = image_path_to_array(page.path)
        result = pipeline.run_page(
            image,
            k_factor=args.k_factor,
            bbox_tolerance=args.bbox_tolerance,
            merge_lines=args.merge_lines,
            target_encoding=Encoding(args.encoding),
        )
        page_texts.append([line.text for line in result.lines])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown_for_pages(page_texts, line_breaks=args.line_breaks), encoding="utf-8")
    print(f"Wrote Markdown OCR to {output_path}")


def prepare_input_pages(args: argparse.Namespace) -> list[PageImage]:
    input_path = args.input
    if input_path.is_dir():
        return list_image_pages(input_path, limit=args.limit)

    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        raw_dir = args.output_dir / "rendered"
        clean_dir = args.output_dir / "preprocessed"
        rendered = render_pdf_pages(input_path, raw_dir, max_side=args.max_side, limit=args.limit)
        return preprocess_page_images(
            rendered,
            clean_dir,
            bleed_strength=args.bleed_strength,
            background_radius=args.background_radius,
            binarize=args.binarize,
        )

    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
        with Image.open(input_path) as image:
            width, height = image.size
        return [PageImage(page_number=1, path=input_path, width=width, height=height)]

    raise SystemExit(f"Unsupported input type: {input_path}")


if __name__ == "__main__":
    main()
