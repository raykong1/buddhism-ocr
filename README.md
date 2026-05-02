# Buddhism OCR

Small command-line pipeline for scanned Tibetan Buddhist PDFs:

1. render PDF pages to images,
2. reduce gray background / bleed-through,
3. download BDRC Modern OCR models from Hugging Face,
4. run the `tibetan-ocr-app` Modern OCR pipeline,
5. write page OCR as Markdown.

The `tibetan-ocr-app` directory is used only as implementation reference. The
CLI does not import the standalone app or require its local model files.

## Setup

```bash
uv sync --python 3.11
```

## Convert A PDF To Markdown

```bash
uv run buddhism-ocr run "测试文件-藏文-part-1-5-9.pdf" --output-dir output/modern
```

By default, model files are downloaded from:

```text
BDRC/Norbuketaka_E_v1
BDRC/PhotiLines_v2
```

and cached under:

```text
.hf-cache/hub
```

This writes:

```text
output/modern/测试文件-藏文-part-1-5-9.md
output/modern/rendered/page_0001.png
output/modern/preprocessed/page_0001.png
```

You can choose the Markdown path directly:

```bash
uv run buddhism-ocr modern input.pdf --output output/pages.md
```

## Useful Commands

Only preprocess pages:

```bash
uv run buddhism-ocr preprocess input.pdf --output-dir output/preprocessed
```

OCR an existing folder of page images:

```bash
uv run buddhism-ocr modern output/preprocessed/pages --output output/pages.md
```

Preserve one detected OCR line per Markdown line, matching plain text export
style from the app:

```bash
uv run buddhism-ocr run input.pdf --line-breaks preserve
```

Run from already-cached Hugging Face model files:

```bash
uv run buddhism-ocr run input.pdf --local-files-only
```

Use a local model directory instead of Hugging Face:

```bash
uv run buddhism-ocr run input.pdf \
  --ocr-model-dir tibetan-ocr-app/OCRModels/Modern \
  --line-model-dir tibetan-ocr-app/Models/Lines
```

## Main Options

- `--ocr-repo-id BDRC/Norbuketaka_E_v1`: Hugging Face repo for the Modern OCR model.
- `--line-repo-id BDRC/PhotiLines_v2`: Hugging Face repo for the line detector.
- `--model-cache-dir .hf-cache/hub`: Hugging Face model cache.
- `--local-files-only`: use only models already present in the local cache.
- `--max-side 2048`: longest side for rendered PDF pages.
- `--bleed-strength 0.65`: how strongly to whiten faint background marks.
- `--binarize`: make cleaned pages black and white before OCR.
- `--limit N`: process only the first N pages/images.
- `--k-factor 2.5`: Modern line extraction setting from `ocr_settings.json`.
- `--bbox-tolerance 3.0`: Modern line extraction setting from `ocr_settings.json`.
- `--line-breaks unwrap|preserve`: unwrap physical OCR lines for prose Markdown, or preserve them.
- `--encoding unicode|wylie`: output encoding. Modern defaults to Unicode.
