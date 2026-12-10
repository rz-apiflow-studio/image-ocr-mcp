"""Tesseract OCR engine wrapper returning text, Markdown, word/line counts, and average confidence."""

from __future__ import annotations

from typing import Any

import pytesseract
from PIL import Image

from .models import OcrEngineError, normalize_ocr_text


def run_ocr(image: Image.Image, *, languages: str = "eng") -> dict[str, Any]:
    """Run Tesseract OCR on a Pillow image and compute average word confidence."""
    try:
        data = pytesseract.image_to_data(
            image,
            lang=languages,
            config="--oem 1 --psm 3",
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise OcrEngineError(f"Tesseract binary not found: {exc}") from exc
    except pytesseract.TesseractError as exc:
        raise OcrEngineError(f"Tesseract OCR failed for languages '{languages}': {exc}") from exc
    except Exception as exc:
        raise OcrEngineError(f"OCR execution error: {exc}") from exc

    texts = data.get("text") or []
    confs = data.get("conf") or []
    blocks = data.get("block_num") or []
    pars = data.get("par_num") or []
    lines = data.get("line_num") or []

    line_groups: dict[tuple[int, int, int], list[str]] = {}
    valid_confs: list[float] = []
    word_count = 0

    for idx, raw_word in enumerate(texts):
        word = str(raw_word or "").strip()
        if not word:
            continue
        word_count += 1
        key = (
            int(blocks[idx]) if idx < len(blocks) else 0,
            int(pars[idx]) if idx < len(pars) else 0,
            int(lines[idx]) if idx < len(lines) else 0,
        )
        line_groups.setdefault(key, []).append(word)

        if idx < len(confs):
            try:
                c = float(confs[idx])
                if c >= 0:
                    valid_confs.append(c)
            except (ValueError, TypeError):
                pass

    # Group lines by paragraph for clean Markdown output
    paragraphs: dict[tuple[int, int], list[str]] = {}
    for (b_num, p_num, _l_num), words in line_groups.items():
        paragraphs.setdefault((b_num, p_num), []).append(" ".join(words))

    rendered_paragraphs = ["\n".join(p_lines) for p_lines in paragraphs.values() if p_lines]
    clean_text = normalize_ocr_text("\n\n".join(rendered_paragraphs))
    avg_conf = round(sum(valid_confs) / len(valid_confs), 2) if valid_confs else None
    line_count = len([ln for ln in clean_text.splitlines() if ln.strip()]) if clean_text else 0

    return {
        "text": clean_text,
        "markdown": clean_text,
        "averageConfidence": avg_conf,
        "charCount": len(clean_text),
        "wordCount": word_count,
        "lineCount": line_count,
    }
