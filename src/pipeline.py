"""Unified image OCR, barcode, heuristic receipt, and optional Gemini 2.5 Flash Pro pipeline."""

from __future__ import annotations

import asyncio
import gc
import os
import time
from pathlib import Path
from typing import Any

from .ai_extractor import AiExtractionError, extract_with_gemini_sync
from .barcode_decoder import decode_barcodes
from .billing import BillingManager
from .image_processor import open_prepared_image
from .models import MAX_FILE_SIZE_BYTES, OcrBaseError, OcrOptions, build_error_result
from .ocr_engine import run_ocr
from .receipt_parser import extract_receipt_fields
from .security import FetchedImage, decode_base64_image_to_tempfile, download_image_to_tempfile


def _resolve_gemini_key(options: OcrOptions) -> tuple[str | None, str | None]:
    """Return `(api_key, billing_tier)` where tier is 'byok', 'managed', or None."""
    if options.gemini_api_key:
        return options.gemini_api_key, "byok"
    env_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key, "managed"
    return None, None


def _append_barcodes_markdown(markdown: str, barcodes: list[dict[str, str]]) -> str:
    if not barcodes:
        return markdown
    bc_lines = ["## Decoded Barcodes / QR Codes"] + [
        f"- **{b['type']}**: `{b['data']}`" for b in barcodes
    ]
    bc_md = "\n".join(bc_lines)
    return f"{markdown}\n\n{bc_md}".strip() if markdown else bc_md


def _process_image_file_sync(file_path: Path, options: OcrOptions) -> dict[str, Any]:
    warnings: list[str] = []
    with open_prepared_image(file_path, auto_preprocess=options.auto_preprocess) as prepared:
        if prepared.was_resized:
            warnings.append(
                f"Image exceeded 3500px long edge and was downscaled to {prepared.width}x{prepared.height} for memory safety."
            )

        barcodes: list[dict[str, str]] = []
        if options.enable_barcode:
            barcodes, bc_warnings = decode_barcodes(prepared.image)
            warnings.extend(bc_warnings)

        # Optional Pro AI Mode (Gemini 2.5 Flash) with graceful fallback to local Tesseract OCR
        if options.ai_structured_mode:
            api_key, billing_tier = _resolve_gemini_key(options)
            if not api_key:
                warnings.append(
                    "aiStructuredMode enabled but no Gemini API key is configured; "
                    "gracefully fell back to local Tesseract OCR (standard billing)."
                )
            else:
                try:
                    ai_res = extract_with_gemini_sync(
                        prepared.image,
                        api_key=api_key,
                        languages=options.languages,
                    )
                    ai_md = ai_res["markdown"]
                    full_md = _append_barcodes_markdown(ai_md, barcodes)
                    has_signal = bool(ai_md or barcodes or any(ai_res["structuredData"].values()))
                    status = "ok" if has_signal else "warning_empty"
                    if not has_signal:
                        warnings.append("No text, structured data, or QR/barcodes detected in image.")

                    word_count = len(ai_md.split()) if ai_md else 0
                    line_count = len([ln for ln in ai_md.splitlines() if ln.strip()]) if ai_md else 0
                    return {
                        "status": status,
                        "text": ai_md,
                        "markdown": full_md,
                        "barcodes": barcodes,
                        "receipt": ai_res["structuredData"] if ai_res["documentType"] in ("receipt", "invoice") else None,
                        "documentType": ai_res["documentType"],
                        "structuredData": ai_res["structuredData"],
                        "extractionMode": ai_res["extractionMode"],
                        "metadata": {
                            "format": prepared.fmt,
                            "width": prepared.width,
                            "height": prepared.height,
                            "wasResized": prepared.was_resized,
                            "languages": options.languages,
                            "averageConfidence": None,
                            "charCount": len(ai_md),
                            "wordCount": word_count,
                            "lineCount": line_count,
                            "barcodeCount": len(barcodes),
                            "aiExtractionUsed": True,
                            "aiBillingTier": billing_tier,
                            "aiModel": ai_res["model"],
                            "warnings": warnings,
                        },
                    }
                except AiExtractionError as exc:
                    warnings.append(
                        f"Gemini Pro extraction unavailable ({exc}); "
                        "gracefully fell back to local Tesseract OCR (no ai-extraction fee charged)."
                    )

        # Standard local Tesseract OCR + optional heuristic receipt fallback
        ocr_res = run_ocr(prepared.ocr_image, languages=options.languages)
        text = ocr_res["text"]
        markdown = _append_barcodes_markdown(ocr_res["markdown"], barcodes)

        receipt: dict[str, Any] | None = None
        if (options.extract_receipt or options.ai_structured_mode) and text:
            receipt = extract_receipt_fields(text)

        has_signal = bool(text or barcodes)
        status = "ok" if has_signal else "warning_empty"
        if not has_signal:
            warnings.append("No text or QR/barcodes detected in image.")

        return {
            "status": status,
            "text": text,
            "markdown": markdown,
            "barcodes": barcodes,
            "receipt": receipt,
            "documentType": None,
            "structuredData": None,
            "extractionMode": "heuristic" if receipt is not None else "local_tesseract",
            "metadata": {
                "format": prepared.fmt,
                "width": prepared.width,
                "height": prepared.height,
                "wasResized": prepared.was_resized,
                "languages": options.languages,
                "averageConfidence": ocr_res["averageConfidence"],
                "charCount": ocr_res["charCount"],
                "wordCount": ocr_res["wordCount"],
                "lineCount": ocr_res["lineCount"],
                "barcodeCount": len(barcodes),
                "aiExtractionUsed": False,
                "aiBillingTier": None,
                "warnings": warnings,
            },
        }


async def _run_on_fetched(
    fetched: FetchedImage,
    *,
    source: str,
    options: OcrOptions,
    start_ts: float,
    billing: BillingManager | None,
) -> dict[str, Any]:
    try:
        core = await asyncio.to_thread(_process_image_file_sync, fetched.path, options)
        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)
        core["metadata"]["processingMs"] = max(0, elapsed_ms)

        result = {
            "source": source,
            "filename": fetched.filename,
            "status": core["status"],
            "text": core["text"],
            "markdown": core["markdown"],
            "barcodes": core["barcodes"],
            "receipt": core["receipt"],
            "documentType": core["documentType"],
            "structuredData": core["structuredData"],
            "extractionMode": core["extractionMode"],
            "metadata": core["metadata"],
            "error": None,
        }
        if billing is not None:
            await billing.charge_for_result(result)
        return result
    finally:
        fetched.cleanup()
        gc.collect()


async def process_url_image(
    url: str,
    *,
    options: OcrOptions | None = None,
    billing: BillingManager | None = None,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
    skip_ssrf_check: bool = False,
) -> dict[str, Any]:
    """Download an image URL (SSRF IP-pinned, <=20MB) and run OCR + barcode + optional AI/receipt extraction."""
    opts = options or OcrOptions()
    start_ts = time.perf_counter()
    source_str = str(url or "").strip()

    try:
        fetched = await download_image_to_tempfile(
            source_str,
            max_bytes=max_bytes,
            timeout_seconds=opts.timeout_seconds,
            skip_ssrf_check=skip_ssrf_check,
        )
        return await _run_on_fetched(
            fetched,
            source=source_str,
            options=opts,
            start_ts=start_ts,
            billing=billing,
        )
    except OcrBaseError as exc:
        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)
        return build_error_result(
            source=source_str,
            filename=source_str.rsplit("/", 1)[-1] or "image",
            error_message=str(exc),
            error_code=exc.code,
            processing_ms=elapsed_ms,
            languages=opts.languages,
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)
        return build_error_result(
            source=source_str,
            filename=source_str.rsplit("/", 1)[-1] or "image",
            error_message=f"Unexpected error: {exc}",
            error_code="unexpected_error",
            processing_ms=elapsed_ms,
            languages=opts.languages,
        )


async def process_base64_image(
    b64_data: str,
    *,
    filename: str = "inline_image.png",
    content_type: str | None = None,
    options: OcrOptions | None = None,
    billing: BillingManager | None = None,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> dict[str, Any]:
    """Decode an inline Base64 image (<=20MB) and run OCR + barcode + optional AI/receipt extraction."""
    opts = options or OcrOptions()
    start_ts = time.perf_counter()
    source_str = f"base64://{filename or 'inline_image.png'}"

    try:
        fetched = decode_base64_image_to_tempfile(
            b64_data,
            filename=filename,
            content_type=content_type,
            max_bytes=max_bytes,
        )
        return await _run_on_fetched(
            fetched,
            source=source_str,
            options=opts,
            start_ts=start_ts,
            billing=billing,
        )
    except OcrBaseError as exc:
        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)
        return build_error_result(
            source=source_str,
            filename=filename or "inline_image.png",
            error_message=str(exc),
            error_code=exc.code,
            processing_ms=elapsed_ms,
            languages=opts.languages,
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)
        return build_error_result(
            source=source_str,
            filename=filename or "inline_image.png",
            error_message=f"Unexpected error: {exc}",
            error_code="unexpected_error",
            processing_ms=elapsed_ms,
            languages=opts.languages,
        )
