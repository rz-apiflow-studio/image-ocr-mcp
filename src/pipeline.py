"""Unified image OCR, barcode, and heuristic receipt extraction pipeline."""

from __future__ import annotations

import asyncio
import gc
import time
from pathlib import Path
from typing import Any

from .barcode_decoder import decode_barcodes
from .billing import BillingManager
from .image_processor import open_prepared_image
from .models import MAX_FILE_SIZE_BYTES, OcrBaseError, OcrOptions, build_error_result
from .ocr_engine import run_ocr
from .receipt_parser import extract_receipt_fields
from .security import FetchedImage, decode_base64_image_to_tempfile, download_image_to_tempfile


def _process_image_file_sync(file_path: Path, options: OcrOptions) -> dict[str, Any]:
    warnings: list[str] = []
    with open_prepared_image(file_path, auto_preprocess=options.auto_preprocess) as prepared:
        if prepared.was_resized:
            warnings.append(
                f"Image exceeded 3500px long edge and was downscaled to {prepared.width}x{prepared.height} for memory safety."
            )

        ocr_res = run_ocr(prepared.ocr_image, languages=options.languages)

        barcodes: list[dict[str, str]] = []
        if options.enable_barcode:
            barcodes, bc_warnings = decode_barcodes(prepared.image)
            warnings.extend(bc_warnings)

        text = ocr_res["text"]
        markdown = ocr_res["markdown"]

        if barcodes:
            bc_lines = ["## Decoded Barcodes / QR Codes"] + [
                f"- **{b['type']}**: `{b['data']}`" for b in barcodes
            ]
            bc_md = "\n".join(bc_lines)
            markdown = f"{markdown}\n\n{bc_md}".strip() if markdown else bc_md

        receipt: dict[str, Any] | None = None
        if options.extract_receipt and text:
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
    """Download an image URL (SSRF IP-pinned, <=20MB) and run OCR + barcode + optional receipt extraction."""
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
    """Decode an inline Base64 image (<=20MB) and run OCR + barcode + optional receipt extraction."""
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
