"""Shared constants, options, exceptions, and standardized output builders."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Hard resource limits for 512MB RAM / 0.125 vCPU operation
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_PIXELS = 25_000_000  # 25 MP decompression-bomb limit
MAX_LONG_EDGE_PX = 3500  # Auto-downscale huge photos
MAX_REDIRECTS = 3
DEFAULT_TIMEOUT_SECONDS = 20

SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {"eng", "chi_sim", "deu", "fra", "spa", "por", "ita", "jpn", "kor", "rus"}
)
SUPPORTED_IMAGE_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG", "WEBP", "BMP", "TIFF", "GIF"})


class OcrBaseError(Exception):
    """Base error with machine-readable error code."""

    def __init__(self, message: str, code: str = "ocr_error") -> None:
        super().__init__(message)
        self.code = code


class SSRFBlockedError(OcrBaseError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="ssrf_blocked")


class InvalidURLError(OcrBaseError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="invalid_url")


class FileTooLargeError(OcrBaseError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="file_too_large")


class DownloadError(OcrBaseError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="download_error")


class ImageValidationError(OcrBaseError):
    def __init__(self, message: str, code: str = "invalid_image") -> None:
        super().__init__(message, code=code)


class OcrEngineError(OcrBaseError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="ocr_engine_error")


def validate_languages(raw: str) -> str:
    """Validate and normalize '+'-separated Tesseract language codes against supported Top-10."""
    text = (raw or "eng").strip().lower()
    if not text:
        return "eng"

    parts = [p.strip() for p in text.split("+") if p.strip()]
    if not parts:
        return "eng"

    unsupported = [p for p in parts if p not in SUPPORTED_LANGUAGES]
    if unsupported:
        supported_str = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ImageValidationError(
            f"Unsupported OCR language(s): {', '.join(unsupported)}. Supported: {supported_str}.",
            code="unsupported_language",
        )

    # Deduplicate preserving order
    return "+".join(dict.fromkeys(parts))


@dataclass
class OcrOptions:
    """Configuration options for processing a single image."""

    languages: str = "eng"
    enable_barcode: bool = True
    extract_receipt: bool = False
    auto_preprocess: bool = True
    ai_structured_mode: bool = False
    gemini_api_key: str | None = field(default=None, repr=False)
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        self.languages = validate_languages(self.languages)
        self.timeout_seconds = max(5, min(int(self.timeout_seconds), 60))
        if self.gemini_api_key is not None:
            cleaned = str(self.gemini_api_key).strip()
            self.gemini_api_key = cleaned or None


def normalize_ocr_text(text: str) -> str:
    """Clean OCR output line endings and collapse excessive blank lines."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def build_error_result(
    *,
    source: str,
    filename: str,
    error_message: str,
    error_code: str,
    processing_ms: int,
    languages: str = "eng",
) -> dict[str, Any]:
    """Build a standardized error output record (always 0 PPE charge)."""
    return {
        "source": source,
        "filename": filename,
        "status": "error",
        "errorCode": error_code,
        "text": "",
        "markdown": "",
        "barcodes": [],
        "receipt": None,
        "documentType": None,
        "structuredData": None,
        "extractionMode": None,
        "metadata": {
            "format": "unknown",
            "width": 0,
            "height": 0,
            "wasResized": False,
            "languages": languages,
            "averageConfidence": None,
            "charCount": 0,
            "wordCount": 0,
            "lineCount": 0,
            "barcodeCount": 0,
            "aiExtractionUsed": False,
            "aiBillingTier": None,
            "warnings": [],
            "processingMs": max(0, int(processing_ms)),
        },
        "error": error_message,
    }
