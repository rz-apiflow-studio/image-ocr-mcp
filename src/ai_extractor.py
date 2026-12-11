"""Zero-SDK Gemini 2.5 Flash REST client for Pro multimodal structured extraction."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import httpx
from PIL import Image

from .models import OcrBaseError, normalize_ocr_text

GEMINI_MODEL = "gemini-flash-latest"
GEMINI_ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
AI_MAX_LONG_EDGE_PX = 1600
AI_JPEG_QUALITY = 85
AI_TIMEOUT_SECONDS = 15.0
AI_MAX_OUTPUT_TOKENS = 2048
AI_TEMPERATURE = 0.0

VALID_DOCUMENT_TYPES = frozenset({"receipt", "invoice", "form", "table", "handwritten", "general"})

_EXTRACTION_PROMPT = """Analyze this image and return ONLY a valid JSON object matching this exact structure:
{
  "markdown": "Clean, accurate Markdown transcription of all visible text, tables, and handwriting.",
  "documentType": "one of: receipt, invoice, form, table, handwritten, general",
  "structuredData": {
    "vendor": "string or null",
    "date": "string or null",
    "invoiceNumber": "string or null",
    "currency": "3-letter ISO currency code or null",
    "subtotal": "number or null",
    "tax": "number or null",
    "total": "number or null",
    "lineItems": [{"description": "string", "quantity": "number or null", "amount": "number or null"}],
    "tables": [{"headers": ["string"], "rows": [["string"]]}]
  }
}
Rules:
- Never hallucinate missing numbers or fields; use null or empty arrays when absent.
- Keep markdown faithful to the document layout and preserve tables as GFM Markdown tables.
- Return raw JSON only with no extra commentary."""


class AiExtractionError(OcrBaseError):
    """Raised when Gemini multimodal extraction fails (triggers graceful fallback to local OCR)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="ai_extraction_error")


def _redact_secret(text: str, secret: str) -> str:
    """Ensure API key never appears in any error message or log."""
    if not text:
        return ""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def prepare_jpeg_for_ai(
    image: Image.Image,
    *,
    max_long_edge: int = AI_MAX_LONG_EDGE_PX,
    quality: int = AI_JPEG_QUALITY,
) -> tuple[bytes, int, int]:
    """Convert image to RGB and proportionally downscale to <= 1600px long edge as JPEG(85)."""
    rgb_img = image if image.mode == "RGB" else image.convert("RGB")
    owned_rgb = rgb_img is not image
    resized_img: Image.Image | None = None

    try:
        cur_w, cur_h = rgb_img.size
        long_edge = max(cur_w, cur_h)
        target_img = rgb_img

        if long_edge > max_long_edge:
            scale = max_long_edge / float(long_edge)
            new_size = (max(1, int(round(cur_w * scale))), max(1, int(round(cur_h * scale))))
            resized_img = rgb_img.resize(new_size, Image.Resampling.LANCZOS)
            target_img = resized_img

        out_w, out_h = target_img.size
        buf = io.BytesIO()
        target_img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), out_w, out_h
    finally:
        if resized_img is not None:
            try:
                resized_img.close()
            except Exception:
                pass
        if owned_rgb:
            try:
                rgb_img.close()
            except Exception:
                pass


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _normalize_ai_payload(data: Any, *, width: int, height: int) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise AiExtractionError("Gemini returned non-object JSON payload.")

    markdown = normalize_ocr_text(str(data.get("markdown") or ""))
    doc_type = str(data.get("documentType") or "general").strip().lower()
    if doc_type not in VALID_DOCUMENT_TYPES:
        doc_type = "general"

    raw_sd = data.get("structuredData")
    sd = raw_sd if isinstance(raw_sd, dict) else {}

    structured_data = {
        "vendor": sd.get("vendor"),
        "date": sd.get("date"),
        "invoiceNumber": sd.get("invoiceNumber"),
        "currency": sd.get("currency"),
        "subtotal": sd.get("subtotal"),
        "tax": sd.get("tax"),
        "total": sd.get("total"),
        "lineItems": sd.get("lineItems") if isinstance(sd.get("lineItems"), list) else [],
        "tables": sd.get("tables") if isinstance(sd.get("tables"), list) else [],
    }

    return {
        "extractionMode": "ai_gemini_flash",
        "model": GEMINI_MODEL,
        "markdown": markdown,
        "documentType": doc_type,
        "structuredData": structured_data,
        "aiImageDimensions": {"width": width, "height": height},
    }


def extract_with_gemini_sync(
    image: Image.Image,
    *,
    api_key: str,
    languages: str = "eng",
    timeout_seconds: float = AI_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Call Gemini 2.5 Flash REST API via httpx using x-goog-api-key header (never in URL)."""
    key = (api_key or "").strip()
    if not key:
        raise AiExtractionError("Missing Gemini API key.")

    jpeg_bytes, out_w, out_h = prepare_jpeg_for_ai(image)
    b64_jpeg = base64.b64encode(jpeg_bytes).decode("ascii")

    prompt = _EXTRACTION_PROMPT
    if languages and languages != "eng":
        prompt = f"{_EXTRACTION_PROMPT}\nPrimary language hint: {languages}."

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": b64_jpeg,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": AI_TEMPERATURE,
            "maxOutputTokens": AI_MAX_OUTPUT_TOKENS,
            "responseMimeType": "application/json",
        },
    }

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": key,
    }

    try:
        with httpx.Client(timeout=timeout_seconds, follow_redirects=False) as client:
            resp = client.post(GEMINI_ENDPOINT, headers=headers, json=payload)
    except httpx.TimeoutException:
        raise AiExtractionError(f"Gemini API timed out after {timeout_seconds:.1f}s.")
    except httpx.HTTPError as exc:
        raise AiExtractionError(f"Gemini HTTP transport error: {_redact_secret(str(exc), key)}")

    if resp.status_code == 429:
        raise AiExtractionError("Gemini API rate-limited (HTTP 429).")
    if resp.status_code >= 500:
        raise AiExtractionError(f"Gemini API server error (HTTP {resp.status_code}).")
    if resp.status_code >= 400:
        raise AiExtractionError(f"Gemini API rejected request (HTTP {resp.status_code}).")

    try:
        body = resp.json()
    except Exception as exc:
        raise AiExtractionError(f"Invalid JSON from Gemini API: {_redact_secret(str(exc), key)}")

    candidates = body.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        raise AiExtractionError("Gemini API returned no candidates.")

    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    text_chunks = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")]
    raw_json_str = _strip_json_fences("\n".join(text_chunks))
    if not raw_json_str:
        raise AiExtractionError("Gemini API returned empty text response.")

    try:
        parsed = json.loads(raw_json_str)
    except json.JSONDecodeError as exc:
        raise AiExtractionError(f"Gemini output was not valid JSON: {exc}")

    return _normalize_ai_payload(parsed, width=out_w, height=out_h)
