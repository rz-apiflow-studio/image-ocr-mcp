"""QR Code & Barcode decoder powered by pyzbar (libzbar0)."""

from __future__ import annotations

from typing import Any

from PIL import Image


def decode_barcodes(image: Image.Image) -> tuple[list[dict[str, str]], list[str]]:
    """Decode all QR codes and 1D/2D barcodes from a Pillow image.

    Returns `(barcodes, warnings)`. Never crashes if no barcodes exist or libzbar is unavailable.
    """
    warnings: list[str] = []
    try:
        from pyzbar.pyzbar import decode as zbar_decode
    except Exception as exc:
        warnings.append(f"Barcode decoding skipped (libzbar unavailable): {exc}")
        return [], warnings

    try:
        decoded_objs = zbar_decode(image) or []
    except Exception as exc:
        warnings.append(f"Barcode decoding failed gracefully: {exc}")
        return [], warnings

    results: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for obj in decoded_objs:
        b_type = str(getattr(obj, "type", "UNKNOWN") or "UNKNOWN").upper()
        raw_data = getattr(obj, "data", b"")
        if isinstance(raw_data, bytes):
            text_data = raw_data.decode("utf-8", errors="replace").strip()
        else:
            text_data = str(raw_data).strip()

        if not text_data:
            continue
        key = (b_type, text_data)
        if key not in seen:
            seen.add(key)
            results.append({"type": b_type, "data": text_data})

    return results, warnings
