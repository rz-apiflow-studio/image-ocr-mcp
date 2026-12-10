"""Heuristic receipt & invoice field extractor with mandatory disclaimer."""

from __future__ import annotations

import re
from typing import Any

HEURISTIC_DISCLAIMER = (
    "Heuristic regex/rule-based extraction from OCR text. "
    "Always verify vendor, dates, tax, and monetary totals before accounting or financial submission."
)

_DATE_PATTERNS = (
    re.compile(r"\b(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})\b"),
    re.compile(r"\b(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\b"),
    re.compile(
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
        re.IGNORECASE,
    ),
)

_INVOICE_NO_RE = re.compile(
    r"(?:invoice|inv|receipt|order|bill|ref|发票号(?:码)?)\s*(?:no\.?|number|#|:)?\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]{2,31})",
    re.IGNORECASE,
)

_CURRENCY_MAP = (
    ("USD", ("USD", "US$", "$")),
    ("EUR", ("EUR", "€")),
    ("GBP", ("GBP", "£")),
    ("CNY", ("CNY", "RMB", "￥")),
    ("JPY", ("JPY", "¥")),
)

_AMOUNT_RE = r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
_SUBTOTAL_RE = re.compile(rf"(?:sub\s*-?\s*total|小计)\s*[:\-]?\s*(?:[A-Z]{{3}}|[€£$¥￥])?\s*{_AMOUNT_RE}", re.IGNORECASE)
_TAX_RE = re.compile(rf"(?:sales\s*tax|tax|vat|gst|税额)\s*(?:\([^)]*\))?\s*[:\-]?\s*(?:[A-Z]{{3}}|[€£$¥￥])?\s*{_AMOUNT_RE}", re.IGNORECASE)
_TOTAL_RE = re.compile(
    rf"(?:grand\s*total|total\s*due|amount\s*due|balance\s*due|total|合计|总计)\s*[:\-]?\s*(?:[A-Z]{{3}}|[€£$¥￥])?\s*{_AMOUNT_RE}",
    re.IGNORECASE,
)
_LINE_ITEM_RE = re.compile(
    r"^(?P<desc>.+?)\s+(?:[€£$¥￥]|USD|EUR|GBP)?\s*(?P<price>(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})\s*$"
)
_SUMMARY_KEYWORDS = ("subtotal", "sub-total", "tax", "vat", "gst", "total", "balance", "change", "cash", "visa", "mastercard", "paid", "小计", "合计", "总计")


def _parse_money(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return round(float(raw.replace(",", "").strip()), 2)
    except ValueError:
        return None


def _detect_currency(text: str) -> str | None:
    upper = text.upper()
    for code, tokens in _CURRENCY_MAP:
        for tok in tokens:
            if tok in text or tok in upper:
                return code
    return None


def _extract_vendor(lines: list[str]) -> str | None:
    for line in lines[:5]:
        cleaned = line.strip()
        if len(cleaned) < 2 or len(cleaned) > 80:
            continue
        lower = cleaned.lower()
        if any(kw in lower for kw in ("invoice", "receipt", "tax invoice", "date:", "tel:", "phone:")):
            continue
        if re.fullmatch(r"[\d\s\-/:.+#]+", cleaned):
            continue
        return cleaned
    return None


def extract_receipt_fields(text: str) -> dict[str, Any]:
    """Heuristically extract structured receipt/invoice fields from OCR text."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]

    vendor = _extract_vendor(lines)
    currency = _detect_currency(text or "")

    date_val: str | None = None
    for pat in _DATE_PATTERNS:
        m = pat.search(text or "")
        if m:
            date_val = m.group(1).strip()
            break

    inv_match = _INVOICE_NO_RE.search(text or "")
    invoice_number = inv_match.group(1).strip() if inv_match else None

    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    line_items: list[dict[str, Any]] = []

    for line in lines:
        if subtotal is None:
            m_sub = _SUBTOTAL_RE.search(line)
            if m_sub:
                subtotal = _parse_money(m_sub.group(1))
                continue

        if tax is None:
            m_tax = _TAX_RE.search(line)
            if m_tax:
                tax = _parse_money(m_tax.group(1))
                continue

        m_tot = _TOTAL_RE.search(line)
        if m_tot:
            # Prefer the last/grand total occurrence on the receipt
            parsed_tot = _parse_money(m_tot.group(1))
            if parsed_tot is not None:
                total = parsed_tot
            continue

        m_item = _LINE_ITEM_RE.match(line)
        if m_item:
            desc = m_item.group("desc").strip(" .:-")
            price = _parse_money(m_item.group("price"))
            if desc and price is not None and not any(kw in desc.lower() for kw in _SUMMARY_KEYWORDS):
                line_items.append({"description": desc, "amount": price})

    return {
        "extractionMode": "heuristic",
        "disclaimer": HEURISTIC_DISCLAIMER,
        "vendor": vendor,
        "date": date_val,
        "invoiceNumber": invoice_number,
        "currency": currency,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "lineItems": line_items,
    }
