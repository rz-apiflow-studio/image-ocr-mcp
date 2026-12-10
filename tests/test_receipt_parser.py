"""Tests for heuristic receipt/invoice extraction and mandatory disclaimer."""

from __future__ import annotations

from src.receipt_parser import HEURISTIC_DISCLAIMER, extract_receipt_fields


def test_extract_us_receipt_fields_and_disclaimer() -> None:
    ocr_text = """
    BLUE BOTTLE COFFEE
    Date: 2026-12-10
    Receipt # INV-2026-8841
    Latte Oat Milk          $6.50
    Almond Croissant        $5.00
    Subtotal                $11.50
    Sales Tax (8.5%)        $0.98
    Grand Total             $12.48
    """
    res = extract_receipt_fields(ocr_text)
    assert res["extractionMode"] == "heuristic"
    assert res["disclaimer"] == HEURISTIC_DISCLAIMER
    assert res["vendor"] == "BLUE BOTTLE COFFEE"
    assert res["date"] == "2026-12-10"
    assert res["invoiceNumber"] == "INV-2026-8841"
    assert res["currency"] == "USD"
    assert res["subtotal"] == 11.50
    assert res["tax"] == 0.98
    assert res["total"] == 12.48
    assert len(res["lineItems"]) == 2
    assert res["lineItems"][0]["description"] == "Latte Oat Milk"


def test_extract_eu_invoice_eur() -> None:
    ocr_text = """
    CLOUD INFRASTRUCTURE GMBH
    Invoice No: EU-99201
    10.12.2026
    Managed Cluster EUR 120.00
    VAT (19%) €22.80
    Total Due €142.80
    """
    res = extract_receipt_fields(ocr_text)
    assert res["extractionMode"] == "heuristic"
    assert res["vendor"] == "CLOUD INFRASTRUCTURE GMBH"
    assert res["invoiceNumber"] == "EU-99201"
    assert res["currency"] == "EUR"
    assert res["tax"] == 22.80
    assert res["total"] == 142.80


def test_extract_empty_receipt_returns_safe_structure() -> None:
    res = extract_receipt_fields("")
    assert res["extractionMode"] == "heuristic"
    assert res["disclaimer"]
    assert res["total"] is None
    assert res["lineItems"] == []
