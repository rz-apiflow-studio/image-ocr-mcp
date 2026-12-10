"""Tests for OCR language validation, Tesseract confidence/Markdown output, and QR/barcode decoding."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from src.barcode_decoder import decode_barcodes
from src.models import ImageValidationError, validate_languages
from src.ocr_engine import run_ocr


def test_language_validation() -> None:
    assert validate_languages("eng") == "eng"
    assert validate_languages("ENG+chi_sim+eng") == "eng+chi_sim"
    assert validate_languages("deu+fra+jpn+kor+rus") == "deu+fra+jpn+kor+rus"

    with pytest.raises(ImageValidationError) as exc:
        validate_languages("eng+klingon")
    assert exc.value.code == "unsupported_language"


def test_run_ocr_computes_confidence_and_markdown(sample_png: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_tsv = {
        "text": ["ACME", "COFFEE", "Total", "$12.50", ""],
        "conf": ["95", "91", "88", "90", "-1"],
        "block_num": [1, 1, 2, 2, 2],
        "par_num": [1, 1, 1, 1, 1],
        "line_num": [1, 1, 1, 1, 1],
    }
    monkeypatch.setattr("src.ocr_engine.pytesseract.image_to_data", lambda *a, **kw: fake_tsv)

    with Image.open(sample_png) as img:
        res = run_ocr(img, languages="eng")

    assert res["text"] == "ACME COFFEE\n\nTotal $12.50"
    assert res["averageConfidence"] == 91.0
    assert res["wordCount"] == 4
    assert res["lineCount"] == 2


def test_barcode_decoder_extracts_qr_and_ean13(sample_png: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeBarcode:
        def __init__(self, b_type: str, data: bytes):
            self.type = b_type
            self.data = data

    fake_pyzbar_mod = types.ModuleType("pyzbar.pyzbar")
    fake_pyzbar_mod.decode = lambda _img: [
        FakeBarcode("QRCODE", b"https://apify.com/apiflow-studio"),
        FakeBarcode("EAN13", b"4006381333931"),
        FakeBarcode("QRCODE", b"https://apify.com/apiflow-studio"),  # duplicate ignored
    ]
    fake_pkg = types.ModuleType("pyzbar")
    fake_pkg.pyzbar = fake_pyzbar_mod
    monkeypatch.setitem(sys.modules, "pyzbar", fake_pkg)
    monkeypatch.setitem(sys.modules, "pyzbar.pyzbar", fake_pyzbar_mod)

    with Image.open(sample_png) as img:
        barcodes, warnings = decode_barcodes(img)

    assert warnings == []
    assert barcodes == [
        {"type": "QRCODE", "data": "https://apify.com/apiflow-studio"},
        {"type": "EAN13", "data": "4006381333931"},
    ]


def test_barcode_decoder_graceful_when_none_found(sample_png: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pyzbar_mod = types.ModuleType("pyzbar.pyzbar")
    fake_pyzbar_mod.decode = lambda _img: []
    fake_pkg = types.ModuleType("pyzbar")
    fake_pkg.pyzbar = fake_pyzbar_mod
    monkeypatch.setitem(sys.modules, "pyzbar", fake_pkg)
    monkeypatch.setitem(sys.modules, "pyzbar.pyzbar", fake_pyzbar_mod)

    with Image.open(sample_png) as img:
        barcodes, warnings = decode_barcodes(img)

    assert barcodes == []
    assert warnings == []
