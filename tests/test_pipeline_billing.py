"""End-to-end pipeline & PPE billing tests (0-charge on errors/SSRF/corrupt/empty)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.billing import BillingManager
from src.models import OcrOptions
from src.pipeline import process_base64_image, process_url_image
from tests.conftest import to_base64


@pytest.mark.asyncio
async def test_pipeline_base64_ocr_barcode_receipt_and_billing(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    charged: list[tuple[str, int]] = []

    async def fake_charge(*, event_name: str, count: int = 1) -> None:
        charged.append((event_name, count))

    billing = BillingManager(charge_fn=fake_charge)
    assert await billing.charge_actor_start() is False  # safe no-op by default

    monkeypatch.setattr(
        "src.pipeline.run_ocr",
        lambda _img, languages="eng": {
            "text": "ACME MARKET\n2026-12-10\nInvoice # INV-101\nTotal $25.00",
            "markdown": "ACME MARKET\n2026-12-10\nInvoice # INV-101\nTotal $25.00",
            "averageConfidence": 94.5,
            "charCount": 55,
            "wordCount": 9,
            "lineCount": 4,
        },
    )
    monkeypatch.setattr(
        "src.pipeline.decode_barcodes",
        lambda _img: ([{"type": "QRCODE", "data": "https://acme.example/r/101"}], []),
    )

    res = await process_base64_image(
        to_base64(sample_png),
        filename="receipt.png",
        options=OcrOptions(languages="eng", enable_barcode=True, extract_receipt=True),
        billing=billing,
    )

    assert res["status"] == "ok"
    assert res["metadata"]["averageConfidence"] == 94.5
    assert res["metadata"]["barcodeCount"] == 1
    assert "## Decoded Barcodes / QR Codes" in res["markdown"]
    assert res["receipt"]["extractionMode"] == "heuristic"
    assert res["receipt"]["total"] == 25.0
    assert charged == [("image-processed", 1)]


@pytest.mark.asyncio
async def test_pipeline_empty_ocr_and_no_barcodes_zero_charge(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    charged: list[tuple[str, int]] = []

    async def fake_charge(*, event_name: str, count: int = 1) -> None:
        charged.append((event_name, count))

    monkeypatch.setattr(
        "src.pipeline.run_ocr",
        lambda _img, languages="eng": {
            "text": "",
            "markdown": "",
            "averageConfidence": None,
            "charCount": 0,
            "wordCount": 0,
            "lineCount": 0,
        },
    )
    monkeypatch.setattr("src.pipeline.decode_barcodes", lambda _img: ([], []))

    res = await process_base64_image(
        to_base64(sample_png),
        filename="blank.png",
        billing=BillingManager(charge_fn=fake_charge),
    )
    assert res["status"] == "warning_empty"
    assert charged == []


@pytest.mark.asyncio
async def test_pipeline_ssrf_corrupt_and_empty_file_zero_charge(
    corrupt_image: Path,
    empty_image: Path,
) -> None:
    charged: list[tuple[str, int]] = []

    async def fake_charge(*, event_name: str, count: int = 1) -> None:
        charged.append((event_name, count))

    billing = BillingManager(charge_fn=fake_charge)

    r_ssrf = await process_url_image("http://169.254.169.254/latest/meta-data/", billing=billing)
    assert r_ssrf["status"] == "error"
    assert r_ssrf["errorCode"] == "ssrf_blocked"

    r_corrupt = await process_base64_image(to_base64(corrupt_image), filename="bad.png", billing=billing)
    assert r_corrupt["status"] == "error"
    assert r_corrupt["errorCode"] == "corrupt_image"

    r_empty = await process_base64_image(to_base64(empty_image), filename="empty.png", billing=billing)
    assert r_empty["status"] == "error"
    assert r_empty["errorCode"] == "empty_image"

    assert charged == []
