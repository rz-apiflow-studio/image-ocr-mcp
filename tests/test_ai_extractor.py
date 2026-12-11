"""Comprehensive offline tests for v0.2 Gemini 2.5 Flash Pro Mode, dual-key routing, PPE billing, fallback & secret safety."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
from aiohttp import web
from PIL import Image

from src.ai_extractor import (
    AI_MAX_OUTPUT_TOKENS,
    AI_TEMPERATURE,
    GEMINI_ENDPOINT,
    AiExtractionError,
    extract_with_gemini_sync,
    prepare_jpeg_for_ai,
)
from src.billing import BillingManager
from src.models import OcrOptions
from src.pipeline import process_base64_image
from src.server import create_app
from tests.conftest import to_base64

_SAMPLE_AI_JSON = {
    "markdown": "# ACME COFFEE\n\n| Item | Amount |\n| --- | --- |\n| Latte | $11.50 |\n| Tax | $1.00 |\n\n**Total: $12.50**",
    "documentType": "receipt",
    "structuredData": {
        "vendor": "ACME COFFEE",
        "date": "2026-12-10",
        "invoiceNumber": "INV-1042",
        "currency": "USD",
        "subtotal": 11.5,
        "tax": 1.0,
        "total": 12.5,
        "lineItems": [{"description": "Latte", "quantity": 1, "amount": 11.5}],
        "tables": [{"headers": ["Item", "Amount"], "rows": [["Latte", "$11.50"], ["Tax", "$1.00"]]}],
    },
}


def test_prepare_jpeg_for_ai_downscales_to_1600px_and_converts_rgb() -> None:
    rgba = Image.new("RGBA", (3200, 1600), color=(255, 255, 255, 255))
    try:
        jpeg_bytes, out_w, out_h = prepare_jpeg_for_ai(rgba)
    finally:
        rgba.close()

    assert out_w == 1600
    assert out_h == 800
    with Image.open(io.BytesIO(jpeg_bytes)) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.mode == "RGB"
        assert decoded.size == (1600, 800)


def test_extract_with_gemini_uses_header_key_and_cost_locked_params(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    class FakeResp:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(_SAMPLE_AI_JSON)}]}}]}

    def fake_post(self, url, headers=None, json=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResp()

    monkeypatch.setattr("src.ai_extractor.httpx.Client.post", fake_post)

    secret_key = "AIzaSyTEST_HEADER_ONLY_KEY"
    with Image.open(sample_png) as img:
        res = extract_with_gemini_sync(img, api_key=secret_key, languages="eng+chi_sim")

    # Key must ONLY be in x-goog-api-key header, NEVER in URL
    assert captured["url"] == GEMINI_ENDPOINT
    assert secret_key not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == secret_key

    # Cost-control generationConfig strictly enforced
    gen_cfg = captured["json"]["generationConfig"]
    assert gen_cfg["temperature"] == AI_TEMPERATURE == 0.0
    assert gen_cfg["maxOutputTokens"] == AI_MAX_OUTPUT_TOKENS == 2048
    assert gen_cfg["responseMimeType"] == "application/json"

    assert res["extractionMode"] == "ai_gemini_flash"
    assert res["documentType"] == "receipt"
    assert res["structuredData"]["total"] == 12.5
    assert res["structuredData"]["vendor"] == "ACME COFFEE"


def test_extract_with_gemini_strips_code_fences_and_normalizes_doctype(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fenced = '```json\n{"markdown": "Hello", "documentType": "weird_type", "structuredData": {"total": 9.99}}\n```'

    class FakeResp:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": fenced}]}}]}

    monkeypatch.setattr("src.ai_extractor.httpx.Client.post", lambda *a, **kw: FakeResp())

    with Image.open(sample_png) as img:
        res = extract_with_gemini_sync(img, api_key="test-key")

    assert res["documentType"] == "general"
    assert res["markdown"] == "Hello"
    assert res["structuredData"]["total"] == 9.99


@pytest.mark.parametrize("status_code,expected_msg", [(429, "429"), (503, "503"), (401, "401")])
def test_extract_with_gemini_http_errors_raise_clean_error(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_msg: str,
) -> None:
    class FakeErrResp:
        pass

    FakeErrResp.status_code = status_code
    monkeypatch.setattr("src.ai_extractor.httpx.Client.post", lambda *a, **kw: FakeErrResp())

    with Image.open(sample_png) as img:
        with pytest.raises(AiExtractionError, match=expected_msg):
            extract_with_gemini_sync(img, api_key="test-key")


def test_extract_with_gemini_timeout_and_bad_json(sample_png: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_timeout(*_a, **_kw):
        raise httpx.ReadTimeout("timeout")

    monkeypatch.setattr("src.ai_extractor.httpx.Client.post", raise_timeout)
    with Image.open(sample_png) as img:
        with pytest.raises(AiExtractionError, match="timed out"):
            extract_with_gemini_sync(img, api_key="test-key")

    class FakeBadJsonResp:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "NOT VALID JSON {{"}]}}]}

    monkeypatch.setattr("src.ai_extractor.httpx.Client.post", lambda *a, **kw: FakeBadJsonResp())
    with Image.open(sample_png) as img:
        with pytest.raises(AiExtractionError, match="not valid JSON"):
            extract_with_gemini_sync(img, api_key="test-key")


def test_api_key_never_leaks_in_repr_or_transport_error(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "AIzaSyULTRA_SECRET_DO_NOT_LEAK_777"
    opts = OcrOptions(ai_structured_mode=True, gemini_api_key=secret)
    assert secret not in repr(opts)

    def raise_leaky_http_error(*_a, **_kw):
        raise httpx.ConnectError(f"Failed connecting with secret {secret}")

    monkeypatch.setattr("src.ai_extractor.httpx.Client.post", raise_leaky_http_error)
    with Image.open(sample_png) as img:
        with pytest.raises(AiExtractionError) as exc_info:
            extract_with_gemini_sync(img, api_key=secret)
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


@pytest.mark.asyncio
async def test_pipeline_managed_pro_mode_charges_only_ai_extraction(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "AIzaSyMANAGED_PLATFORM_KEY_888"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setattr("src.pipeline.decode_barcodes", lambda _img: ([], []))
    monkeypatch.setattr(
        "src.pipeline.extract_with_gemini_sync",
        lambda _img, api_key, languages="eng": {
            "extractionMode": "ai_gemini_flash",
            "model": "gemini-flash-latest",
            "markdown": _SAMPLE_AI_JSON["markdown"],
            "documentType": "receipt",
            "structuredData": _SAMPLE_AI_JSON["structuredData"],
            "aiImageDimensions": {"width": 600, "height": 200},
        },
    )

    charged: list[tuple[str, int]] = []

    async def fake_charge(*, event_name: str, count: int = 1) -> None:
        charged.append((event_name, count))

    res = await process_base64_image(
        to_base64(sample_png),
        filename="receipt.png",
        options=OcrOptions(ai_structured_mode=True),
        billing=BillingManager(charge_fn=fake_charge),
    )

    assert res["status"] == "ok"
    assert res["extractionMode"] == "ai_gemini_flash"
    assert res["documentType"] == "receipt"
    assert res["structuredData"]["total"] == 12.5
    assert res["metadata"]["aiExtractionUsed"] is True
    assert res["metadata"]["aiBillingTier"] == "managed"
    assert secret not in json.dumps(res)
    # Managed Pro charges ONLY `ai-extraction` ($0.02), NEVER double-charged with `image-processed`
    assert charged == [("ai-extraction", 1)]


@pytest.mark.asyncio
async def test_pipeline_byok_pro_mode_charges_only_image_processed(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_secret = "AIzaSyUSER_BYOK_KEY_999"
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyPLATFORM_KEY_IGNORED")
    monkeypatch.setattr("src.pipeline.decode_barcodes", lambda _img: ([], []))

    used_keys: list[str] = []

    def fake_gemini(_img, api_key, languages="eng"):
        used_keys.append(api_key)
        return {
            "extractionMode": "ai_gemini_flash",
            "model": "gemini-flash-latest",
            "markdown": "Invoice #99 Total $50.00",
            "documentType": "invoice",
            "structuredData": {"total": 50.0, "lineItems": [], "tables": []},
            "aiImageDimensions": {"width": 600, "height": 200},
        }

    monkeypatch.setattr("src.pipeline.extract_with_gemini_sync", fake_gemini)

    charged: list[tuple[str, int]] = []

    async def fake_charge(*, event_name: str, count: int = 1) -> None:
        charged.append((event_name, count))

    res = await process_base64_image(
        to_base64(sample_png),
        filename="invoice.png",
        options=OcrOptions(ai_structured_mode=True, gemini_api_key=user_secret),
        billing=BillingManager(charge_fn=fake_charge),
    )

    assert used_keys == [user_secret]
    assert res["status"] == "ok"
    assert res["metadata"]["aiBillingTier"] == "byok"
    assert user_secret not in json.dumps(res)
    # BYOK charges ONLY standard `image-processed` ($0.005), NEVER `ai-extraction`
    assert charged == [("image-processed", 1)]


@pytest.mark.asyncio
async def test_pipeline_managed_pro_429_graceful_fallback_no_ai_charge(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyMANAGED_KEY")
    monkeypatch.setattr("src.pipeline.decode_barcodes", lambda _img: ([], []))

    def raise_429(*_a, **_kw):
        raise AiExtractionError("Gemini API rate-limited (HTTP 429).")

    monkeypatch.setattr("src.pipeline.extract_with_gemini_sync", raise_429)
    monkeypatch.setattr(
        "src.pipeline.run_ocr",
        lambda _img, languages="eng": {
            "text": "ACME COFFEE\nTotal: $12.50",
            "markdown": "ACME COFFEE\nTotal: $12.50",
            "averageConfidence": 92.0,
            "charCount": 25,
            "wordCount": 4,
            "lineCount": 2,
        },
    )

    charged: list[tuple[str, int]] = []

    async def fake_charge(*, event_name: str, count: int = 1) -> None:
        charged.append((event_name, count))

    res = await process_base64_image(
        to_base64(sample_png),
        filename="receipt.png",
        options=OcrOptions(ai_structured_mode=True),
        billing=BillingManager(charge_fn=fake_charge),
    )

    assert res["status"] == "ok"
    assert res["metadata"]["aiExtractionUsed"] is False
    assert res["extractionMode"] == "heuristic"
    assert res["receipt"]["total"] == 12.5
    assert any("429" in w and "fell back" in w.lower() for w in res["metadata"]["warnings"])
    # Fallback MUST charge ONLY basic `image-processed`, NEVER `ai-extraction`
    assert charged == [("image-processed", 1)]


@pytest.mark.asyncio
async def test_pipeline_ai_mode_without_any_key_graceful_fallback(
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.pipeline.decode_barcodes", lambda _img: ([], []))
    monkeypatch.setattr(
        "src.pipeline.run_ocr",
        lambda _img, languages="eng": {
            "text": "Fallback OCR text",
            "markdown": "Fallback OCR text",
            "averageConfidence": 90.0,
            "charCount": 17,
            "wordCount": 3,
            "lineCount": 1,
        },
    )

    charged: list[tuple[str, int]] = []

    async def fake_charge(*, event_name: str, count: int = 1) -> None:
        charged.append((event_name, count))

    res = await process_base64_image(
        to_base64(sample_png),
        filename="doc.png",
        options=OcrOptions(ai_structured_mode=True),
        billing=BillingManager(charge_fn=fake_charge),
    )

    assert res["status"] == "ok"
    assert res["metadata"]["aiExtractionUsed"] is False
    assert any("no gemini api key" in w.lower() for w in res["metadata"]["warnings"])
    assert charged == [("image-processed", 1)]


@pytest.mark.asyncio
async def test_standby_server_ai_mode_params_and_validation() -> None:
    app = create_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        async with httpx.AsyncClient() as client:
            r_list = await client.post(
                f"http://127.0.0.1:{port}/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            props = r_list.json()["result"]["tools"][0]["inputSchema"]["properties"]
            assert "aiStructuredMode" in props
            assert "geminiApiKey" in props

            # Non-string geminiApiKey -> HTTP 400
            r_bad = await client.post(
                f"http://127.0.0.1:{port}/ocr",
                json={"filename": "a.png", "base64": "AAAA", "aiStructuredMode": True, "geminiApiKey": 12345},
            )
            assert r_bad.status_code == 400
    finally:
        await runner.cleanup()


def test_input_schema_marks_gemini_api_key_is_secret() -> None:
    schema = json.loads(
        Path("/Users/zhanglunqi/Antigravity/AutoStudio/actors/image-ocr-mcp/.actor/input_schema.json").read_text(
            encoding="utf-8"
        )
    )
    props = schema["properties"]
    assert props["aiStructuredMode"]["default"] is False
    assert props["geminiApiKey"]["isSecret"] is True
