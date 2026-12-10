"""Tests for Standby HTTP (/health, /ocr) and MCP JSON-RPC (/mcp) endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from aiohttp import web

from src.billing import BillingManager
from src.server import create_app
from tests.conftest import to_base64


def _fake_ok_ocr_result(filename: str) -> dict:
    return {
        "source": f"base64://{filename}",
        "filename": filename,
        "status": "ok",
        "text": "Hello World",
        "markdown": "Hello World",
        "barcodes": [{"type": "QRCODE", "data": "https://apify.com"}],
        "receipt": None,
        "metadata": {
            "format": "png",
            "width": 600,
            "height": 200,
            "wasResized": False,
            "languages": "eng",
            "averageConfidence": 95.0,
            "charCount": 11,
            "wordCount": 2,
            "lineCount": 1,
            "barcodeCount": 1,
            "warnings": [],
            "processingMs": 15,
        },
        "error": None,
    }


@pytest.fixture
async def standby_server():
    events: list[tuple[str, int]] = []

    async def fake_charge(*, event_name: str, count: int = 1) -> None:
        events.append((event_name, count))

    app = create_app(billing=BillingManager(charge_fn=fake_charge))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}", events
    await runner.cleanup()


@pytest.mark.asyncio
async def test_standby_health_and_readiness(standby_server) -> None:
    base_url, _ = standby_server
    async with httpx.AsyncClient() as client:
        r_health = await client.get(f"{base_url}/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ready = await client.get(
            f"{base_url}/",
            headers={"X-Apify-Container-Server-Readiness-Probe": ""},
        )
        assert r_ready.status_code == 200
        assert r_ready.json()["status"] == "ready"


@pytest.mark.asyncio
async def test_standby_ocr_ok_ssrf_and_400_validation(
    standby_server,
    sample_png: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url, _ = standby_server
    monkeypatch.setattr(
        "src.server.process_base64_image",
        lambda *_a, filename="img.png", **_kw: asyncio.sleep(0, result=_fake_ok_ocr_result(filename)),
    )

    async with httpx.AsyncClient() as client:
        r_ok = await client.post(
            f"{base_url}/ocr",
            json={"filename": "sample.png", "base64": to_base64(sample_png), "languages": "eng+chi_sim"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "ok"

        # SSRF rejected with 422
        r_ssrf = await client.post(
            f"{base_url}/ocr",
            json={"url": "http://169.254.169.254/latest/meta-data/"},
        )
        assert r_ssrf.status_code == 422
        assert r_ssrf.json()["errorCode"] == "ssrf_blocked"

        # Invalid numeric timeout -> 400 (never 500)
        r_bad_int = await client.post(
            f"{base_url}/ocr",
            json={"filename": "a.png", "base64": "AAAA", "timeoutSeconds": "abc"},
        )
        assert r_bad_int.status_code == 400

        # Invalid language -> 400
        r_bad_lang = await client.post(
            f"{base_url}/ocr",
            json={"filename": "a.png", "base64": "AAAA", "languages": "unsupported_lang"},
        )
        assert r_bad_lang.status_code == 400


@pytest.mark.asyncio
async def test_standby_payload_too_large_returns_413() -> None:
    app = create_app(client_max_size=512)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        async with httpx.AsyncClient() as client:
            big_body = json.dumps({"filename": "big.png", "base64": "A" * 1024})
            r1 = await client.post(
                f"http://127.0.0.1:{port}/ocr",
                content=big_body,
                headers={"Content-Type": "application/json"},
            )
            assert r1.status_code == 413

            r2 = await client.post(
                f"http://127.0.0.1:{port}/mcp",
                content=big_body,
                headers={"Content-Type": "application/json"},
            )
            assert r2.status_code == 413
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_standby_concurrency_semaphore_limits_to_2(monkeypatch: pytest.MonkeyPatch) -> None:
    active = 0
    peak = 0

    async def slow_ocr(*_args, filename="img.png", **_kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.08)
        active -= 1
        return _fake_ok_ocr_result(filename)

    monkeypatch.setattr("src.server.process_base64_image", slow_ocr)

    app = create_app(max_concurrency=2)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        async with httpx.AsyncClient() as client:
            resps = await asyncio.gather(
                *[
                    client.post(f"http://127.0.0.1:{port}/ocr", json={"filename": f"{i}.png", "base64": "AAAA"})
                    for i in range(5)
                ]
            )
            assert all(r.status_code == 200 for r in resps)
            assert peak <= 2
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_mcp_full_jsonrpc_flow(standby_server, sample_png: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_url, _ = standby_server
    monkeypatch.setattr(
        "src.server.process_base64_image",
        lambda *_a, filename="sample.png", **_kw: asyncio.sleep(0, result=_fake_ok_ocr_result(filename)),
    )

    async with httpx.AsyncClient() as client:
        r_init = await client.post(
            f"{base_url}/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        assert r_init.status_code == 200
        assert r_init.json()["result"]["serverInfo"]["name"] == "image-ocr-mcp"

        r_list = await client.post(
            f"{base_url}/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert r_list.status_code == 200
        assert any(t["name"] == "extract_image_ocr" for t in r_list.json()["result"]["tools"])

        r_call = await client.post(
            f"{base_url}/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "extract_image_ocr",
                    "arguments": {"filename": "sample.png", "base64": to_base64(sample_png)},
                },
            },
        )
        assert r_call.status_code == 200
        call_res = r_call.json()["result"]
        assert call_res["isError"] is False
        parsed = json.loads(call_res["content"][0]["text"])
        assert parsed["text"] == "Hello World"

        r_bad = await client.post(
            f"{base_url}/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "extract_image_ocr",
                    "arguments": {"filename": "a.png", "base64": "AAAA", "timeoutSeconds": True},
                },
            },
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == -32602
