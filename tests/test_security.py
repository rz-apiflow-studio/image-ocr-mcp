"""Security tests: SSRF defense, IP pinning, redirect limits, and 20MB streaming/Base64 caps."""

from __future__ import annotations

import socket
from contextlib import asynccontextmanager

import pytest
from aiohttp import web

from src.models import DownloadError, FileTooLargeError, InvalidURLError, SSRFBlockedError
from src.security import (
    ValidatedTarget,
    decode_base64_image_to_tempfile,
    download_image_to_tempfile,
    is_forbidden_ip,
    resolve_and_validate_url,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1/img.png",
        "http://localhost/img.png",
        "http://[::1]/img.png",
        "http://10.0.0.1/img.jpg",
        "http://172.16.0.5/img.jpg",
        "http://192.168.1.10/img.webp",
        "http://100.64.0.1/cgnat.png",
        "http://0.0.0.0/zero.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/passwd",
        "ftp://example.com/a.png",
        "gopher://127.0.0.1:6379/_INFO",
    ],
)
async def test_ssrf_blocks_internal_ips_metadata_and_schemes(blocked_url: str) -> None:
    with pytest.raises(SSRFBlockedError):
        await resolve_and_validate_url(blocked_url)


@pytest.mark.parametrize("ip", ["127.0.0.1", "169.254.169.254", "::ffff:127.0.0.1", "::ffff:169.254.169.254", "100.64.5.5"])
def test_is_forbidden_ip(ip: str) -> None:
    assert is_forbidden_ip(ip) is True


@pytest.mark.asyncio
async def test_invalid_url_rejected() -> None:
    with pytest.raises(InvalidURLError):
        await resolve_and_validate_url("https:///no-host.png")


@pytest.mark.asyncio
async def test_ssrf_dns_pinning_eliminates_toctou(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr("src.security.socket.getaddrinfo", fake_getaddrinfo)

    captured: dict = {}

    class FakeResp:
        status_code = 200
        headers = {"content-type": "image/png"}

        async def aiter_bytes(self, chunk_size: int = 65536):
            yield b"fake-png-bytes"

    @asynccontextmanager
    async def fake_stream(self, method, url, headers=None, extensions=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["extensions"] = extensions
        yield FakeResp()

    monkeypatch.setattr("src.security.httpx.AsyncClient.stream", fake_stream)

    fetched = await download_image_to_tempfile("https://cdn.example.com/receipt.png")
    try:
        assert captured["url"] == "https://93.184.216.34/receipt.png"
        assert captured["headers"] == {"Host": "cdn.example.com"}
        assert captured["extensions"] == {"sni_hostname": "cdn.example.com"}
        assert fetched.filename == "receipt.png"
    finally:
        fetched.cleanup()


@pytest.mark.asyncio
async def test_redirect_to_metadata_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    async def redirect_handler(_request: web.Request) -> web.Response:
        raise web.HTTPFound(location="http://169.254.169.254/latest/meta-data/")

    app = web.Application()
    app.router.add_get("/start", redirect_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    real_resolve = resolve_and_validate_url

    async def selective_resolve(url: str) -> ValidatedTarget:
        if url.startswith(f"http://127.0.0.1:{port}/start"):
            return ValidatedTarget(
                url=url,
                scheme="http",
                hostname="127.0.0.1",
                port=port,
                pinned_ip="127.0.0.1",
                host_header=f"127.0.0.1:{port}",
                pinned_url=url,
            )
        return await real_resolve(url)

    monkeypatch.setattr("src.security.resolve_and_validate_url", selective_resolve)

    try:
        with pytest.raises(SSRFBlockedError):
            await download_image_to_tempfile(f"http://127.0.0.1:{port}/start")
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_exceeding_3_redirects_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr("src.security.socket.getaddrinfo", fake_getaddrinfo)

    class FakeLoopRedirect:
        status_code = 302
        headers = {"location": "https://cdn.example.com/hop"}

        async def aiter_bytes(self, chunk_size: int = 65536):
            yield b""

    @asynccontextmanager
    async def fake_stream(self, method, url, headers=None, extensions=None):
        yield FakeLoopRedirect()

    monkeypatch.setattr("src.security.httpx.AsyncClient.stream", fake_stream)

    with pytest.raises(DownloadError, match="Exceeded maximum redirects"):
        await download_image_to_tempfile("https://cdn.example.com/start")


@pytest.mark.asyncio
async def test_streaming_download_blocks_over_20mb_limit() -> None:
    limit_bytes = 128 * 1024

    async def big_stream(_request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "image/png"})
        await resp.prepare(_request)
        for _ in range(6):
            await resp.write(b"X" * 65536)
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/huge.png", big_stream)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        with pytest.raises(FileTooLargeError):
            await download_image_to_tempfile(
                f"http://127.0.0.1:{port}/huge.png",
                max_bytes=limit_bytes,
                skip_ssrf_check=True,
            )
    finally:
        await runner.cleanup()


def test_base64_blocks_over_20mb() -> None:
    oversized_b64 = "A" * (28 * 1024 * 1024)  # ~21 MB decoded > 20 MB cap
    with pytest.raises(FileTooLargeError):
        decode_base64_image_to_tempfile(oversized_b64, filename="huge.png")
