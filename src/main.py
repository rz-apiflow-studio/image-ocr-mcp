"""Main Apify Actor entrypoint supporting both Batch and Standby HTTP/MCP modes."""

from __future__ import annotations

import asyncio
import gc
import logging
import os
from typing import Any

from apify import Actor

from .billing import BillingManager
from .models import DEFAULT_TIMEOUT_SECONDS, ImageValidationError, OcrOptions, build_error_result
from .pipeline import process_base64_image, process_url_image
from .server import run_standby_server

logger = logging.getLogger(__name__)

DEFAULT_STANDBY_PORT = 4321


def resolve_standby_port() -> int:
    """Resolve Standby server port: ACTOR_STANDBY_PORT -> APIFY_CONTAINER_PORT -> 4321."""
    raw = os.environ.get("ACTOR_STANDBY_PORT") or os.environ.get("APIFY_CONTAINER_PORT")
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return DEFAULT_STANDBY_PORT


async def _run_batch(actor_input: dict[str, Any], billing: BillingManager) -> None:
    urls = actor_input.get("urls") or []
    images = actor_input.get("images") or []

    if isinstance(urls, str):
        urls = [urls]
    if not isinstance(urls, list):
        urls = []
    if not isinstance(images, list):
        images = []

    raw_timeout = actor_input.get("timeoutSeconds", DEFAULT_TIMEOUT_SECONDS)
    try:
        timeout_val = DEFAULT_TIMEOUT_SECONDS if isinstance(raw_timeout, bool) else int(raw_timeout)
    except (ValueError, TypeError):
        timeout_val = DEFAULT_TIMEOUT_SECONDS

    raw_gemini_key = actor_input.get("geminiApiKey")
    gemini_key = str(raw_gemini_key).strip() if isinstance(raw_gemini_key, str) and raw_gemini_key.strip() else None

    try:
        options = OcrOptions(
            languages=str(actor_input.get("languages") or "eng"),
            enable_barcode=bool(actor_input.get("enableBarcode", True)),
            extract_receipt=bool(actor_input.get("extractReceipt", False)),
            auto_preprocess=bool(actor_input.get("autoPreprocess", True)),
            ai_structured_mode=bool(actor_input.get("aiStructuredMode", False)),
            gemini_api_key=gemini_key,
            timeout_seconds=timeout_val,
        )
    except ImageValidationError as exc:
        Actor.log.error("Invalid input options: %s", exc)
        await Actor.push_data(
            build_error_result(
                source="input",
                filename="input",
                error_message=str(exc),
                error_code=exc.code,
                processing_ms=0,
            )
        )
        return

    if not urls and not images:
        Actor.log.warning("No 'urls' or 'images' provided in input. Nothing to process.")
        return

    # Process sequentially in Batch mode to keep peak RAM strictly within 512MB
    for raw_url in urls:
        url = str(raw_url).strip()
        if not url:
            continue
        Actor.log.info("Processing image URL: %s", url)
        result = await process_url_image(url, options=options, billing=billing)
        await Actor.push_data(result)
        gc.collect()

    for idx, item in enumerate(images):
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename") or f"inline_image_{idx + 1}.png")
        b64 = item.get("base64")
        content_type = item.get("contentType")
        Actor.log.info("Processing inline Base64 image: %s", filename)
        result = await process_base64_image(
            "" if b64 is None else str(b64),
            filename=filename,
            content_type=content_type,
            options=options,
            billing=billing,
        )
        await Actor.push_data(result)
        gc.collect()


async def main() -> None:
    """Apify Actor lifecycle entry point."""
    async with Actor:
        billing = BillingManager(charge_fn=Actor.charge)
        await billing.charge_actor_start()

        is_standby = os.environ.get("APIFY_META_ORIGIN", "").upper() == "STANDBY"
        if is_standby:
            port = resolve_standby_port()
            Actor.log.info("Starting Actor in Standby HTTP + MCP mode on port %d", port)
            await run_standby_server(port=port, billing=billing)
        else:
            actor_input = await Actor.get_input() or {}
            await _run_batch(actor_input, billing)


if __name__ == "__main__":
    asyncio.run(main())
