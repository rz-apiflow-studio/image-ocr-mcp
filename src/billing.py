"""Apify Pay-Per-Event (PPE) billing helper with dual-tier standard/Pro billing & zero-charge error guarantee."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

ChargeCallable = Callable[..., Awaitable[Any]]


class BillingManager:
    """Wraps Apify Actor.charge() for `image-processed` and managed Pro `ai-extraction`.

    - `charge_actor_start()` is a safe no-op by default because Apify's built-in
      `apify-actor-start` charges startup automatically (prevents double-charging).
    - Managed Pro AI mode (`aiExtractionUsed=True` and `aiBillingTier="managed"`):
      charges 1 `ai-extraction` ($0.02) ONLY (does NOT also charge `image-processed`).
    - Standard OCR, BYOK AI mode (`aiBillingTier="byok"`), or graceful fallback to local OCR:
      charges 1 `image-processed` ($0.005) when `status == "ok"`.
    - Errors, corrupt images, decompression bombs, SSRF blocks, and empty images incur 0 charge.
    """

    def __init__(
        self,
        charge_fn: ChargeCallable | None = None,
        *,
        enable_custom_start_event: bool = False,
    ) -> None:
        self._charge_fn = charge_fn
        self._enable_custom_start_event = enable_custom_start_event

    async def _charge(self, event_name: str, count: int = 1) -> bool:
        if count <= 0 or self._charge_fn is None:
            return False
        try:
            await self._charge_fn(event_name=event_name, count=count)
            return True
        except Exception as exc:
            logger.debug("PPE charge skipped for event '%s' (count=%d): %s", event_name, count, exc)
            return False

    async def charge_actor_start(self) -> bool:
        """Safe no-op by default (Apify platform built-in `apify-actor-start` handles startup)."""
        if not self._enable_custom_start_event:
            return False
        return await self._charge("actor-start", count=1)

    async def charge_for_result(self, result: dict[str, Any]) -> dict[str, int]:
        """Apply dual-tier PPE billing based on outcome and AI billing tier."""
        if result.get("status") != "ok":
            return {}

        metadata = result.get("metadata") or {}
        if metadata.get("aiExtractionUsed") is True and metadata.get("aiBillingTier") == "managed":
            if await self._charge("ai-extraction", count=1):
                return {"ai-extraction": 1}
            return {}

        if await self._charge("image-processed", count=1):
            return {"image-processed": 1}
        return {}
