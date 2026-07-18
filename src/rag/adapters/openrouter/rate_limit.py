"""Client-side pacing for OpenRouter's account-wide free-tier rate cap.

`:free` models are capped per-account (20 req/min), not per-adapter, so one
limiter must be shared across every embedder/chat/reranker call sharing a key
— otherwise concurrent adapters blow through the cap independently.
"""

import asyncio
import time
from types import TracebackType


class RateLimiter:
    def __init__(self, requests_per_minute: float) -> None:
        self._interval = 60.0 / requests_per_minute
        self._lock = asyncio.Lock()
        self._last_call: float | None = None

    async def __aenter__(self) -> None:
        async with self._lock:
            if self._last_call is not None:
                wait = self._interval - (time.monotonic() - self._last_call)
                if wait > 0:
                    await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None
