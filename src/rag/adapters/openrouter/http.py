"""One retrying, rate-limited POST shared by every OpenRouter adapter."""

import asyncio
from typing import Any, cast

import httpx

from .rate_limit import RateLimiter

_RETRYABLE = {429, 500, 502, 503, 529}


async def post_json(
    client: httpx.AsyncClient,
    path: str,
    payload: dict[str, Any],
    attempts: int = 3,
    retry_base_delay: float = 1.0,
    rate_limiter: RateLimiter | None = None,
) -> dict[str, Any]:
    delay = retry_base_delay
    for attempt in range(attempts):
        if rate_limiter is not None:
            async with rate_limiter:
                response = await client.post(path, json=payload)
        else:
            response = await client.post(path, json=payload)
        if response.is_success:
            return cast(dict[str, Any], response.json())
        if response.status_code not in _RETRYABLE or attempt == attempts - 1:
            response.raise_for_status()
        await asyncio.sleep(delay)
        delay *= 2
    raise httpx.HTTPError(f"retries exhausted for {path}")
