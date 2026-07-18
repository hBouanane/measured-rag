"""Minimal EDGAR HTTP client honoring the SEC's rate limit and User-Agent rules."""

import asyncio
import time
from typing import Any, cast

import httpx


class EdgarClient:
    def __init__(self, user_agent: str, requests_per_second: float = 8.0) -> None:
        self._client = httpx.AsyncClient(
            headers={"User-Agent": user_agent}, timeout=60.0, follow_redirects=True
        )
        self._interval = 1.0 / requests_per_second
        self._lock = asyncio.Lock()
        self._last_request = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def company_ciks(self) -> dict[str, int]:
        data = await self._get_json("https://www.sec.gov/files/company_tickers.json")
        return {row["ticker"]: int(row["cik_str"]) for row in data.values()}

    async def submissions(self, cik: int) -> dict[str, Any]:
        return await self._get_json(f"https://data.sec.gov/submissions/CIK{cik:010}.json")

    async def filing_html(self, cik: int, accession: str, primary_document: str) -> str:
        folder = accession.replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{primary_document}"
        return (await self._get(url)).text

    async def _get_json(self, url: str) -> dict[str, Any]:
        return cast(dict[str, Any], (await self._get(url)).json())

    async def _get(self, url: str) -> httpx.Response:
        async with self._lock:
            wait = self._interval - (time.monotonic() - self._last_request)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request = time.monotonic()
        response = await self._client.get(url)
        response.raise_for_status()
        return response
