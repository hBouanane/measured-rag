"""Dense embeddings via OpenRouter's OpenAI-compatible /embeddings endpoint."""

from itertools import batched
from operator import itemgetter
from typing import cast

import httpx

from rag.domain.errors import EmbeddingError
from rag.ports.embeddings import EmbeddingProvider

from .http import post_json
from .rate_limit import RateLimiter


class OpenRouterEmbedder(EmbeddingProvider):
    def __init__(
        self,
        client: httpx.AsyncClient,
        model: str,
        dimensions: int,
        batch_size: int = 64,
        attempts: int = 3,
        retry_base_delay: float = 1.0,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._attempts = attempts
        self._retry_base_delay = retry_base_delay
        self._rate_limiter = rate_limiter

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, self._batch_size):
            vectors.extend(await self._embed(list(batch)))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([text])
        return vectors[0]

    async def _embed(self, batch: list[str]) -> list[list[float]]:
        try:
            payload = await post_json(
                self._client,
                "/embeddings",
                {"model": self._model, "input": batch},
                attempts=self._attempts,
                retry_base_delay=self._retry_base_delay,
                rate_limiter=self._rate_limiter,
            )
            rows = sorted(payload["data"], key=itemgetter("index"))
            return [cast(list[float], row["embedding"]) for row in rows]
        except (httpx.HTTPError, KeyError, TypeError) as error:
            raise EmbeddingError(f"embedding failed for batch of {len(batch)}: {error}") from error
