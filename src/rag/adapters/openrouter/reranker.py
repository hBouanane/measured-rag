"""Dedicated reranking via OpenRouter's /rerank endpoint (Cohere Rerank family)."""

import logging

import httpx

from rag.domain.models import ScoredChunk
from rag.ports.reranking import Reranker

from .http import post_json
from .rate_limit import RateLimiter

logger = logging.getLogger(__name__)


class OpenRouterReranker(Reranker):
    def __init__(
        self,
        client: httpx.AsyncClient,
        model: str,
        max_candidate_chars: int = 1500,
        attempts: int = 3,
        retry_base_delay: float = 1.0,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._max_candidate_chars = max_candidate_chars
        self._attempts = attempts
        self._retry_base_delay = retry_base_delay
        self._rate_limiter = rate_limiter

    async def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        payload = {
            "model": self._model,
            "query": query,
            "documents": [c.chunk.embedding_text[: self._max_candidate_chars] for c in candidates],
            "top_n": top_k,
        }
        try:
            data = await post_json(
                self._client,
                "/rerank",
                payload,
                attempts=self._attempts,
                retry_base_delay=self._retry_base_delay,
                rate_limiter=self._rate_limiter,
            )
            results = data["results"]
        except (httpx.HTTPError, KeyError, TypeError) as error:
            logger.warning("rerank failed (%s), keeping first-stage order", error)
            return candidates[:top_k]

        reranked = [
            ScoredChunk(chunk=candidates[r["index"]].chunk, score=float(r["relevance_score"]))
            for r in results
            if 0 <= r["index"] < len(candidates)
        ]
        return reranked[:top_k]
