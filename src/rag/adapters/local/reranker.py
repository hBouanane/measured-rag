"""On-device cross-encoder reranking — no API, no quota, works offline."""

import asyncio
from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder

from rag.domain.models import ScoredChunk
from rag.ports.reranking import Reranker


class LocalReranker(Reranker):
    """Scores every (query, passage) pair with a small cross-encoder on the CPU.

    Unlike the first-stage embedding search, a cross-encoder reads the query and
    the passage together, which is what makes it precise — and also why it only
    ever runs over the handful of candidates recall already narrowed down to.
    """

    def __init__(
        self, model: str, max_candidate_chars: int = 1500, cache_dir: Path | None = None
    ) -> None:
        self._model = TextCrossEncoder(
            model_name=model, cache_dir=str(cache_dir) if cache_dir else None
        )
        self._max_candidate_chars = max_candidate_chars

    async def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        passages = [c.chunk.embedding_text[: self._max_candidate_chars] for c in candidates]
        scores = await asyncio.to_thread(self._score, query, passages)
        rescored = [
            ScoredChunk(chunk=candidate.chunk, score=float(score))
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        rescored.sort(key=lambda scored: scored.score, reverse=True)
        return rescored[:top_k]

    def _score(self, query: str, passages: list[str]) -> list[float]:
        return list(self._model.rerank(query, passages))
