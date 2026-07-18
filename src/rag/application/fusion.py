"""Reciprocal Rank Fusion — rank-based merging, immune to score-scale mismatch."""

from rag.domain.models import ScoredChunk

_RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[ScoredChunk]], k: int = _RRF_K) -> list[ScoredChunk]:
    """Each appearance at rank r contributes 1 / (k + r); returns distinct chunks, best first."""
    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, ScoredChunk] = {}

    for ranking in rankings:
        for rank, scored in enumerate(ranking, start=1):
            chunk_id = scored.chunk.id
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            chunks_by_id.setdefault(chunk_id, scored)

    ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [
        ScoredChunk(chunk=chunks_by_id[chunk_id].chunk, score=score) for chunk_id, score in ordered
    ]
