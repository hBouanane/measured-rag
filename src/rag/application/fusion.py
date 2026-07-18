"""Reciprocal Rank Fusion — rank-based merging, immune to score-scale mismatch."""

from rag.domain.models import ScoredChunk

_RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[ScoredChunk]], k: int = _RRF_K) -> list[ScoredChunk]:
    """Each appearance at rank r contributes 1 / (k + r); returns distinct chunks, best first."""
    # TODO(you): each appearance at rank r adds 1/(k+r); sum per chunk id, sort descending — see
    # LEARNING_PATH.md
    raise NotImplementedError
