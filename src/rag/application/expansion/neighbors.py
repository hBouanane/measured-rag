"""Sliding window — hand back the match plus the text either side of it.

Unlike a hierarchy, this has no boundaries to straddle: the passage is centred
on whatever actually matched, so an answer split across two chunks arrives
whole. Adjacent hits describe overlapping passages, so their windows are merged
rather than returned twice.
"""

from dataclasses import dataclass, replace

from rag.domain.models import Chunk, ScoredChunk
from rag.ports.document_store import DocumentStore
from rag.ports.expansion import ContextExpander


class NeighborExpander(ContextExpander):
    def __init__(self, document_store: DocumentStore, window: int = 1) -> None:
        self._document_store = document_store
        self._window = window

    async def expand(self, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        merged = _merge_overlapping(
            [
                _Span(
                    document_id=scored.chunk.document_id,
                    first=scored.chunk.index - self._window,
                    last=scored.chunk.index + self._window,
                    best=scored,
                )
                for scored in candidates
            ]
        )
        expanded: list[ScoredChunk] = []
        for span in merged:
            window = await self._document_store.window(span.document_id, span.first, span.last)
            expanded.append(_stitch(span.best, window))
        return expanded


@dataclass(slots=True)
class _Span:
    document_id: str
    first: int
    last: int
    best: ScoredChunk


def _merge_overlapping(spans: list[_Span]) -> list[_Span]:
    """Fold touching spans together, keeping each merged span at its best rank."""
    merged: list[_Span] = []
    for span in spans:
        overlapping = next(
            (
                existing
                for existing in merged
                if existing.document_id == span.document_id
                and span.first <= existing.last
                and existing.first <= span.last
            ),
            None,
        )
        if overlapping is None:
            merged.append(span)
            continue
        overlapping.first = min(overlapping.first, span.first)
        overlapping.last = max(overlapping.last, span.last)
    return merged


def _stitch(scored: ScoredChunk, window: list[Chunk]) -> ScoredChunk:
    if not window:
        return scored  # the store has not seen this document; the hit still stands
    content = " ".join(chunk.content for chunk in window)
    return ScoredChunk(chunk=replace(scored.chunk, content=content), score=scored.score)
