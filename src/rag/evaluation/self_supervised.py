"""Probe queries derived from the corpus itself — no labelling, no model calls.

Take a sentence out of a chunk and use it as the query: the chunk it came from
is, by construction, a correct answer. This is the inverse cloze task, and it
turns any corpus into an arbitrarily large evaluation set.

The catch is that a "miss" is not necessarily a failure — a near-duplicate
passage may answer just as well — so misses are worth judging rather than
counting. See ``rag.evaluation.judge``.
"""

import random
import re
from dataclasses import dataclass

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_MIN_QUERY_CHARS = 40
_MAX_QUERY_CHARS = 300


@dataclass(frozen=True, slots=True)
class Probe:
    """A query lifted from a chunk, and the chunk it came from."""

    query: str
    source_chunk_id: str
    source_document_id: str
    remainder: str
    """The chunk with the query sentence removed — what retrieval must match on."""


def build_probes(
    chunks: list[tuple[str, str, str]], count: int, seed: int = 0
) -> list[Probe]:
    """Draw ``count`` probes from ``(chunk_id, document_id, content)`` triples.

    Sampling without replacement keeps one long chunk from dominating the set.
    """
    rng = random.Random(seed)
    candidates = list(chunks)
    rng.shuffle(candidates)

    probes: list[Probe] = []
    for chunk_id, document_id, content in candidates:
        probe = _probe_from(chunk_id, document_id, content, rng)
        if probe is not None:
            probes.append(probe)
        if len(probes) == count:
            break
    return probes


def _probe_from(
    chunk_id: str, document_id: str, content: str, rng: random.Random
) -> Probe | None:
    usable = [s.strip() for s in _SENTENCE.split(content) if _is_usable(s.strip())]
    if len(usable) < 2:
        return None  # a chunk that is one sentence long would be emptied by the probe
    query = rng.choice(usable)
    remainder = " ".join(s for s in usable if s != query)
    return Probe(
        query=query,
        source_chunk_id=chunk_id,
        source_document_id=document_id,
        remainder=remainder,
    )


def _is_usable(sentence: str) -> bool:
    """Skip fragments and table rows — they make queries no system could answer."""
    if not _MIN_QUERY_CHARS <= len(sentence) <= _MAX_QUERY_CHARS:
        return False
    letters = sum(character.isalpha() for character in sentence)
    return letters / len(sentence) > 0.6
