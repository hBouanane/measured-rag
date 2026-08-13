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

    Only sentences unique to one document are used. Corpora like SEC filings are
    full of mandated boilerplate repeated verbatim by every filer; a query taken
    from that text does not identify the document it came from, so scoring the
    "wrong" document as a miss would measure the probe's ambiguity rather than
    retrieval. Sampling without replacement keeps one chunk from dominating.
    """
    rng = random.Random(seed)
    documents_by_sentence = _documents_by_sentence(chunks)
    candidates = list(chunks)
    rng.shuffle(candidates)

    probes: list[Probe] = []
    for chunk_id, document_id, content in candidates:
        probe = _probe_from(chunk_id, document_id, content, rng, documents_by_sentence)
        if probe is not None:
            probes.append(probe)
        if len(probes) == count:
            break
    return probes


def _documents_by_sentence(chunks: list[tuple[str, str, str]]) -> dict[str, set[str]]:
    documents: dict[str, set[str]] = {}
    for _, document_id, content in chunks:
        for sentence in _sentences(content):
            documents.setdefault(sentence, set()).add(document_id)
    return documents


def _probe_from(
    chunk_id: str,
    document_id: str,
    content: str,
    rng: random.Random,
    documents_by_sentence: dict[str, set[str]],
) -> Probe | None:
    sentences = _sentences(content)
    if len(sentences) < 2:
        return None  # a chunk that is one sentence long would be emptied by the probe
    distinctive = [s for s in sentences if len(documents_by_sentence.get(s, set())) == 1]
    if not distinctive:
        return None
    query = rng.choice(distinctive)
    return Probe(
        query=query,
        source_chunk_id=chunk_id,
        source_document_id=document_id,
        remainder=" ".join(s for s in sentences if s != query),
    )


def _sentences(content: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(content) if _is_usable(s.strip())]


def _is_usable(sentence: str) -> bool:
    """Skip anything that is not flowing prose.

    Extracted filings are full of table rows, headings and page numbers. A query
    built from those asks for a page number rather than for information, and
    scores a miss no retriever could have avoided. Prose survives extraction on
    a single line, so an embedded newline marks a fragment.
    """
    if not _MIN_QUERY_CHARS <= len(sentence) <= _MAX_QUERY_CHARS:
        return False
    if "\n" in sentence:
        return False
    letters = sum(character.isalpha() for character in sentence)
    return letters / len(sentence) > 0.6
