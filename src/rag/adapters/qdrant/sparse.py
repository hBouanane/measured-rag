"""Term-frequency sparse vectors for lexical search.

Only term frequencies are computed here; Qdrant applies IDF server-side
(sparse index ``modifier=idf``), which together gives BM25-style scoring.
Token indices come from a stable hash so ingestion and querying agree
across processes.
"""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        *("a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from"),
        *("has", "have", "in", "is", "it", "its", "of", "on", "or", "that"),
        *("the", "this", "to", "was", "were", "will", "with"),
    ]
)


@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: list[int]
    values: list[float]


class SparseEncoder:
    def encode(self, text: str) -> SparseVector:
        counts = Counter(_tokens(text))
        pairs = sorted((_index(token), float(count)) for token, count in counts.items())
        return SparseVector(indices=[i for i, _ in pairs], values=[v for _, v in pairs])


def _tokens(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS]


def _index(token: str) -> int:
    digest = hashlib.sha1(token.encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
