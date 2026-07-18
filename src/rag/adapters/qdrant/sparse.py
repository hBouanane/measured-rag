"""Term-frequency sparse vectors for lexical search.

Only term frequencies are computed here; Qdrant applies IDF server-side
(sparse index ``modifier=idf``), which together gives BM25-style scoring.
Token indices come from a stable hash so ingestion and querying agree
across processes.
"""

import re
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
        # TODO(you): lowercase-tokenize with _TOKEN, drop _STOPWORDS, count term frequencies, map
        # each token to a stable 31-bit index (first 4 bytes of its sha1), and emit index/value
        # lists sorted by index — see LEARNING_PATH.md
        raise NotImplementedError
