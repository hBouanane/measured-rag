"""BEIR datasets — the standard corpora retrieval systems publish numbers on.

Loading them exercises the same ingestion path as any other corpus, which is the
point: it shows whether the design generalizes past the one it was tuned on.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from rag.domain.models import Document
from rag.ports.sources import DocumentSource


class BeirCorpus(DocumentSource):
    """Yields a BEIR ``corpus.jsonl``.

    The title is carried as metadata rather than folded into the text, so the
    enrichment strategies decide whether it reaches the embedding — the same
    choice they make for any other corpus.
    """

    def __init__(self, corpus_path: Path) -> None:
        self._corpus_path = corpus_path

    def documents(self) -> Iterator[Document]:
        with self._corpus_path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                title = (row.get("title") or "").strip()
                yield Document(
                    id=row["_id"],
                    content=row["text"],
                    metadata={"title": title} if title else {},
                )


@dataclass(frozen=True, slots=True)
class BeirQueries:
    """Test queries paired with their judged-relevant document ids."""

    queries: dict[str, str]
    relevant: dict[str, set[str]]

    def __len__(self) -> int:
        return len(self.queries)


def load_beir_queries(dataset_dir: Path, split: str = "test") -> BeirQueries:
    """Read ``queries.jsonl`` and ``qrels/<split>.tsv``, keeping only judged queries."""
    relevant: dict[str, set[str]] = {}
    with (dataset_dir / "qrels" / f"{split}.tsv").open(encoding="utf-8") as file:
        next(file)  # header: query-id, corpus-id, score
        for line in file:
            query_id, document_id, score = line.split("\t")
            if int(score) > 0:
                relevant.setdefault(query_id, set()).add(document_id)

    queries: dict[str, str] = {}
    with (dataset_dir / "queries.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["_id"] in relevant:
                queries[row["_id"]] = row["text"]
    return BeirQueries(queries=queries, relevant=relevant)
