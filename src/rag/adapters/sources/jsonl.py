"""Corpus-agnostic ingestion format: one JSON object per line with id, content, metadata."""

import json
from collections.abc import Iterator
from pathlib import Path

from rag.domain.models import Document
from rag.ports.sources import DocumentSource


class JsonlDirectorySource(DocumentSource):
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def documents(self) -> Iterator[Document]:
        for path in sorted(self._directory.glob("*.jsonl")):
            yield from _read_file(path)


def _read_file(path: Path) -> Iterator[Document]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            yield Document(id=row["id"], content=row["content"], metadata=row.get("metadata", {}))
