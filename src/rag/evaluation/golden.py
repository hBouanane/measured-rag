"""The golden set: curated questions with the documents that answer them."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class GoldenExample:
    question: str
    relevant_document_ids: frozenset[str]


def load_golden(path: Path) -> list[GoldenExample]:
    examples: list[GoldenExample] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            examples.append(
                GoldenExample(
                    question=row["question"],
                    relevant_document_ids=frozenset(row["relevant_document_ids"]),
                )
            )
    return examples
