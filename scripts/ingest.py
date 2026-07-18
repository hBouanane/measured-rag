"""Ingest a JSONL directory into the index — CLI for long runs, same pipeline as POST /ingest.

    uv run python scripts/ingest.py --data data/edgar
"""

import argparse
import asyncio
from pathlib import Path

from rag.adapters.sources.jsonl import JsonlDirectorySource
from rag.config import Settings
from rag.container import build_container


async def run(data_dir: Path) -> None:
    container = build_container(Settings())
    try:
        report = await container.services.ingestion.ingest(JsonlDirectorySource(data_dir))
    finally:
        await container.aclose()
    print(
        f"documents: {report.documents_ingested} ok, {report.documents_failed} failed | "
        f"chunks indexed: {report.chunks_indexed} | parents stored: {report.parents_stored}"
    )
    for document_id in report.failures:
        print(f"  failed: {document_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/edgar"))
    args = parser.parse_args()
    asyncio.run(run(args.data))


if __name__ == "__main__":
    main()
