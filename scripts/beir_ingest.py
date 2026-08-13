"""Index a BEIR dataset through the normal ingestion pipeline.

    uv run python scripts/beir_ingest.py --dataset data/beir/scifact --collection beir_scifact
"""

import argparse
import asyncio
from pathlib import Path

from rag.adapters.sources.beir import BeirCorpus
from rag.config import Settings
from rag.container import build_container


async def run(dataset: Path) -> None:
    container = build_container(Settings())
    try:
        report = await container.services.ingestion.ingest(BeirCorpus(dataset / "corpus.jsonl"))
    finally:
        await container.aclose()
    print(
        f"documents: {report.documents_ingested} ok, {report.documents_failed} failed | "
        f"chunks indexed: {report.chunks_indexed} | parents stored: {report.parents_stored}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/beir/scifact"))
    args = parser.parse_args()
    asyncio.run(run(args.dataset))


if __name__ == "__main__":
    main()
