"""Find the chunk size and expansion strategy that retrieve best on a corpus.

Chunk size is usually inherited from a tutorial rather than measured, yet it
decides what each vector can mean: too small and a chunk carries a fragment of
an idea, too large and the vector averages several. The only honest way to pick
it is to index the corpus at each size and ask.

Each size needs its own index, so this ingests once per size and then evaluates
every expansion strategy against it — expansion is a query-time choice and
needs no re-indexing.

    uv run python scripts/sweep_chunking.py --data data/ab --golden eval/golden_ab.jsonl
"""

import argparse
import asyncio
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from rag.adapters.qdrant.store import QdrantVectorStore
from rag.adapters.reranking.passthrough import PassthroughReranker
from rag.adapters.storage.sqlite_store import SqliteDocumentStore
from rag.application.expansion.neighbors import NeighborExpander
from rag.application.expansion.none import NoExpansion
from rag.application.expansion.parents import ParentExpander
from rag.application.retrieval import RetrievalService
from rag.config import Settings
from rag.container import build_container
from rag.domain.models import QueryIntent, RoutedQuery
from rag.evaluation.golden import load_golden
from rag.evaluation.metrics import mrr, ndcg_at_k, recall_at_k
from rag.ports.expansion import ContextExpander

CHILD_SIZES = (500, 1000, 1500, 2000)
EXPANSIONS = ("none", "parents", "neighbors")


@dataclass(frozen=True, slots=True)
class Row:
    child_chars: int
    expansion: str
    recall: float
    mrr: float
    ndcg: float
    points: int


def ingest(data: Path, child_chars: int, collection: str, store: Path) -> None:
    """Runs in a subprocess so each index is built by the normal entry point."""
    store.unlink(missing_ok=True)
    environment = {
        "RAG_QDRANT__COLLECTION": collection,
        "RAG_QDRANT__PATH": os.environ.get("RAG_QDRANT__PATH", ""),
        "RAG_DOCUMENT_STORE_PATH": str(store),
        "RAG_CHUNKING__CHILD_CHARS": str(child_chars),
        "RAG_CHUNKING__PARENT_CHARS": str(max(3000, child_chars * 3)),
        "RAG_INGESTION__ENRICHMENT": "metadata",
    }
    subprocess.run(  # noqa: S603
        [sys.executable, "scripts/ingest.py", "--data", str(data)],
        env={**os.environ, **environment},
        check=True,
        capture_output=True,
    )


async def evaluate(
    settings: Settings, collection: str, store: Path, expansion: str, golden: Path, k: int
) -> tuple[float, float, float, int]:
    container = build_container(settings)
    client = container.qdrant_client  # embedded storage allows only one open handle
    embedder = container.services.retrieval._embedder  # noqa: SLF001 - harness
    document_store = SqliteDocumentStore(store)
    expander: ContextExpander = {
        "none": NoExpansion(),
        "parents": ParentExpander(document_store),
        "neighbors": NeighborExpander(document_store, window=1),
    }[expansion]
    retrieval = RetrievalService(
        embedder=embedder,
        vector_store=QdrantVectorStore(
            client,
            collection=collection,
            dimensions=embedder.dimensions,
            search_mode=settings.retrieval.search_mode,
        ),
        reranker=PassthroughReranker(),
        expander=expander,
        first_stage_k=settings.retrieval.first_stage_k,
        rerank_candidates=settings.retrieval.rerank_candidates,
    )
    recalls, mrrs, ndcgs = [], [], []
    try:
        for example in load_golden(golden):
            routed = RoutedQuery(
                original=example.question,
                intent=QueryIntent.LOOKUP,
                sub_queries=(example.question,),
                filters={"company": example.question.partition(":")[0].strip()},
            )
            found = [s.chunk.document_id for s in await retrieval.retrieve(routed, top_k=k)]
            relevant = set(example.relevant_document_ids)
            recalls.append(recall_at_k(relevant, found, k))
            mrrs.append(mrr(relevant, found))
            ndcgs.append(ndcg_at_k(relevant, found, k))
        points = (await client.count(collection)).count
    finally:
        await container.aclose()
    return _mean(recalls), _mean(mrrs), _mean(ndcgs), points


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


async def sweep(data: Path, golden: Path, k: int) -> list[Row]:
    settings = Settings()
    rows: list[Row] = []
    for child_chars in CHILD_SIZES:
        collection = f"sweep_{child_chars}"
        store = Path(f"data/sweep_{child_chars}.sqlite3")
        started = time.perf_counter()
        print(f"indexing at child_chars={child_chars} ...", flush=True)
        ingest(data, child_chars, collection, store)
        print(f"  indexed in {time.perf_counter() - started:.0f}s", flush=True)
        for expansion in EXPANSIONS:
            recall, mean_rr, ndcg, points = await evaluate(
                settings, collection, store, expansion, golden, k
            )
            rows.append(Row(child_chars, expansion, recall, mean_rr, ndcg, points))
            print(f"  {expansion:<10} nDCG@{k} {ndcg:.3f}", flush=True)
    return rows


def report(rows: list[Row], k: int) -> None:
    header = (
        f"{'child_chars':<13}{'expansion':<12}{'recall@k':>10}"
        f"{'MRR':>8}{'nDCG@k':>9}{'points':>9}"
    )
    print(f"\n{header}")
    print("-" * 61)
    for row in rows:
        print(
            f"{row.child_chars:<13}{row.expansion:<12}{row.recall:>10.3f}"
            f"{row.mrr:>8.3f}{row.ndcg:>9.3f}{row.points:>9}"
        )
    best = max(rows, key=lambda r: r.ndcg)
    print(f"\nbest: child_chars={best.child_chars}, expansion={best.expansion} -> {best.ndcg:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ab"))
    parser.add_argument("--golden", type=Path, default=Path("eval/golden_ab.jsonl"))
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    report(asyncio.run(sweep(args.data, args.golden, args.k)), args.k)


if __name__ == "__main__":
    main()
