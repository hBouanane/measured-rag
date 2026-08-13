"""Compare retrieval approaches on the golden set: quality and latency, side by side.

Each row is a different architecture, built from the same indexed corpus, so the
numbers attribute quality to design choices rather than to data. The query router
is bypassed: a non-deterministic rewrite would make runs incomparable.

    uv run python scripts/benchmark_retrieval.py --golden eval/golden.jsonl --k 5
"""

import argparse
import asyncio
import time
from dataclasses import dataclass, replace
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from rag.adapters.local.reranker import LocalReranker
from rag.adapters.qdrant.store import QdrantVectorStore, SearchMode
from rag.adapters.reranking.passthrough import PassthroughReranker
from rag.adapters.storage.sqlite_store import SqliteDocumentStore
from rag.application.retrieval import RetrievalService
from rag.config import Settings
from rag.container import build_container
from rag.domain.models import QueryIntent, RoutedQuery
from rag.evaluation.golden import GoldenExample, load_golden
from rag.evaluation.metrics import mrr, ndcg_at_k, recall_at_k
from rag.ports.embeddings import EmbeddingProvider
from rag.ports.reranking import Reranker


@dataclass(frozen=True, slots=True)
class Approach:
    name: str
    search_mode: SearchMode
    expand_to_parents: bool
    rerank: bool
    company_filter: bool = False
    collection: str | None = None  # None = the configured default
    document_store: Path | None = None  # parents must come from the matching ingest


APPROACHES = [
    Approach("dense only (naive RAG)", "dense", False, False),
    Approach("lexical only (BM25)", "sparse", False, False),
    Approach("hybrid + RRF", "hybrid", False, False),
    Approach("hybrid + small-to-big", "hybrid", True, False),
    Approach("hybrid + s2b + rerank", "hybrid", True, True),
    Approach("+ metadata filter", "hybrid", True, True, company_filter=True),
    # Enrichment can make the machinery above counterproductive; these strip it back.
    Approach("dense + filter", "dense", False, False, company_filter=True),
    Approach("dense + s2b + filter", "dense", True, False, company_filter=True),
    Approach("dense + s2b + rerank + filter", "dense", True, True, company_filter=True),
]


@dataclass(frozen=True, slots=True)
class Result:
    name: str
    recall: float
    mrr: float
    ndcg: float
    seconds_per_query: float


async def benchmark(golden_path: Path, k: int, approaches: list[Approach]) -> list[Result]:
    settings = Settings()
    container = build_container(settings)  # builds the embedder and models once
    examples = load_golden(golden_path)
    embedder = container.services.retrieval._embedder  # noqa: SLF001 - harness
    reranker = LocalReranker(model=settings.retrieval.local_rerank_model)

    try:
        return [
            await _score(approach, settings, embedder, reranker, examples, k)
            for approach in approaches
        ]
    finally:
        await container.aclose()


async def _score(
    approach: Approach,
    settings: Settings,
    embedder: EmbeddingProvider,
    reranker: Reranker,
    examples: list[GoldenExample],
    k: int,
) -> Result:
    client = AsyncQdrantClient(url=settings.qdrant.url, timeout=settings.qdrant.timeout_seconds)
    retrieval = RetrievalService(
        embedder=embedder,
        vector_store=QdrantVectorStore(
            client,
            collection=approach.collection or settings.qdrant.collection,
            dimensions=embedder.dimensions,
            search_mode=approach.search_mode,
        ),
        document_store=SqliteDocumentStore(approach.document_store or settings.document_store_path),
        reranker=reranker if approach.rerank else PassthroughReranker(),
        first_stage_k=settings.retrieval.first_stage_k,
        rerank_candidates=settings.retrieval.rerank_candidates,
        expand_to_parents=approach.expand_to_parents,
    )

    recalls, mrrs, ndcgs = [], [], []
    started = time.perf_counter()
    try:
        for example in examples:
            routed = RoutedQuery(
                original=example.question,
                intent=QueryIntent.LOOKUP,
                sub_queries=(example.question,),
                filters=_company_filter(example.question) if approach.company_filter else {},
            )
            results = await retrieval.retrieve(routed, top_k=k)
            retrieved = [scored.chunk.document_id for scored in results]
            relevant = set(example.relevant_document_ids)
            recalls.append(recall_at_k(relevant, retrieved, k))
            mrrs.append(mrr(relevant, retrieved))
            ndcgs.append(ndcg_at_k(relevant, retrieved, k))
    finally:
        await client.close()

    elapsed = time.perf_counter() - started
    return Result(
        name=approach.name,
        recall=_mean(recalls),
        mrr=_mean(mrrs),
        ndcg=_mean(ndcgs),
        seconds_per_query=elapsed / len(examples),
    )


def _company_filter(question: str) -> dict[str, str]:
    """Golden questions are prefixed "TICKER: ..." — stands in for what the router extracts."""
    ticker, _, _ = question.partition(":")
    return {"company": ticker.strip()}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _report(results: list[Result], k: int, examples: int) -> None:
    print(f"\n{examples} questions, top_k={k}\n")
    header = f"{'approach':<26}{'recall@k':>10}{'MRR':>8}{'nDCG@k':>9}{'sec/query':>11}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.name:<26}{r.recall:>10.3f}{r.mrr:>8.3f}{r.ndcg:>9.3f}{r.seconds_per_query:>11.3f}"
        )
    baseline = results[0]
    best = max(results, key=lambda r: r.ndcg)
    print(
        f"\n{best.name} beats {baseline.name} by "
        f"{best.ndcg - baseline.ndcg:+.3f} nDCG@{k} "
        f"({(best.ndcg / baseline.ndcg - 1) * 100:+.0f}%) "
        f"at {best.seconds_per_query - baseline.seconds_per_query:+.3f}s/query"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--compare-collection",
        help="run the same approaches against a second collection (e.g. an enriched index)",
    )
    parser.add_argument(
        "--compare-store",
        type=Path,
        help="parent store written by that collection's ingest",
    )
    args = parser.parse_args()
    approaches = list(APPROACHES)
    if args.compare_collection:
        approaches += [
            replace(
                a,
                name=f"{a.name} [enriched]",
                collection=args.compare_collection,
                document_store=args.compare_store,
            )
            for a in APPROACHES
        ]
    results = asyncio.run(benchmark(args.golden, args.k, approaches))
    _report(results, args.k, len(load_golden(args.golden)))


if __name__ == "__main__":
    main()
