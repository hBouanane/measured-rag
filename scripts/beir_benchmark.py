"""Score this system on a BEIR dataset and place it against published systems.

BEIR is the standard suite retrieval papers report on, so the number here is
directly comparable to numbers other people publish — unlike a benchmark built
from one's own corpus, which can only be compared to itself.

    uv run python scripts/beir_benchmark.py --dataset data/beir/scifact --collection beir_scifact
"""

import argparse
import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from rag.adapters.local.reranker import LocalReranker
from rag.adapters.qdrant.store import QdrantVectorStore, SearchMode
from rag.adapters.reranking.passthrough import PassthroughReranker
from rag.adapters.sources.beir import load_beir_queries
from rag.application.expansion.none import NoExpansion
from rag.application.retrieval import RetrievalService
from rag.config import Settings
from rag.container import build_container
from rag.domain.models import QueryIntent, RoutedQuery
from rag.evaluation.metrics import mrr, ndcg_at_k, recall_at_k
from rag.ports.reranking import Reranker

# nDCG@10 as published in the BEIR paper and on the MTEB leaderboard.
PUBLISHED: dict[str, dict[str, float]] = {
    "scifact": {
        "BM25 (Anserini)": 0.665,
        "DPR": 0.318,
        "ANCE": 0.507,
        "TAS-B": 0.643,
        "ColBERT": 0.671,
        "SPLADEv2": 0.693,
        "bge-small-en-v1.5 (whole doc)": 0.713,
    },
    "nfcorpus": {
        "BM25 (Anserini)": 0.325,
        "DPR": 0.189,
        "ANCE": 0.237,
        "TAS-B": 0.319,
        "ColBERT": 0.305,
        "SPLADEv2": 0.334,
        "bge-small-en-v1.5 (whole doc)": 0.343,
    },
}


@dataclass(frozen=True, slots=True)
class Variant:
    name: str
    search_mode: SearchMode
    rerank_model: str | None = None
    first_stage_k: int = 40


MINILM_6 = "Xenova/ms-marco-MiniLM-L-6-v2"
MINILM_12 = "Xenova/ms-marco-MiniLM-L-12-v2"
BGE_BASE = "BAAI/bge-reranker-base"

VARIANTS = [
    Variant("ours: dense", "dense"),
    Variant("ours: sparse", "sparse"),
    Variant("ours: hybrid", "hybrid"),
    # Reranking is quadratic in candidates and cross-encoders are slow on CPU:
    # 30 candidates keeps a full sweep to minutes rather than an hour.
    Variant("ours: dense + MiniLM-L6", "dense", MINILM_6, first_stage_k=30),
    Variant("ours: dense + MiniLM-L12", "dense", MINILM_12, first_stage_k=30),
    Variant("ours: dense + bge-reranker", "dense", BGE_BASE, first_stage_k=30),
    Variant("ours: hybrid + bge-reranker", "hybrid", BGE_BASE, first_stage_k=30),
]


@dataclass(frozen=True, slots=True)
class Result:
    name: str
    ndcg: float
    recall: float
    mrr: float
    seconds_per_query: float


async def benchmark(dataset: Path, collection: str, store: Path, k: int) -> list[Result]:
    settings = Settings()
    container = build_container(settings)
    embedder = container.services.retrieval._embedder  # noqa: SLF001 - harness
    judged = load_beir_queries(dataset)
    rerankers: dict[str, LocalReranker] = {}
    results: list[Result] = []
    try:
        for variant in VARIANTS:
            reranker: Reranker = PassthroughReranker()
            if variant.rerank_model:
                if variant.rerank_model not in rerankers:
                    print(f"loading reranker {variant.rerank_model} ...", flush=True)
                    rerankers[variant.rerank_model] = LocalReranker(
                        model=variant.rerank_model, cache_dir=settings.model_cache_dir
                    )
                reranker = rerankers[variant.rerank_model]
            print(f"running {variant.name} ...", flush=True)
            result = await _score(
                variant, settings, embedder, reranker, judged, collection, store, k
            )
            print(f"  {result.name:<32}{result.ndcg:.3f}  {result.seconds_per_query:.2f}s/q",
                  flush=True)
            results.append(result)
        return results
    finally:
        await container.aclose()


async def _score(  # noqa: PLR0913 - a benchmark harness, not an API
    variant: Variant,
    settings: Settings,
    embedder: object,
    reranker: object,
    judged: object,
    collection: str,
    store: Path,
    k: int,
) -> Result:
    client = AsyncQdrantClient(url=settings.qdrant.url, timeout=settings.qdrant.timeout_seconds)
    retrieval = RetrievalService(
        embedder=embedder,  # type: ignore[arg-type]
        vector_store=QdrantVectorStore(
            client,
            collection=collection,
            dimensions=embedder.dimensions,  # type: ignore[attr-defined]
            search_mode=variant.search_mode,
        ),
        reranker=reranker,  # type: ignore[arg-type]
        expander=NoExpansion(),
        first_stage_k=variant.first_stage_k,
        rerank_candidates=variant.first_stage_k if variant.rerank_model else k,
    )

    ndcgs, recalls, mrrs = [], [], []
    started = time.perf_counter()
    try:
        for query_id, text in judged.queries.items():  # type: ignore[attr-defined]
            routed = RoutedQuery(
                original=text, intent=QueryIntent.LOOKUP, sub_queries=(text,)
            )
            results = await retrieval.retrieve(routed, top_k=k)
            retrieved = [scored.chunk.document_id for scored in results]
            relevant = judged.relevant[query_id]  # type: ignore[attr-defined]
            ndcgs.append(ndcg_at_k(relevant, retrieved, k))
            recalls.append(recall_at_k(relevant, retrieved, k))
            mrrs.append(mrr(relevant, retrieved))
    finally:
        await client.close()

    elapsed = time.perf_counter() - started
    return Result(
        name=variant.name,
        ndcg=_mean(ndcgs),
        recall=_mean(recalls),
        mrr=_mean(mrrs),
        seconds_per_query=elapsed / max(len(ndcgs), 1),
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _report(results: list[Result], dataset_name: str, queries: int, k: int) -> None:
    print(f"\nBEIR {dataset_name} — {queries} judged queries, nDCG@{k}\n")
    rows: list[tuple[str, float, str]] = [
        (name, score, "published") for name, score in PUBLISHED.get(dataset_name, {}).items()
    ]
    rows += [(r.name, r.ndcg, f"{r.seconds_per_query * 1000:.0f} ms/q") for r in results]
    rows.sort(key=lambda row: row[1], reverse=True)

    print(f"{'system':<34}{'nDCG@10':>9}   notes")
    print("-" * 62)
    for name, score, note in rows:
        marker = "*" if note != "published" else " "
        print(f"{marker}{name:<33}{score:>9.3f}   {note}")
    print("\n* = this system. Published figures: BEIR paper / MTEB leaderboard.")

    best = max(results, key=lambda r: r.ndcg)
    print(f"\nbest local variant: {best.name} — recall@{k} {best.recall:.3f}, MRR {best.mrr:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/beir/scifact"))
    parser.add_argument("--collection", default="beir_scifact")
    parser.add_argument("--store", type=Path, default=Path("data/parents_scifact.sqlite3"))
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    results = asyncio.run(benchmark(args.dataset, args.collection, args.store, args.k))
    judged = load_beir_queries(args.dataset)
    _report(results, args.dataset.name, len(judged), args.k)


if __name__ == "__main__":
    main()
