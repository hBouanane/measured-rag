"""Compare retrieval strategies on the golden set: quality and latency, side by side.

Runs every strategy over identical first-stage results so the numbers isolate the
reranker rather than the retriever. The router is bypassed on purpose — a
non-deterministic query rewrite would make runs incomparable.

    uv run python scripts/benchmark_retrieval.py --golden eval/golden.jsonl --k 5
"""

import argparse
import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

from rag.adapters.local.reranker import LocalReranker
from rag.adapters.reranking.passthrough import PassthroughReranker
from rag.application.retrieval import RetrievalService
from rag.config import Settings
from rag.container import build_container
from rag.domain.models import QueryIntent, RoutedQuery
from rag.evaluation.golden import GoldenExample, load_golden
from rag.evaluation.metrics import mrr, ndcg_at_k, recall_at_k
from rag.ports.reranking import Reranker


@dataclass(frozen=True, slots=True)
class Result:
    name: str
    recall: float
    mrr: float
    ndcg: float
    seconds_per_query: float


async def benchmark(golden_path: Path, k: int) -> list[Result]:
    settings = Settings()
    container = build_container(settings)
    examples = load_golden(golden_path)
    retrieval = container.services.retrieval

    strategies: list[tuple[str, Reranker]] = [
        ("no rerank (baseline)", PassthroughReranker()),
        ("local cross-encoder", LocalReranker(model=settings.retrieval.local_rerank_model)),
    ]
    try:
        return [await _score(name, retrieval, r, examples, k) for name, r in strategies]
    finally:
        await container.aclose()


async def _score(
    name: str,
    retrieval: RetrievalService,
    reranker: Reranker,
    examples: list[GoldenExample],
    k: int,
) -> Result:
    recalls, mrrs, ndcgs = [], [], []
    started = time.perf_counter()
    for example in examples:
        retrieved = await _retrieve(retrieval, reranker, example.question, k)
        relevant = set(example.relevant_document_ids)
        recalls.append(recall_at_k(relevant, retrieved, k))
        mrrs.append(mrr(relevant, retrieved))
        ndcgs.append(ndcg_at_k(relevant, retrieved, k))
    elapsed = time.perf_counter() - started
    return Result(
        name=name,
        recall=_mean(recalls),
        mrr=_mean(mrrs),
        ndcg=_mean(ndcgs),
        seconds_per_query=elapsed / len(examples),
    )


async def _retrieve(
    retrieval: RetrievalService, reranker: Reranker, question: str, k: int
) -> list[str]:
    """Swap only the reranker so every strategy sees identical first-stage candidates."""
    original = retrieval._reranker  # noqa: SLF001 - benchmark harness, deliberate
    retrieval._reranker = reranker  # noqa: SLF001
    try:
        routed = RoutedQuery(
            original=question, intent=QueryIntent.LOOKUP, sub_queries=(question,)
        )
        results = await retrieval.retrieve(routed, top_k=k)
    finally:
        retrieval._reranker = original  # noqa: SLF001
    return [scored.chunk.document_id for scored in results]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _report(results: list[Result], k: int, examples: int) -> None:
    print(f"\n{examples} questions, top_k={k}\n")
    header = f"{'strategy':<24}{'recall@k':>10}{'MRR':>8}{'nDCG@k':>9}{'sec/query':>11}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.name:<24}{r.recall:>10.3f}{r.mrr:>8.3f}{r.ndcg:>9.3f}{r.seconds_per_query:>11.2f}"
        )
    baseline, *rest = results
    for r in rest:
        delta = r.ndcg - baseline.ndcg
        cost = r.seconds_per_query - baseline.seconds_per_query
        print(f"\n{r.name}: nDCG {delta:+.3f} for {cost:+.2f}s/query vs baseline")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    results = asyncio.run(benchmark(args.golden, args.k))
    _report(results, args.k, len(load_golden(args.golden)))


if __name__ == "__main__":
    main()
