"""Evaluate every configuration across several public datasets, in one batch.

Answers the objection that a result measured on one corpus, against questions we
wrote ourselves, chosen from among many configurations, proves nothing. Here the
labels are human-annotated and public, the same batch scores every configuration
on identical data, per-query scores are written to disk, and differences are
reported with confidence intervals rather than as bare means.

    uv run python scripts/beir_suite.py --datasets scifact,nfcorpus --k 10
"""

import argparse
import asyncio
import io
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from rag.adapters.qdrant.store import QdrantVectorStore, SearchMode
from rag.adapters.reranking.passthrough import PassthroughReranker
from rag.adapters.sources.beir import BeirCorpus, load_beir_queries
from rag.application.expansion.none import NoExpansion
from rag.application.retrieval import RetrievalService
from rag.config import Settings
from rag.container import build_container
from rag.domain.models import QueryIntent, RoutedQuery
from rag.evaluation.beir_suite import BeirDataset, resolve
from rag.evaluation.metrics import ndcg_at_k
from rag.evaluation.run_record import RunRecord, corpus_checksum, current_commit
from rag.evaluation.significance import compare
from rag.observability import Progress, configure_logging


@dataclass(frozen=True, slots=True)
class Configuration:
    name: str
    search_mode: SearchMode
    enriched: bool


CONFIGURATIONS = [
    Configuration("dense", "dense", enriched=False),
    Configuration("sparse", "sparse", enriched=False),
    Configuration("hybrid", "hybrid", enriched=False),
    Configuration("dense + enrichment", "dense", enriched=True),
    Configuration("hybrid + enrichment", "hybrid", enriched=True),
]

BASELINE = "dense"


def download(dataset: BeirDataset, root: Path) -> Path:
    target = root / dataset.name
    if (target / "corpus.jsonl").exists():
        return target
    print(f"  downloading {dataset.name} ...", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(dataset.url, timeout=600) as response:  # noqa: S310
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    archive.extractall(root)
    return target


async def index(settings: Settings, dataset_dir: Path, collection: str, enriched: bool) -> None:
    """Index one dataset twice — with and without the title written into the text."""
    settings.qdrant.collection = collection
    settings.ingestion.enrichment = "metadata" if enriched else "none"
    container = build_container(settings)
    try:
        existing = await container.services.vector_store.count() if await _exists(
            container, collection
        ) else 0
        if existing:
            print(f"  {collection}: already indexed ({existing} chunks)", flush=True)
            return
        report = await container.services.ingestion.ingest(
            BeirCorpus(dataset_dir / "corpus.jsonl")
        )
        print(f"  {collection}: {report.chunks_indexed} chunks", flush=True)
    finally:
        await container.aclose()


async def _exists(container: object, collection: str) -> bool:
    client = container.qdrant_client  # type: ignore[attr-defined]
    return await client.collection_exists(collection)


async def score(
    settings: Settings, dataset: BeirDataset, dataset_dir: Path, k: int
) -> dict[str, list[float]]:
    """Per-query nDCG for every configuration, in a stable query order."""
    judged = load_beir_queries(dataset_dir)
    order = list(judged.queries)
    settings.qdrant.collection = f"beir_{dataset.name}_raw"
    container = build_container(settings)
    embedder = container.services.retrieval._embedder  # noqa: SLF001 - harness
    per_query: dict[str, list[float]] = {}
    try:
        for configuration in CONFIGURATIONS:
            suffix = "enriched" if configuration.enriched else "raw"
            retrieval = RetrievalService(
                embedder=embedder,
                vector_store=QdrantVectorStore(
                    container.qdrant_client,
                    collection=f"beir_{dataset.name}_{suffix}",
                    dimensions=embedder.dimensions,
                    search_mode=configuration.search_mode,
                ),
                reranker=PassthroughReranker(),
                expander=NoExpansion(),
                first_stage_k=max(settings.retrieval.first_stage_k, k * 4),
                rerank_candidates=k,
            )
            scores = []
            progress = Progress(configuration.name, total=len(order))
            for query_id in order:
                routed = RoutedQuery(
                    original=judged.queries[query_id],
                    intent=QueryIntent.LOOKUP,
                    sub_queries=(judged.queries[query_id],),
                )
                found = [s.chunk.document_id for s in await retrieval.retrieve(routed, top_k=k)]
                scores.append(ndcg_at_k(judged.relevant[query_id], found, k))
                progress.advance()
            per_query[configuration.name] = scores
            print(f"    {configuration.name:<22}{sum(scores) / len(scores):.3f}", flush=True)
    finally:
        await container.aclose()
    return per_query


def report(dataset: BeirDataset, per_query: dict[str, list[float]], k: int) -> None:
    print(f"\n  {dataset.name} — {len(next(iter(per_query.values())))} queries, nDCG@{k}\n")
    print(f"    {'system':<24}{'nDCG':>7}   vs {BASELINE}")
    print("    " + "-" * 58)
    for row in compare(per_query, baseline=BASELINE):
        against = "" if row.name == BASELINE else row.describe()
        print(f"    {row.name:<24}{row.mean:>7.3f}   {against}")
    for name, value in sorted(dataset.published.items(), key=lambda i: -i[1]):
        print(f"    {name + ' (published)':<24}{value:>7.3f}")


async def run(names: str, k: int, data_root: Path, results_root: Path) -> None:
    settings = Settings()
    commit = current_commit()
    datasets = resolve(names)
    count = len(datasets)
    for position, dataset in enumerate(datasets, start=1):
        print(
            f"\n[dataset {position}/{count}] {dataset.name}: {dataset.description}", flush=True
        )
        started = time.perf_counter()
        dataset_dir = download(dataset, data_root)
        print("  step 1/2 — indexing", flush=True)
        for enriched in (False, True):
            suffix = "enriched" if enriched else "raw"
            await index(settings, dataset_dir, f"beir_{dataset.name}_{suffix}", enriched)
        print("  step 2/2 — scoring", flush=True)
        per_query = await score(settings, dataset, dataset_dir, k)
        record = RunRecord(
            dataset=dataset.name,
            commit=commit,
            corpus_checksum=corpus_checksum(dataset_dir),
            config={"k": k, "configurations": [c.name for c in CONFIGURATIONS]},
            per_query=per_query,
            metric=f"ndcg@{k}",
        )
        path = record.write(results_root)
        report(dataset, per_query, k)
        print(f"\n  recorded -> {path}  ({time.perf_counter() - started:.0f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="scifact,nfcorpus")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--data", type=Path, default=Path("data/beir"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    configure_logging()
    asyncio.run(run(args.datasets, args.k, args.data, args.results))


if __name__ == "__main__":
    main()
