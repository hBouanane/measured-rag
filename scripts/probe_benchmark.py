"""Measure how often retrieval finds a passage, using the corpus as its own labels.

Lifts a sentence out of a random chunk and searches with it. The chunk it came
from is a known-correct answer, so a miss is measurable without any labelling.
Because a different passage may answer just as well, misses are then judged
rather than simply counted — which separates a real failure from a near-duplicate.

    uv run python scripts/probe_benchmark.py --probes 300 --judge-misses 25
"""

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from rag.adapters.openrouter.chat import OpenRouterChat
from rag.config import Settings
from rag.container import build_container
from rag.domain.models import QueryIntent, RoutedQuery
from rag.evaluation.passage_judge import PassageJudge
from rag.evaluation.self_supervised import Probe, build_probes


@dataclass(slots=True)
class Outcome:
    probe: Probe
    retrieved_chunk_ids: list[str]
    retrieved_document_ids: list[str]
    top_passage: str
    source_parent_id: str | None

    @property
    def passage_hit(self) -> bool:
        """Small-to-big returns the parent, so the parent counts as finding the passage."""
        if self.probe.source_chunk_id in self.retrieved_chunk_ids:
            return True
        return self.source_parent_id is not None and (
            self.source_parent_id in self.retrieved_chunk_ids
        )

    @property
    def document_hit(self) -> bool:
        return self.probe.source_document_id in self.retrieved_document_ids


async def load_chunks(
    client: AsyncQdrantClient, collection: str
) -> tuple[list[tuple[str, str, str]], dict[str, str | None]]:
    """Returns probe-able (id, document, content) triples and each chunk's parent."""
    chunks: list[tuple[str, str, str]] = []
    parent_of: dict[str, str | None] = {}
    offset = None
    while True:
        points, offset = await client.scroll(
            collection, limit=5000, offset=offset, with_payload=True
        )
        for point in points:
            if not point.payload:
                continue
            payload = point.payload
            chunks.append((payload["chunk_id"], payload["document_id"], payload["content"]))
            parent_of[payload["chunk_id"]] = payload.get("parent_id")
        if offset is None:
            return chunks, parent_of


async def run(probe_count: int, judge_misses: int, k: int, seed: int, out: Path | None) -> None:
    settings = Settings()
    container = build_container(settings)
    client = AsyncQdrantClient(url=settings.qdrant.url, timeout=settings.qdrant.timeout_seconds)
    try:
        chunks, parent_of = await load_chunks(client, settings.qdrant.collection)
        probes = build_probes(chunks, count=probe_count, seed=seed)
        print(f"{len(chunks)} chunks indexed, {len(probes)} probes built\n")

        outcomes = [await _search(container, probe, k, parent_of) for probe in probes]
        misses = [o for o in outcomes if not o.passage_hit]
        judged = await _judge(container, settings, misses[:judge_misses])
        _report(outcomes, misses, judged, k)
        if out:
            _write(out, outcomes, judged)
    finally:
        await client.close()
        await container.aclose()


async def _search(
    container: object, probe: Probe, k: int, parent_of: dict[str, str | None]
) -> Outcome:
    retrieval = container.services.retrieval  # type: ignore[attr-defined]
    routed = RoutedQuery(
        original=probe.query, intent=QueryIntent.LOOKUP, sub_queries=(probe.query,)
    )
    results = await retrieval.retrieve(routed, top_k=k)
    return Outcome(
        probe=probe,
        retrieved_chunk_ids=[s.chunk.id for s in results],
        retrieved_document_ids=[s.chunk.document_id for s in results],
        top_passage=results[0].chunk.content if results else "",
        source_parent_id=parent_of.get(probe.source_chunk_id),
    )


async def _judge(
    container: object, settings: Settings, misses: list[Outcome]
) -> dict[str, bool]:
    if not misses:
        return {}
    judge = PassageJudge(
        OpenRouterChat(
            container.http_client,  # type: ignore[attr-defined]
            model=settings.openrouter.answer_model,
            rate_limiter=None,
        )
    )
    verdicts: dict[str, bool] = {}
    for outcome in misses:
        verdict = await judge.judge(outcome.probe.query, outcome.top_passage)
        verdicts[outcome.probe.source_chunk_id] = verdict.answers
    return verdicts


def _report(
    outcomes: list[Outcome], misses: list[Outcome], judged: dict[str, bool], k: int
) -> None:
    total = len(outcomes)
    chunk_hits = sum(o.passage_hit for o in outcomes)
    document_hits = sum(o.document_hit for o in outcomes)

    print(
        f"{'source passage in top-' + str(k):<32}{chunk_hits / total:>8.1%}"
        f"  ({chunk_hits}/{total})"
    )
    print(
        f"{'source document in top-' + str(k):<32}{document_hits / total:>8.1%}"
        f"  ({document_hits}/{total})"
    )

    if judged:
        rescued = sum(judged.values())
        print(f"\njudged {len(judged)} of {len(misses)} misses:")
        print(f"{'  answered anyway (near-duplicate)':<32}{rescued / len(judged):>8.1%}")
        adjusted = (chunk_hits + (rescued / len(judged)) * len(misses)) / total
        print(f"{'  adjusted success rate':<32}{adjusted:>8.1%}")
        print("\n  (extrapolates the judged sample across all misses)")


def _write(path: Path, outcomes: list[Outcome], judged: dict[str, bool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "query": o.probe.query,
            "source_chunk_id": o.probe.source_chunk_id,
            "retrieved": o.retrieved_chunk_ids,
            "passage_hit": o.passage_hit,
            "document_hit": o.document_hit,
            "judged_answered": judged.get(o.probe.source_chunk_id),
        }
        for o in outcomes
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"\nper-probe results -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", type=int, default=300)
    parser.add_argument("--judge-misses", type=int, default=0, help="0 skips the LLM entirely")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("eval/probe_results.jsonl"))
    args = parser.parse_args()
    asyncio.run(run(args.probes, args.judge_misses, args.k, args.seed, args.out))


if __name__ == "__main__":
    main()
