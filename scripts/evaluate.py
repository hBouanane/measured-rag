"""Evaluate retrieval (and optionally generation) against a golden set.

    uv run python scripts/evaluate.py --golden eval/golden.jsonl --k 8 --judge
"""

import argparse
import asyncio
from pathlib import Path

from rag.adapters.openrouter.chat import OpenRouterChat
from rag.config import Settings
from rag.container import build_container
from rag.evaluation.golden import load_golden
from rag.evaluation.judge import LlmJudge
from rag.evaluation.runner import EvalRunner


async def run(golden_path: Path, k: int, judge: bool) -> None:
    settings = Settings()
    container = build_container(settings)
    try:
        services = container.services
        runner = EvalRunner(
            router=services.router,
            retrieval=services.retrieval,
            answers=services.answers if judge else None,
            judge=LlmJudge(OpenRouterChat(container.http_client, settings.openrouter.answer_model))
            if judge
            else None,
            k=k,
        )
        report = await runner.run(load_golden(golden_path))
    finally:
        await container.aclose()

    print(f"examples:    {report.examples}")
    print(f"recall@{report.k}:   {report.retrieval.recall:.3f}")
    print(f"mrr:         {report.retrieval.mrr:.3f}")
    print(f"ndcg@{report.k}:     {report.retrieval.ndcg:.3f}")
    if report.answers:
        print(f"faithful:    {report.answers.faithful_rate:.3f}")
        print(f"relevant:    {report.answers.relevant_rate:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.golden, args.k, args.judge))


if __name__ == "__main__":
    main()
