"""Draft golden questions from ingested documents — curate the output by hand.

    uv run python scripts/make_golden.py --data data/edgar --count 50 --out eval/golden.jsonl
"""

import argparse
import asyncio
import json
import random
from pathlib import Path

from rag.adapters.openrouter.chat import OpenRouterChat
from rag.adapters.sources.jsonl import JsonlDirectorySource
from rag.config import Settings
from rag.container import build_container
from rag.domain.models import Document
from rag.ports.chat import ChatMessage

_PROMPT = """Below is a section from an SEC filing. Write ONE specific question that \
this section answers and that an analyst might realistically ask. The question must \
stand alone (name the company and period). Answer with only the question.

{text}"""


async def run(data_dir: Path, count: int, out_path: Path, seed: int) -> None:
    documents = list(JsonlDirectorySource(data_dir).documents())
    sample = random.Random(seed).sample(documents, min(count, len(documents)))
    settings = Settings()
    container = build_container(settings)
    try:
        chat = OpenRouterChat(container.http_client, settings.openrouter.fast_model)
        rows = [await _draft(chat, document) for document in sample]
    finally:
        await container.aclose()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    print(f"{len(rows)} draft questions -> {out_path} (review and curate before trusting)")


async def _draft(chat: OpenRouterChat, document: Document) -> dict[str, object]:
    question = await chat.complete(
        [ChatMessage(role="user", content=_PROMPT.format(text=document.content[:6000]))],
        max_tokens=100,
    )
    return {"question": question.strip(), "relevant_document_ids": [document.id]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/edgar"))
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    asyncio.run(run(args.data, args.count, args.out, args.seed))


if __name__ == "__main__":
    main()
