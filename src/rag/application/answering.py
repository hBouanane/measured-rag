"""Answer generation — grounded, cited responses over retrieved evidence."""

import re
from dataclasses import replace

from rag.domain.models import Answer, Citation, Metadata, ScoredChunk
from rag.ports.chat import ChatMessage, ChatModel

from .retrieval import RetrievalService
from .routing import QueryRouter

_SYSTEM_PROMPT = """You are a careful analyst answering questions from retrieved documents.

Rules:
- Use ONLY the numbered sources below; never outside knowledge.
- Cite every claim with its source number like [1] or [2][3].
- If the sources do not contain the answer, say so plainly — do not guess.
- Be concise and concrete; quote figures exactly as they appear."""

_CITATION_PATTERN = re.compile(r"[\[【](\d+)[\]】]")  # models emit either bracket style


class AnswerService:
    """The full question-answering use case: route → retrieve → generate → cite."""

    def __init__(
        self,
        router: QueryRouter,
        retrieval: RetrievalService,
        chat: ChatModel,
        max_answer_tokens: int = 1024,
    ) -> None:
        self._router = router
        self._retrieval = retrieval
        self._chat = chat
        self._max_answer_tokens = max_answer_tokens

    async def answer(
        self, query: str, top_k: int = 8, filters: Metadata | None = None
    ) -> Answer:
        """Answer a question. Explicit ``filters`` override anything the router inferred."""
        routed = await self._router.route(query)
        if filters:
            routed = replace(routed, filters={**routed.filters, **filters})
        sources = await self._retrieval.retrieve(routed, top_k=top_k)
        if not sources:
            return Answer(
                text="No relevant documents were found for this question.",
                citations=(),
                sources=(),
            )

        text = await self._chat.complete(
            [
                ChatMessage(role="system", content=_SYSTEM_PROMPT),
                ChatMessage(role="user", content=_build_prompt(query, sources)),
            ],
            max_tokens=self._max_answer_tokens,
        )
        return Answer(
            text=text, citations=_extract_citations(text, sources), sources=tuple(sources)
        )


def _build_prompt(query: str, sources: list[ScoredChunk]) -> str:
    blocks = []
    for number, scored in enumerate(sources, start=1):
        header = _source_header(scored)
        blocks.append(f"[{number}] {header}\n{scored.chunk.content}")
    joined = "\n\n---\n\n".join(blocks)
    return f"Sources:\n\n{joined}\n\n---\n\nQuestion: {query}"


def _source_header(scored: ScoredChunk) -> str:
    metadata = scored.chunk.metadata
    keys = ("company", "form_type", "filing_date")
    parts = [str(metadata[key]) for key in keys if key in metadata]
    return " | ".join(parts) if parts else scored.chunk.document_id


def _extract_citations(text: str, sources: list[ScoredChunk]) -> tuple[Citation, ...]:
    """Map citation markers in the answer back to the chunks they reference."""
    citations: dict[int, Citation] = {}
    for match in _CITATION_PATTERN.finditer(text):
        number = int(match.group(1))
        if not 1 <= number <= len(sources):
            continue
        chunk = sources[number - 1].chunk
        citations.setdefault(
            number,
            Citation(
                marker=match.group(0),
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                snippet=chunk.content[:200],
            ),
        )
    return tuple(citations.values())
