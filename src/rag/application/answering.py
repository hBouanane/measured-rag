"""Answer generation — grounded, cited responses over retrieved evidence."""

import re

from rag.domain.models import Answer, Citation, Metadata, ScoredChunk
from rag.ports.chat import ChatModel

from .retrieval import RetrievalService
from .routing import QueryRouter

_SYSTEM_PROMPT = """You are a careful analyst answering questions from retrieved documents.

Rules:
- Use ONLY the numbered sources below; never outside knowledge.
- Cite every claim with its source number like [1] or [2][3].
- If the sources do not contain the answer, say so plainly — do not guess.
- Be concise and concrete; quote figures exactly as they appear."""

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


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
        # TODO(you): route, merge explicit filters over routed ones, retrieve; if no sources return
        # a fixed "not found" Answer, else complete with _SYSTEM_PROMPT + _build_prompt and attach
        # _extract_citations — see LEARNING_PATH.md
        raise NotImplementedError


def _build_prompt(query: str, sources: list[ScoredChunk]) -> str:
    # TODO(you): number sources from 1, prefix each with _source_header, join blocks with "---"
    # dividers, and end with the question — see LEARNING_PATH.md
    raise NotImplementedError


def _source_header(scored: ScoredChunk) -> str:
    # TODO(you): join company/form_type/filing_date metadata with " | ", falling back to the
    # document id when none are present — see LEARNING_PATH.md
    raise NotImplementedError


def _extract_citations(text: str, sources: list[ScoredChunk]) -> tuple[Citation, ...]:
    """Map [n] markers in the answer back to the chunks they reference."""
    # TODO(you): finditer _CITATION_PATTERN, skip out-of-range numbers, and build one Citation per
    # distinct marker (1-based index into sources, 200-char snippet) — see LEARNING_PATH.md
    raise NotImplementedError
