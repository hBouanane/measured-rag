"""Query routing — classify intent and decompose into sub-queries before retrieving."""

import logging
from typing import Any

from rag.domain.errors import GenerationError
from rag.domain.models import Metadata, QueryIntent, RoutedQuery
from rag.ports.chat import ChatMessage, ChatModel

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You analyze search queries for a document retrieval system.

Corpus: {corpus_description}

Classify the query's intent:
- "lookup": a specific fact or passage is wanted; produce 1 focused sub-query \
(rewrite the query for search if helpful).
- "synthesis": the answer spans many documents; produce 2-4 sub-queries that \
decompose or rephrase the question to cover its facets.
- "comparison": two or more entities/periods are contrasted; produce one \
sub-query per side of the comparison.

Extract a metadata filter ONLY when the query states that value explicitly.
Every filter narrows the search and can hide the answer entirely, so when in
doubt return no filters at all. Never infer a value the query does not name.
Filterable fields: {filterable_fields}"""

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["lookup", "synthesis", "comparison"]},
        "sub_queries": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
        "filters": {"type": "object"},
    },
    "required": ["intent", "sub_queries", "filters"],
    "additionalProperties": False,
}


class QueryRouter:
    """Classifies queries and decomposes them into sub-queries via a fast chat model."""

    def __init__(
        self,
        chat: ChatModel,
        corpus_description: str,
        filterable_fields: dict[str, str],
    ) -> None:
        """``filterable_fields`` maps metadata field name -> human description."""
        self._chat = chat
        field_lines = "\n".join(f"- {name}: {desc}" for name, desc in filterable_fields.items())
        self._system_prompt = _SYSTEM_PROMPT.format(
            corpus_description=corpus_description,
            filterable_fields=field_lines or "(none)",
        )
        self._filterable_fields = filterable_fields

    async def route(self, query: str) -> RoutedQuery:
        """Route a query; on any model failure, fall back to a plain single-query lookup."""
        try:
            raw = await self._chat.complete_json(
                [
                    ChatMessage(role="system", content=self._system_prompt),
                    ChatMessage(role="user", content=query),
                ],
                schema=_SCHEMA,
            )
        except GenerationError:
            logger.warning("query routing failed, falling back to plain lookup")
            return RoutedQuery(original=query, intent=QueryIntent.LOOKUP, sub_queries=(query,))

        return RoutedQuery(
            original=query,
            intent=QueryIntent(raw["intent"]),
            sub_queries=tuple(raw["sub_queries"]) or (query,),
            filters=self._known_filters(raw.get("filters", {})),
        )

    def _known_filters(self, filters: dict[str, Any]) -> Metadata:
        """Keep only filters on fields we declared — the model may hallucinate others."""
        return {
            name: value
            for name, value in filters.items()
            if name in self._filterable_fields and isinstance(value, str | int | float | bool)
        }
