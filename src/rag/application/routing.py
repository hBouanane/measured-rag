"""Query routing — classify intent and decompose into sub-queries before retrieving."""

import logging
from typing import Any

from rag.domain.models import Metadata, RoutedQuery
from rag.ports.chat import ChatModel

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

Extract metadata filters ONLY when the query clearly implies them.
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
        # TODO(you): complete_json against _SCHEMA and build a RoutedQuery from it; on
        # GenerationError fall back to a single-sub-query LOOKUP; pass filters through
        # _known_filters — see LEARNING_PATH.md
        raise NotImplementedError

    def _known_filters(self, filters: dict[str, Any]) -> Metadata:
        """Keep only filters on fields we declared — the model may hallucinate others."""
        # TODO(you): keep only declared field names whose values are scalar (str/int/float/bool) —
        # see LEARNING_PATH.md
        raise NotImplementedError
