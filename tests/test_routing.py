from rag.application.routing import QueryRouter
from rag.domain.models import QueryIntent
from tests.fakes import FakeChat


def make_router(chat: FakeChat) -> QueryRouter:
    return QueryRouter(
        chat,
        corpus_description="SEC filings",
        filterable_fields={"company": "ticker symbol", "fiscal_year": "four-digit year"},
    )


async def test_routes_intent_sub_queries_and_filters() -> None:
    chat = FakeChat()
    chat.json_replies.append(
        {
            "intent": "comparison",
            "sub_queries": ["nvidia data center revenue", "amd data center revenue"],
            "filters": {"fiscal_year": 2024},
        }
    )

    routed = await make_router(chat).route("compare nvidia and amd data center revenue in 2024")

    assert routed.intent is QueryIntent.COMPARISON
    assert len(routed.sub_queries) == 2
    assert routed.filters == {"fiscal_year": 2024}


async def test_unknown_filter_fields_are_dropped() -> None:
    chat = FakeChat()
    chat.json_replies.append(
        {
            "intent": "lookup",
            "sub_queries": ["q"],
            "filters": {"made_up_field": "x", "company": "NVDA"},
        }
    )

    routed = await make_router(chat).route("q")

    assert routed.filters == {"company": "NVDA"}


async def test_model_failure_falls_back_to_plain_lookup() -> None:
    chat = FakeChat()
    chat.failing = True

    routed = await make_router(chat).route("what was the revenue?")

    assert routed.intent is QueryIntent.LOOKUP
    assert routed.sub_queries == ("what was the revenue?",)
