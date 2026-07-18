from rag.application.answering import AnswerService
from rag.application.retrieval import RetrievalService
from rag.application.routing import QueryRouter
from tests.factories import scored
from tests.fakes import FakeChat, FakeDocumentStore, FakeEmbedder, FakeReranker, FakeVectorStore


def make_service(
    vector_store: FakeVectorStore, router_chat: FakeChat, answer_chat: FakeChat
) -> AnswerService:
    router = QueryRouter(
        router_chat, corpus_description="SEC filings", filterable_fields={"company": "ticker"}
    )
    retrieval = RetrievalService(
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        document_store=FakeDocumentStore(),
        reranker=FakeReranker(),
    )
    return AnswerService(router=router, retrieval=retrieval, chat=answer_chat)


def lookup_reply(query: str) -> dict[str, object]:
    return {"intent": "lookup", "sub_queries": [query], "filters": {}}


async def test_citations_point_back_to_their_source_chunks() -> None:
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"q": [scored("c1", 0.9), scored("c2", 0.8)]}
    router_chat, answer_chat = FakeChat(), FakeChat()
    router_chat.json_replies.append(lookup_reply("q"))
    answer_chat.text_replies.append("Revenue grew [1], margins fell [2]. Bogus marker [9].")

    answer = await make_service(vector_store, router_chat, answer_chat).answer("q")

    assert [c.marker for c in answer.citations] == ["[1]", "[2]"]
    assert answer.citations[0].chunk_id == "c1"
    assert answer.citations[1].chunk_id == "c2"


async def test_no_sources_short_circuits_without_calling_the_model() -> None:
    router_chat, answer_chat = FakeChat(), FakeChat()
    router_chat.json_replies.append(lookup_reply("q"))

    answer = await make_service(FakeVectorStore(), router_chat, answer_chat).answer("q")

    assert "No relevant documents" in answer.text
    assert answer_chat.calls == []


async def test_explicit_filters_override_routed_filters() -> None:
    vector_store = FakeVectorStore()
    router_chat, answer_chat = FakeChat(), FakeChat()
    router_chat.json_replies.append(
        {"intent": "lookup", "sub_queries": ["q"], "filters": {"company": "AMD"}}
    )

    await make_service(vector_store, router_chat, answer_chat).answer(
        "q", filters={"company": "NVDA"}
    )

    assert vector_store.search_calls == [("q", {"company": "NVDA"})]
