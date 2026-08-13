import json
from pathlib import Path

from rag.application.answering import AnswerService
from rag.application.expansion.parents import ParentExpander
from rag.application.retrieval import RetrievalService
from rag.application.routing import QueryRouter
from rag.domain.models import ScoredChunk
from rag.evaluation.golden import GoldenExample, load_golden
from rag.evaluation.judge import LlmJudge
from rag.evaluation.runner import EvalRunner
from tests.factories import make_chunk
from tests.fakes import FakeChat, FakeDocumentStore, FakeEmbedder, FakeReranker, FakeVectorStore


def test_load_golden_reads_examples(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text(
        json.dumps({"question": "q1", "relevant_document_ids": ["d1", "d2"]}) + "\n",
        encoding="utf-8",
    )

    examples = load_golden(path)

    assert examples == [GoldenExample(question="q1", relevant_document_ids=frozenset({"d1", "d2"}))]


def scored_doc(chunk_id: str, document_id: str, score: float) -> ScoredChunk:
    return ScoredChunk(chunk=make_chunk(chunk_id, document_id=document_id), score=score)


async def test_runner_averages_retrieval_metrics() -> None:
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {
        "q1": [scored_doc("c1", "d1", 0.9)],
        "q2": [scored_doc("c2", "other", 0.9)],
    }
    router_chat = FakeChat()
    router_chat.json_replies.extend(
        [
            {"intent": "lookup", "sub_queries": ["q1"], "filters": {}},
            {"intent": "lookup", "sub_queries": ["q2"], "filters": {}},
        ]
    )
    router = QueryRouter(router_chat, corpus_description="test", filterable_fields={})
    retrieval = RetrievalService(
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        expander=ParentExpander(FakeDocumentStore()),
        reranker=FakeReranker(),
    )
    runner = EvalRunner(router=router, retrieval=retrieval, k=4)

    report = await runner.run(
        [
            GoldenExample(question="q1", relevant_document_ids=frozenset({"d1"})),
            GoldenExample(question="q2", relevant_document_ids=frozenset({"d1"})),
        ]
    )

    assert report.examples == 2
    assert report.retrieval.recall == 0.5
    assert report.retrieval.mrr == 0.5
    assert report.answers is None


async def test_judge_verdicts_are_aggregated() -> None:
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"q1": [scored_doc("c1", "d1", 0.9)]}
    router_chat, answer_chat, judge_chat = FakeChat(), FakeChat(), FakeChat()
    router_chat.json_replies.append({"intent": "lookup", "sub_queries": ["q1"], "filters": {}})
    answer_chat.text_replies.append("Answer [1].")
    judge_chat.json_replies.append({"faithful": True, "relevant": False})
    router = QueryRouter(router_chat, corpus_description="test", filterable_fields={})
    retrieval = RetrievalService(
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        expander=ParentExpander(FakeDocumentStore()),
        reranker=FakeReranker(),
    )
    answers = AnswerService(router=router, retrieval=retrieval, chat=answer_chat)
    runner = EvalRunner(
        router=router,
        retrieval=retrieval,
        answers=answers,
        judge=LlmJudge(judge_chat),
        k=4,
    )

    report = await runner.run(
        [GoldenExample(question="q1", relevant_document_ids=frozenset({"d1"}))]
    )

    assert report.answers is not None
    assert report.answers.faithful_rate == 1.0
    assert report.answers.relevant_rate == 0.0
