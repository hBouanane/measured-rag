"""Runs the golden set through retrieval (and optionally generation + judging)."""

from dataclasses import dataclass

from rag.application.answering import AnswerService
from rag.application.retrieval import RetrievalService
from rag.application.routing import QueryRouter

from .golden import GoldenExample
from .judge import LlmJudge, Verdict
from .metrics import mrr, ndcg_at_k, recall_at_k


@dataclass(frozen=True, slots=True)
class RetrievalScores:
    recall: float
    mrr: float
    ndcg: float


@dataclass(frozen=True, slots=True)
class AnswerScores:
    faithful_rate: float
    relevant_rate: float


@dataclass(frozen=True, slots=True)
class EvalReport:
    examples: int
    k: int
    retrieval: RetrievalScores
    answers: AnswerScores | None


class EvalRunner:
    def __init__(
        self,
        router: QueryRouter,
        retrieval: RetrievalService,
        answers: AnswerService | None = None,
        judge: LlmJudge | None = None,
        k: int = 8,
    ) -> None:
        self._router = router
        self._retrieval = retrieval
        self._answers = answers
        self._judge = judge
        self._k = k

    async def run(self, examples: list[GoldenExample]) -> EvalReport:
        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        verdicts: list[Verdict] = []

        for example in examples:
            document_ids, verdict = await self._evaluate(example)
            recalls.append(recall_at_k(set(example.relevant_document_ids), document_ids, self._k))
            mrrs.append(mrr(set(example.relevant_document_ids), document_ids))
            ndcgs.append(ndcg_at_k(set(example.relevant_document_ids), document_ids, self._k))
            if verdict is not None:
                verdicts.append(verdict)

        return EvalReport(
            examples=len(examples),
            k=self._k,
            retrieval=RetrievalScores(recall=_mean(recalls), mrr=_mean(mrrs), ndcg=_mean(ndcgs)),
            answers=_answer_scores(verdicts),
        )

    async def _evaluate(self, example: GoldenExample) -> tuple[list[str], Verdict | None]:
        if self._answers is not None and self._judge is not None:
            answer = await self._answers.answer(example.question, top_k=self._k)
            document_ids = [scored.chunk.document_id for scored in answer.sources]
            return document_ids, await self._judge.judge(example.question, answer)
        routed = await self._router.route(example.question)
        results = await self._retrieval.retrieve(routed, top_k=self._k)
        return [scored.chunk.document_id for scored in results], None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _answer_scores(verdicts: list[Verdict]) -> AnswerScores | None:
    if not verdicts:
        return None
    return AnswerScores(
        faithful_rate=_mean([float(v.faithful) for v in verdicts]),
        relevant_rate=_mean([float(v.relevant) for v in verdicts]),
    )
