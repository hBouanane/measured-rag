from rag.evaluation.passage_judge import PassageJudge
from tests.fakes import FakeChat


async def test_accepts_a_passage_the_model_deems_answering() -> None:
    chat = FakeChat()
    chat.json_replies.append({"answers": True, "reason": "states the same figure"})

    verdict = await PassageJudge(chat).judge("what was revenue", "Revenue was $2.1B.")

    assert verdict.answers is True
    assert "figure" in verdict.reason


async def test_rejects_a_passage_the_model_deems_unrelated() -> None:
    chat = FakeChat()
    chat.json_replies.append({"answers": False, "reason": "different topic"})

    verdict = await PassageJudge(chat).judge("what was revenue", "The cafeteria opens at noon.")

    assert verdict.answers is False


async def test_model_failure_counts_as_a_miss() -> None:
    """An unjudged miss must not be scored as a success — that would flatter the system."""
    chat = FakeChat()
    chat.failing = True

    verdict = await PassageJudge(chat).judge("q", "some passage")

    assert verdict.answers is False
    assert "judge unavailable" in verdict.reason


async def test_prompt_contains_query_and_passage() -> None:
    chat = FakeChat()
    chat.json_replies.append({"answers": True, "reason": "ok"})

    await PassageJudge(chat).judge("HOW MUCH REVENUE", "REVENUE WAS 2.1B")

    prompt = chat.calls[0][-1].content
    assert "HOW MUCH REVENUE" in prompt
    assert "REVENUE WAS 2.1B" in prompt
