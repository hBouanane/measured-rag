from rag.application.fusion import reciprocal_rank_fusion
from tests.factories import scored


def test_chunk_present_in_both_lists_outranks_single_list_winner() -> None:
    list_a = [scored("only-a", 0.9), scored("both", 0.5)]
    list_b = [scored("both", 0.8), scored("only-b", 0.7)]

    fused = reciprocal_rank_fusion([list_a, list_b])

    assert [s.chunk.id for s in fused][0] == "both"


def test_returns_each_chunk_once() -> None:
    fused = reciprocal_rank_fusion([[scored("x", 1.0)], [scored("x", 0.9)]])

    assert len(fused) == 1


def test_empty_input_gives_empty_output() -> None:
    assert reciprocal_rank_fusion([]) == []
