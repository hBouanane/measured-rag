import pytest

from rag.evaluation.metrics import mrr, ndcg_at_k, recall_at_k


def test_recall_counts_found_relevant_docs() -> None:
    assert recall_at_k({"a", "b"}, ["a", "x", "b", "y"], k=4) == 1.0
    assert recall_at_k({"a", "b"}, ["a", "x", "y", "z"], k=4) == 0.5


def test_recall_respects_the_cutoff() -> None:
    assert recall_at_k({"b"}, ["x", "y", "z", "b"], k=3) == 0.0


def test_recall_ignores_duplicate_hits() -> None:
    assert recall_at_k({"a", "b"}, ["a", "a", "a"], k=3) == 0.5


def test_mrr_is_reciprocal_rank_of_first_hit() -> None:
    assert mrr({"b"}, ["x", "b", "y"]) == pytest.approx(0.5)
    assert mrr({"x"}, ["x", "b"]) == 1.0
    assert mrr({"z"}, ["x", "b"]) == 0.0


def test_ndcg_rewards_hits_at_the_top() -> None:
    early = ndcg_at_k({"a"}, ["a", "x", "y"], k=3)
    late = ndcg_at_k({"a"}, ["x", "y", "a"], k=3)

    assert early == 1.0
    assert 0.0 < late < early


def test_ndcg_is_one_for_perfect_ranking() -> None:
    assert ndcg_at_k({"a", "b"}, ["a", "b", "x"], k=3) == pytest.approx(1.0)


def test_empty_relevant_set_scores_zero() -> None:
    assert recall_at_k(set(), ["a"], k=1) == 0.0
    assert mrr(set(), ["a"]) == 0.0
    assert ndcg_at_k(set(), ["a"], k=1) == 0.0
