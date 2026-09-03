import pytest

from rag.evaluation.significance import compare, paired_bootstrap


def test_identical_systems_have_an_interval_spanning_zero() -> None:
    scores = [0.5, 0.7, 0.3, 0.9, 0.6] * 10

    result = paired_bootstrap(scores, scores, seed=1)

    assert result.difference == pytest.approx(0.0)
    assert result.low <= 0.0 <= result.high
    assert not result.significant


def test_a_large_consistent_gain_is_significant() -> None:
    baseline = [0.2, 0.3, 0.1, 0.25, 0.15] * 20
    better = [score + 0.4 for score in baseline]

    result = paired_bootstrap(baseline, better, seed=1)

    assert result.difference == pytest.approx(0.4)
    assert result.low > 0.0
    assert result.significant


def test_a_tiny_gain_swamped_by_variance_is_not_significant() -> None:
    """The case that matters: a mean difference far smaller than the spread."""
    baseline = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7] * 12
    better = [0.15, 0.85, 0.3, 0.7, 0.25, 0.8] * 12

    result = paired_bootstrap(baseline, better, seed=1)

    assert abs(result.difference) < 0.05
    assert not result.significant


def test_the_interval_brackets_the_observed_difference() -> None:
    baseline = [0.4, 0.5, 0.6, 0.3, 0.7] * 15
    better = [score + 0.1 for score in baseline]

    result = paired_bootstrap(baseline, better, seed=3)

    assert result.low <= result.difference <= result.high


def test_mismatched_lengths_are_rejected() -> None:
    """Pairing is the whole point — misaligned runs would silently compare noise."""
    with pytest.raises(ValueError, match="paired"):
        paired_bootstrap([0.1, 0.2], [0.1], seed=1)


def test_empty_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        paired_bootstrap([], [], seed=1)


def test_the_same_seed_gives_the_same_interval() -> None:
    baseline = [0.2, 0.6, 0.4, 0.8] * 20
    better = [0.3, 0.6, 0.5, 0.85] * 20

    first = paired_bootstrap(baseline, better, seed=7)
    second = paired_bootstrap(baseline, better, seed=7)

    assert (first.low, first.high) == (second.low, second.high)


def test_compare_reports_each_system_against_the_baseline() -> None:
    per_query = {
        "baseline": [0.2, 0.3, 0.25] * 20,
        "better": [0.6, 0.7, 0.65] * 20,
        "same": [0.2, 0.3, 0.25] * 20,
    }

    rows = compare(per_query, baseline="baseline", seed=1)

    by_name = {row.name: row for row in rows}
    assert by_name["better"].significant
    assert not by_name["same"].significant
    assert by_name["baseline"].difference == pytest.approx(0.0)
