"""Whether a difference between two systems is real or an artefact of the sample.

A mean score on its own cannot distinguish "this system is better" from "these
questions happened to suit it". Two systems scored on the *same* queries can be
compared per query, and resampling those per-query differences gives an interval
for the true difference. If the interval contains zero, the comparison says
nothing, however tidy the means look.
"""

import random
from dataclasses import dataclass

_RESAMPLES = 10_000
_ALPHA = 0.05


@dataclass(frozen=True, slots=True)
class Comparison:
    name: str
    mean: float
    difference: float
    low: float
    high: float

    @property
    def significant(self) -> bool:
        """An interval spanning zero is consistent with no difference at all."""
        return not (self.low <= 0.0 <= self.high)

    def describe(self) -> str:
        verdict = "" if self.significant else "  (not significant)"
        return f"{self.difference:+.3f} [{self.low:+.3f}, {self.high:+.3f}]{verdict}"


def paired_bootstrap(
    baseline: list[float],
    candidate: list[float],
    seed: int = 0,
    resamples: int = _RESAMPLES,
    alpha: float = _ALPHA,
) -> Comparison:
    """Resample per-query differences to bound the true mean difference.

    Pairing matters: both lists must be scores for the same queries in the same
    order, which removes the variance caused by some questions simply being
    harder than others and leaves only the difference between the systems.
    """
    if not baseline or not candidate:
        raise ValueError("cannot compare empty score lists")
    if len(baseline) != len(candidate):
        raise ValueError(
            f"scores must be paired: got {len(baseline)} and {len(candidate)}"
        )

    differences = [c - b for b, c in zip(baseline, candidate, strict=True)]
    observed = _mean(differences)

    rng = random.Random(seed)
    size = len(differences)
    means = sorted(
        _mean([differences[rng.randrange(size)] for _ in range(size)])
        for _ in range(resamples)
    )
    low = means[int((alpha / 2) * resamples)]
    high = means[min(int((1 - alpha / 2) * resamples), resamples - 1)]

    return Comparison(
        name="", mean=_mean(candidate), difference=observed, low=low, high=high
    )


def compare(
    per_query: dict[str, list[float]], baseline: str, seed: int = 0
) -> list[Comparison]:
    """Compare every system against one baseline, best mean first."""
    reference = per_query[baseline]
    rows = [
        _named(name, paired_bootstrap(reference, scores, seed=seed))
        for name, scores in per_query.items()
    ]
    return sorted(rows, key=lambda row: row.mean, reverse=True)


def _named(name: str, comparison: Comparison) -> Comparison:
    return Comparison(
        name=name,
        mean=comparison.mean,
        difference=comparison.difference,
        low=comparison.low,
        high=comparison.high,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)
