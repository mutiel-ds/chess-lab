"""Pentanomial match statistics.

The two games of a pair share the opening, so they are not independent: the
independent sample is the pair. All intervals are computed over pair scores
(pair points / 2, in ``[0, 1]``).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

# Two-sided 95 % normal quantile, the value fastchess uses.
Z95 = 1.959963984540054

PAIR_POINTS = (0, 0.5, 1, 1.5, 2)


@dataclass(frozen=True)
class EloEstimate:
    """Elo difference; ``None`` means that side is not defined by the data."""

    value: float | None
    lower: float | None
    upper: float | None
    method: Literal["normal", "wilson"]


@dataclass(frozen=True)
class PairStats:
    pairs: int
    pentanomial: tuple[int, int, int, int, int]
    """Number of pairs worth 0, 0.5, 1, 1.5 and 2 points."""
    score: float
    score_low: float
    score_high: float
    elo: EloEstimate


def pentanomial(pair_points: Sequence[float]) -> tuple[int, int, int, int, int]:
    """Count pairs by the points the first player scored in them."""
    invalid = [p for p in pair_points if p not in PAIR_POINTS]
    if invalid:
        raise ValueError(f"A pair is worth one of {PAIR_POINTS} points, got {invalid}")
    a, b, c, d, e = (sum(p == value for p in pair_points) for value in PAIR_POINTS)
    return a, b, c, d, e


def elo_from_score(score: float) -> float:
    """Logistic Elo difference for an expected score strictly between 0 and 1."""
    if not 0 < score < 1:
        raise ValueError(f"Elo is undefined for a score of {score}")
    # Adding 0.0 turns -0.0 into 0.0.
    return -400 * math.log10(1 / score - 1) + 0.0


def wilson_interval(score: float, n: int) -> tuple[float, float]:
    """95 % Wilson score interval for a mean of ``n`` values in ``[0, 1]``.

    A variable in ``[0, 1]`` with mean ``p`` has variance at most ``p(1 - p)``,
    so applying the binomial formula to fractional scores errs on the wide side.
    """
    denominator = 1 + Z95**2 / n
    centre = (score + Z95**2 / (2 * n)) / denominator
    half = Z95 * math.sqrt(score * (1 - score) / n + Z95**2 / (4 * n**2)) / denominator
    # The end that coincides with a perfect score is exact, not a rounded float.
    low = 0.0 if score == 0 else centre - half
    high = 1.0 if score == 1 else centre + half
    return low, high


def analyze(pair_points: Sequence[float]) -> PairStats:
    """Score and Elo, with 95 % intervals, from the points of each pair.

    The normal interval (the one fastchess reports) is used while it stays
    inside ``(0, 1)`` and the pairs are not all equal. Otherwise it is
    meaningless or has zero width, and the Wilson interval replaces it. When
    the normal interval reaches 0 or 1 there is no point estimate, only the
    Elo bound on the other side (both bounds if it reaches both).
    """
    counts = pentanomial(pair_points)
    n = len(pair_points)
    if n == 0:
        raise ValueError("No pairs to analyze")
    scores = [p / 2 for p in pair_points]
    score = sum(scores) / n
    variance = sum((s - score) ** 2 for s in scores) / n
    half = Z95 * math.sqrt(variance / n)
    touches_zero = score - half <= 0
    touches_one = score + half >= 1

    if variance > 0 and not touches_zero and not touches_one:
        low, high = score - half, score + half
        elo = EloEstimate(
            elo_from_score(score), elo_from_score(low), elo_from_score(high), "normal"
        )
    else:
        low, high = wilson_interval(score, n)
        if not touches_zero and not touches_one:  # every pair equal, away from 0 and 1
            elo = EloEstimate(
                elo_from_score(score), elo_from_score(low), elo_from_score(high), "wilson"
            )
        else:
            # Keep the bounds opposite to the end(s) reached. A score of 1 never
            # touches zero (nor 0 one), so these Wilson ends are never 0 or 1.
            elo = EloEstimate(
                None,
                elo_from_score(low) if touches_one else None,
                elo_from_score(high) if touches_zero else None,
                "wilson",
            )
    return PairStats(n, counts, score, low, high, elo)
