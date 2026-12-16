"""Pentanomial match statistics."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EloEstimate:
    value: float | None
    lower: float | None
    upper: float | None
    method: Literal["normal", "wilson"]


@dataclass(frozen=True)
class PairStats:
    pairs: int
    pentanomial: tuple[int, int, int, int, int]
    score: float
    score_low: float
    score_high: float
    elo: EloEstimate


def pentanomial(pair_points: Sequence[float]) -> tuple[int, int, int, int, int]:
    raise NotImplementedError


def elo_from_score(score: float) -> float:
    raise NotImplementedError


def wilson_interval(score: float, n: int) -> tuple[float, float]:
    raise NotImplementedError


def analyze(pair_points: Sequence[float]) -> PairStats:
    raise NotImplementedError
