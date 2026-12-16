"""Matches between two players, in colour-swapped game pairs."""

from collections.abc import Sequence
from dataclasses import dataclass

from chess_engine.eval.game import GameRecord
from chess_engine.players.base import Player


@dataclass(frozen=True)
class PairResult:
    opening: str
    a_as_white: GameRecord
    a_as_black: GameRecord
    points: float


@dataclass(frozen=True)
class MatchResult:
    player_a: str
    player_b: str
    pairs: tuple[PairResult, ...]


def run_match(
    player_a: Player,
    player_b: Player,
    openings: Sequence[str],
    pairs: int,
    claim_draws: bool = True,
) -> MatchResult:
    raise NotImplementedError


def to_pgn(match: MatchResult) -> str:
    raise NotImplementedError
