"""Matches between two players, in colour-swapped game pairs."""

from collections.abc import Sequence
from dataclasses import dataclass

import chess
import chess.pgn

from chess_engine.eval.game import GameRecord, play_game
from chess_engine.players.base import Player


@dataclass(frozen=True)
class PairResult:
    """Two games from the same opening with colours swapped."""

    opening: str
    a_as_white: GameRecord
    a_as_black: GameRecord
    points: float
    """Points scored by player A in the pair, from 0 to 2."""


@dataclass(frozen=True)
class MatchResult:
    player_a: str
    player_b: str
    pairs: tuple[PairResult, ...]

    @property
    def games(self) -> tuple[GameRecord, ...]:
        return tuple(game for pair in self.pairs for game in (pair.a_as_white, pair.a_as_black))

    @property
    def pair_points(self) -> tuple[float, ...]:
        return tuple(pair.points for pair in self.pairs)

    @property
    def wdl(self) -> tuple[int, int, int]:
        """Wins, draws and losses of player A."""
        scores = [
            score
            for pair in self.pairs
            for score in (
                _white_score(pair.a_as_white),
                1 - _white_score(pair.a_as_black),
            )
        ]
        return scores.count(1), scores.count(0.5), scores.count(0)


def _white_score(game: GameRecord) -> float:
    return {"1-0": 1, "1/2-1/2": 0.5, "0-1": 0}[game.result]


def run_match(
    player_a: Player,
    player_b: Player,
    openings: Sequence[str],
    pairs: int,
    claim_draws: bool = True,
) -> MatchResult:
    """Play ``pairs`` game pairs sequentially, cycling through ``openings``.

    With deterministic players, more pairs than openings only repeats games and
    makes the confidence interval look narrower than it is.

    Raises:
        ValueError: there are no openings or ``pairs`` is not positive.
    """
    if not openings:
        raise ValueError("A match needs at least one opening")
    if pairs < 1:
        raise ValueError(f"A match needs at least one pair, got {pairs}")

    results = []
    for index in range(pairs):
        opening = openings[index % len(openings)]
        first = play_game(player_a, player_b, opening, claim_draws)
        second = play_game(player_b, player_a, opening, claim_draws)
        points = _white_score(first) + 1 - _white_score(second)
        results.append(PairResult(opening, first, second, points))
    return MatchResult(player_a.name, player_b.name, tuple(results))


def to_pgn(match: MatchResult) -> str:
    """Every game of the match as PGN, rounds numbered ``pair.game``."""
    games = []
    for number, pair in enumerate(match.pairs, start=1):
        for half, record, white, black in (
            (1, pair.a_as_white, match.player_a, match.player_b),
            (2, pair.a_as_black, match.player_b, match.player_a),
        ):
            game = chess.pgn.Game()
            game.setup(chess.Board(record.start_fen))
            game.headers["Event"] = "chess-lab arena"
            game.headers["Round"] = f"{number}.{half}"
            game.headers["White"] = white
            game.headers["Black"] = black
            game.headers["Result"] = record.result
            game.headers["Termination"] = record.termination.name.lower().replace("_", " ")
            game.add_line(chess.Move.from_uci(uci) for uci in record.moves)
            games.append(f"{game}\n\n")
    return "".join(games)
