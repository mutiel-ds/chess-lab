"""Uniformly random baseline player."""

import random

import chess


class RandomPlayer:
    """Plays a uniformly random legal move.

    The random stream is seeded once, at construction. ``new_game`` deliberately
    does not reseed it: otherwise every game of a match between seeded players
    would be identical. To replay a sequence of games, create a new player with
    the same seed.
    """

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.name = f"random(seed={seed})"
        self._rng = random.Random(seed)

    def new_game(self) -> None:
        pass

    def select_move(self, board: chess.Board) -> chess.Move:
        return self._rng.choice(list(board.legal_moves))
