"""The ``Search`` contract (SPEC.md §4) and the search that does not search."""

import math
import random

import chess
import numpy as np

from chess_engine.encoding.moves import move_to_index
from chess_engine.players.evaluation import Evaluation, Evaluator


class Search:
    """Position + network -> move.

    A search receives the *evaluator*, not one evaluation: no search is just one call, while
    MCTS will call it once per batch of leaves. Time limits and budgets are not part of the
    contract yet (see ``players/base.py``).
    """

    def select_move(self, board: chess.Board, evaluator: Evaluator) -> chess.Move:
        """A legal move of ``board``. Must not modify it."""
        raise NotImplementedError


class NoSearch(Search):
    """Plays the policy of the network: the most probable legal move, or a sample of them.

    With ``temperature == 0`` it plays the most probable move; ties go to the lowest policy
    index, so the choice never depends on the order of the moves. With ``temperature > 0`` it
    samples with probability proportional to ``prior ** (1 / temperature)``, using its own
    random stream seeded once at construction (nothing reseeds it, as in ``RandomPlayer``:
    otherwise every game of a match would be the same).
    """

    def __init__(self, temperature: float = 0.0, seed: int = 0) -> None:
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError(f"temperature must be finite and not negative, got {temperature}")
        self.temperature = temperature
        self.seed = seed
        self._rng = random.Random(seed)

    def select_move(self, board: chess.Board, evaluator: Evaluator) -> chess.Move:
        (evaluation,) = evaluator.evaluate([board])
        return self.choose(board, evaluation)

    def choose(self, board: chess.Board, evaluation: Evaluation) -> chess.Move:
        """The move for an evaluation of ``board``."""
        moves, priors = evaluation.moves, evaluation.priors
        if self.temperature == 0:
            indices = [move_to_index(move, board.turn) for move in moves]
            best = max(range(len(moves)), key=lambda i: (priors[i], -indices[i]))
            return moves[best]
        with np.errstate(divide="ignore"):
            log_priors = np.log(priors)  # -inf for a prior of exactly 0: weight 0 below
        weights = np.exp((log_priors - log_priors.max()) / self.temperature)
        return self._rng.choices(moves, weights=weights.tolist())[0]
