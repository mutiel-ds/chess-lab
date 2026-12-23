"""What an evaluator returns for a board, and the contract of an evaluator.

No torch here: searches and test doubles can depend on this module without loading PyTorch.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import chess
import numpy as np


@dataclass(frozen=True, eq=False)
class Evaluation:
    """Policy over the legal moves and WDL of the side to move, for one board."""

    moves: tuple[chess.Move, ...]
    """Every legal move, sorted by policy index (``encoding.moves.move_to_index``)."""
    priors: np.ndarray
    """``float64`` ``[len(moves)]``: softmax of the logits of the legal moves only; sums to 1."""
    wdl: np.ndarray
    """``float64`` ``[3]``: probability of win, draw and loss for the side to move."""


class Evaluator(Protocol):
    """Evaluates several boards in one call (a search needs batches to keep the GPU busy)."""

    def evaluate(self, boards: Sequence[chess.Board]) -> list[Evaluation]:
        """One ``Evaluation`` per board, in order. Must not modify the boards.

        Raises:
            ValueError: a board has no legal moves, or the evaluation is not finite.
        """
        ...
