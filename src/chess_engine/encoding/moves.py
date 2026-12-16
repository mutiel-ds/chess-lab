"""Move <-> policy index (see docs/decisions/0002).

Contract only: the implementation is written by the author (core piece).

All indices are in oriented coordinates (mirrored vertically when Black is to move):

- ``0..4095``: ``from_square * 64 + to_square``. Includes queen promotions.
- ``4096..4167``: under-promotions, ``4096 + from_file * 9 + direction * 3 + piece``,
  with direction 0/1/2 = capture towards file a / straight / capture towards file h,
  and piece 0/1/2 = knight / bishop / rook.
"""

import chess
import numpy as np

NUM_FROM_TO = 64 * 64
NUM_UNDERPROMOTIONS = 8 * 3 * 3
POLICY_SIZE = NUM_FROM_TO + NUM_UNDERPROMOTIONS  # 4168


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Policy index of ``move`` played by ``turn``."""
    raise NotImplementedError


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Move for ``index`` in ``board`` (the side to move gives the orientation).

    A from-to index of a pawn reaching the last rank decodes as a queen promotion.
    Raises ``ValueError`` (with the index in the message) if ``index`` is outside
    ``[0, POLICY_SIZE)`` or is one of the six impossible under-promotions (from file a
    towards a, from file h towards h). Does not check legality otherwise.
    """
    raise NotImplementedError


def legal_mask(board: chess.Board) -> np.ndarray:
    """Boolean array of shape ``[POLICY_SIZE]``, True exactly at the legal moves' indices."""
    raise NotImplementedError
