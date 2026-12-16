"""Board -> input planes (see docs/decisions/0002).

Contract only: the implementation is written by the author (core piece).
"""

import chess
import numpy as np

NUM_PLANES = 20

# Piece planes: own pieces first, then the opponent's, in chess.PAWN..chess.KING order.
OWN_PIECES = 0  # 0..5: own pawn, knight, bishop, rook, queen, king
OPP_PIECES = 6  # 6..11: same order for the opponent
OWN_KINGSIDE = 12
OWN_QUEENSIDE = 13
OPP_KINGSIDE = 14
OPP_QUEENSIDE = 15
EN_PASSANT = 16
HALFMOVE = 17
REPETITION_1 = 18
REPETITION_2 = 19


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode ``board`` from the point of view of the side to move.

    Returns a ``float32`` array of shape ``[NUM_PLANES, 8, 8]`` indexed as
    ``[plane, rank, file]`` in oriented coordinates: when Black is to move, squares
    are mirrored vertically (``chess.square_mirror``) and colors swapped, so rank 0
    is always the first rank of the side to move.

    - Piece planes: 1 where the piece is, 0 elsewhere.
    - Castling planes: all 1 if the right is held, else all 0.
    - En passant: a single 1 on the (oriented) en passant square, only if an en
      passant capture is legal.
    - Halfmove: every square holds ``min(halfmove_clock / 100, 1)``.
    - Repetition: plane 18 is all 1 if the position has occurred before at least
      once, plane 19 if at least twice. Needs the board's move stack; from a bare
      FEN both are 0.

    Must not modify ``board``.
    """
    raise NotImplementedError
