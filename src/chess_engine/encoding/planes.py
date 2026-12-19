"""Board -> input planes (see docs/decisions/0002).

Every plane is expressed from the point of view of the side to move.
"""

import chess
import numpy as np

from .orientation import get_square_rank_file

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
    encoded_board: np.ndarray = np.zeros(
        shape=(NUM_PLANES, 8, 8), dtype=np.float32
    )  # Shape: [NUM_PLANES, 8, 8]
    turn: chess.Color = board.turn  # chess.WHITE or chess.BLACK
    opponent: chess.Color = not turn

    # Piece planes
    for piece_type in chess.PIECE_TYPES:  # chess.PAWN..chess.KING
        for color in chess.COLORS:  # chess.WHITE or chess.BLACK
            piece_set: chess.SquareSet = board.pieces(piece_type, color)
            for original_square in piece_set:
                rank, file = get_square_rank_file(original_square, turn)
                plane = piece_type - 1 + (OWN_PIECES if color == turn else OPP_PIECES)

                encoded_board[plane, rank, file] = 1.0

    # Castling planes
    encoded_board[OWN_KINGSIDE] = board.has_kingside_castling_rights(turn)
    encoded_board[OWN_QUEENSIDE] = board.has_queenside_castling_rights(turn)
    encoded_board[OPP_KINGSIDE] = board.has_kingside_castling_rights(opponent)
    encoded_board[OPP_QUEENSIDE] = board.has_queenside_castling_rights(opponent)

    # En passant plane
    if board.ep_square is not None and board.has_legal_en_passant():
        rank, file = get_square_rank_file(board.ep_square, turn)
        encoded_board[EN_PASSANT, rank, file] = 1.0

    # Halfmove plane
    encoded_board[HALFMOVE] = min(board.halfmove_clock / 100, 1.0)

    # Repetition planes
    encoded_board[REPETITION_1] = board.is_repetition(2)
    encoded_board[REPETITION_2] = board.is_repetition(3)

    return encoded_board
