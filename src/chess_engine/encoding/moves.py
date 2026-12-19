"""Move <-> policy index (see docs/decisions/0002).

All indices are in oriented coordinates (mirrored vertically when Black is to move):

- ``0..4095``: ``from_square * 64 + to_square``. Includes queen promotions.
- ``4096..4167``: under-promotions, ``4096 + from_file * 9 + direction * 3 + piece``,
  with direction 0/1/2 = capture towards file a / straight / capture towards file h,
  and piece 0/1/2 = knight / bishop / rook.
"""

import chess
import numpy as np

from .orientation import orient_square

NUM_FROM_TO = 64 * 64
NUM_UNDERPROMOTIONS = 8 * 3 * 3
POLICY_SIZE = NUM_FROM_TO + NUM_UNDERPROMOTIONS  # 4168


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Policy index of ``move`` played by ``turn``."""
    from_square: chess.Square = orient_square(move.from_square, turn)
    to_square: chess.Square = orient_square(move.to_square, turn)

    if move.promotion in (None, chess.QUEEN):
        return from_square * 64 + to_square

    # Under-promotion
    from_file: chess.File = chess.square_file(from_square)
    direction: int = chess.square_file(to_square) - from_file + 1
    piece: int = move.promotion - chess.KNIGHT  # knight=0, bishop=1, rook=2

    return NUM_FROM_TO + from_file * 9 + direction * 3 + piece


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Move for ``index`` in ``board`` (the side to move gives the orientation).

    A from-to index of a pawn reaching the last rank decodes as a queen promotion.
    Raises ``ValueError`` (with the index in the message) if ``index`` is outside
    ``[0, POLICY_SIZE)`` or is one of the six impossible under-promotions (from file a
    towards a, from file h towards h). Does not check legality otherwise.
    """
    if index < 0 or index >= POLICY_SIZE:
        raise ValueError(f"Index {index} is outside [0, {POLICY_SIZE})")

    turn: chess.Color = board.turn
    if index < NUM_FROM_TO:
        from_square: chess.Square = index // 64
        real_from: chess.Square = orient_square(from_square, turn)
        to_square: chess.Square = index % 64
        real_to: chess.Square = orient_square(to_square, turn)

        moving_piece: chess.PieceType | None = board.piece_type_at(real_from)
        destination_rank: chess.Rank = chess.square_rank(to_square)  # oriented rank
        if moving_piece == chess.PAWN and destination_rank == chess.RANK_8:
            # Pawn promotion to queen
            promotion = chess.QUEEN
        else:
            promotion = None

        return chess.Move(
            from_square=real_from,
            to_square=real_to,
            promotion=promotion,
        )

    # Under-promotion
    underpromotion_index: int = index - NUM_FROM_TO
    from_file: chess.File = underpromotion_index // 9
    direction: int = (underpromotion_index % 9) // 3 - 1
    promotion_piece: chess.PieceType = underpromotion_index % 3 + chess.KNIGHT

    if (from_file == chess.FILE_A and direction == -1) or (
        from_file == chess.FILE_H and direction == 1
    ):
        raise ValueError(f"Impossible under-promotion index {index}")

    from_square = chess.square(from_file, chess.RANK_7)
    to_square = chess.square(from_file + direction, chess.RANK_8)

    return chess.Move(
        from_square=orient_square(from_square, turn),
        to_square=orient_square(to_square, turn),
        promotion=promotion_piece,
    )


def legal_mask(board: chess.Board) -> np.ndarray:
    """Boolean array of shape ``[POLICY_SIZE]``, True exactly at the legal moves' indices."""
    mask: np.ndarray = np.zeros(shape=(POLICY_SIZE,), dtype=np.bool_)
    for move in board.legal_moves:
        mask[move_to_index(move, board.turn)] = True
    return mask
