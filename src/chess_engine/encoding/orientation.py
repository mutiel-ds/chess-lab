"""Board orientation shared by the planes and the move encoding (vertical mirror for Black)."""

import chess


def orient_square(square: chess.Square, turn: chess.Color) -> chess.Square:
    """Return ``square`` in oriented coordinates.

    When Black is to move, squares are mirrored vertically (``chess.square_mirror``),
    so rank 0 is always the first rank of the side to move.
    """
    return square if turn == chess.WHITE else chess.square_mirror(square)


def get_square_rank_file(square: chess.Square, turn: chess.Color) -> tuple[chess.Rank, chess.File]:
    """Return the rank and file of ``square`` in oriented coordinates.

    When Black is to move, squares are mirrored vertically (``chess.square_mirror``),
    so rank 0 is always the first rank of the side to move.
    """
    oriented_square: chess.Square = orient_square(square, turn)
    return chess.square_rank(oriented_square), chess.square_file(oriented_square)
