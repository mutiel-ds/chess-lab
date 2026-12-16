"""Alpha-beta reference opponent with a material-only evaluation.

This is a baseline to measure the engine against, not the engine itself. Its
evaluation must never be used as a training signal.
"""

from dataclasses import dataclass

import chess

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}
"""Material values in centipawns."""

MATE_SCORE = 100_000
"""Score of delivering mate at the root; a mate at ``ply`` half-moves is worth
``MATE_SCORE - ply`` to the winner and the negation of that to the loser."""


@dataclass(frozen=True)
class SearchStats:
    """What the last search did."""

    nodes: int
    """Positions visited, root and quiescence positions included."""
    value: int
    """Score of the chosen move, for the side to move, in centipawns."""


def evaluate_material(board: chess.Board) -> int:
    """Material balance in centipawns from the side to move's point of view."""
    raise NotImplementedError


def order_moves(board: chess.Board, moves: list[chess.Move]) -> list[chess.Move]:
    """Captures first, by MVV-LVA; then the other moves in their given order."""
    raise NotImplementedError


class AlphaBetaPlayer:
    """Fixed-depth negamax with alpha-beta pruning."""

    name: str
    last_search: SearchStats | None

    def __init__(self, depth: int = 3, quiescence: bool = True) -> None:
        raise NotImplementedError

    def new_game(self) -> None:
        raise NotImplementedError

    def select_move(self, board: chess.Board) -> chess.Move:
        """Return the best move; among equal scores, the first in UCI order."""
        raise NotImplementedError
