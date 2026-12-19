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
    score = 0
    for piece_type, value in PIECE_VALUES.items():
        own = len(board.pieces(piece_type, board.turn))
        other = len(board.pieces(piece_type, not board.turn))
        score += value * (own - other)
    return score


def order_moves(board: chess.Board, moves: list[chess.Move]) -> list[chess.Move]:
    """Captures first, by MVV-LVA; then the other moves in their given order.

    MVV-LVA: most valuable victim first and, for the same victim, least valuable
    attacker first. Piece types are used as ranks, so the king is the last attacker.
    """

    def key(move: chess.Move) -> tuple[int, int]:
        if not board.is_capture(move):
            return (0, 0)
        # The destination of an en passant capture is empty: the victim is a pawn.
        victim = board.piece_type_at(move.to_square) or chess.PAWN
        attacker = board.piece_type_at(move.from_square)
        assert attacker is not None  # a legal move starts on an occupied square
        return (-victim, attacker)

    # The sort is stable and every capture has a negative first component.
    return sorted(moves, key=key)


def _is_automatic_draw(board: chess.Board) -> bool:
    """Draws that end the game, or that the arena claims, although there are legal moves.

    The threefold repetition and the fifty-move rule must be claimed in the real
    game, but ``play_game(claim_draws=True)`` and ``fastchess`` claim them as soon
    as they happen, so the search scores them as draws. The fivefold repetition and
    the seventy-five-move rule are implied by them.
    """
    return board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3)


class AlphaBetaPlayer:
    """Fixed-depth negamax with alpha-beta pruning.

    The search is deterministic. Among moves with the same score, the first one in
    UCI order is played.

    With ``quiescence``, the leaves of the fixed-depth tree are extended with
    captures only, and the side to move may always "stand pat" on the material
    balance. This also applies when it is in check: check evasions that are not
    captures are not searched below the nominal depth.

    A position that occurs for the third time (the move stack of the board counts)
    or that completes the fifty-move rule is scored as a draw, as the arena claims
    those draws. There is no transposition table.
    """

    name: str
    last_search: SearchStats | None

    def __init__(self, depth: int = 3, quiescence: bool = True) -> None:
        if depth < 1:
            raise ValueError(f"depth must be at least 1, got {depth}")
        self.depth = depth
        self.quiescence = quiescence
        self.name = f"alphabeta(d={depth},q={int(quiescence)})"
        self.last_search = None
        self._nodes = 0

    def new_game(self) -> None:
        self.last_search = None

    def select_move(self, board: chess.Board) -> chess.Move:
        """Return the best move; among equal scores, the first in UCI order."""
        board = board.copy()  # keeps the move stack, needed to detect repetitions
        self._nodes = 1
        best_move: chess.Move | None = None
        best = -MATE_SCORE
        for move in order_moves(board, list(board.legal_moves)):
            board.push(move)
            # Scores are integers, so a window reaching down to best - 1 returns
            # exact values for moves that tie with the best one.
            score = -self._negamax(board, self.depth - 1, 1, -MATE_SCORE, -(best - 1))
            board.pop()
            if (
                best_move is None
                or score > best
                or (score == best and move.uci() < best_move.uci())
            ):
                best_move, best = move, score
        if best_move is None:
            raise ValueError(f"No legal move in {board.fen()}")
        self.last_search = SearchStats(nodes=self._nodes, value=best)
        return best_move

    def _negamax(self, board: chess.Board, depth: int, ply: int, alpha: int, beta: int) -> int:
        """Fail-soft score of ``board`` for the side to move.

        ``depth`` 0 is a leaf of the fixed-depth tree, or a quiescence node.
        """
        self._nodes += 1
        moves = list(board.legal_moves)
        if not moves:
            return ply - MATE_SCORE if board.is_check() else 0
        if _is_automatic_draw(board):
            return 0

        best = -MATE_SCORE
        if depth == 0:
            best = evaluate_material(board)
            if not self.quiescence or best >= beta:
                return best
            alpha = max(alpha, best)
            moves = [move for move in moves if board.is_capture(move)]

        for move in order_moves(board, moves):
            board.push(move)
            score = -self._negamax(board, max(depth - 1, 0), ply + 1, -beta, -alpha)
            board.pop()
            best = max(best, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return best
