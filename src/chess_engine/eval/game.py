"""Play a single game between two players."""

from dataclasses import dataclass
from typing import Literal, cast

import chess

from chess_engine.players.base import Player

Result = Literal["1-0", "0-1", "1/2-1/2"]


class IllegalMoveError(ValueError):
    """A player returned a move that is not legal in the current position."""


@dataclass(frozen=True)
class GameRecord:
    """Everything needed to replay a finished game."""

    start_fen: str
    moves: tuple[str, ...]
    """Moves in UCI notation."""
    result: Result
    termination: chess.Termination


def _outcome(board: chess.Board, claim_draws: bool) -> chess.Outcome | None:
    """Outcome of ``board``, or ``None`` while the game goes on."""
    outcome = board.outcome()
    if outcome is not None or not claim_draws:
        return outcome
    # Not board.outcome(claim_draw=True): that also allows claiming one ply
    # early, when a legal move *would* complete the draw. fastchess only
    # adjudicates draws that have already happened on the board.
    if board.is_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    return None


def play_game(
    white: Player,
    black: Player,
    start_fen: str | None = None,
    claim_draws: bool = False,
) -> GameRecord:
    """Play one game to the end.

    By default, draws that must be claimed (threefold repetition, fifty-move
    rule) are not claimed; the automatic fivefold repetition and
    seventy-five-move rules end the game. With ``claim_draws`` the game is drawn
    as soon as a position occurs for the third time or fifty moves pass without
    a capture or pawn move, as ``fastchess`` does.

    Each player receives a copy of the board, so a misbehaving player cannot
    corrupt the game.

    Raises:
        ValueError: ``start_fen`` is malformed or describes an invalid position.
        IllegalMoveError: a player returned an illegal move.
    """
    board = chess.Board(start_fen or chess.STARTING_FEN)
    if not board.is_valid():
        raise ValueError(f"Invalid starting position: {board.fen()} ({board.status()!r})")
    initial_fen = board.fen()

    white.new_game()
    black.new_game()

    moves: list[str] = []
    while (outcome := _outcome(board, claim_draws)) is None:
        player = white if board.turn == chess.WHITE else black
        move = player.select_move(board.copy())
        if not board.is_legal(move):
            raise IllegalMoveError(
                f"Player {player.name!r} returned illegal move {move.uci()} in {board.fen()}"
            )
        # board.uci() normalizes alternative castling encodings (e1h1 -> e1g1).
        moves.append(board.uci(move))
        board.push(move)

    return GameRecord(
        start_fen=initial_fen,
        moves=tuple(moves),
        # Outcome.result() is typed str, but it only returns these three values.
        result=cast(Result, outcome.result()),
        termination=outcome.termination,
    )
