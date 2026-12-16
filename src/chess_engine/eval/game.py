"""Play a single game between two players."""

from dataclasses import dataclass
from typing import Literal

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


def play_game(white: Player, black: Player, start_fen: str | None = None) -> GameRecord:
    """Play one game until ``board.is_game_over()``.

    Draws that must be claimed (threefold repetition, fifty-move rule) are not
    claimed; the automatic fivefold repetition and seventy-five-move rules end
    the game.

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
    while not board.is_game_over():
        player = white if board.turn == chess.WHITE else black
        move = player.select_move(board.copy())
        if not board.is_legal(move):
            raise IllegalMoveError(
                f"Player {player.name!r} returned illegal move {move.uci()} in {board.fen()}"
            )
        # board.uci() normalizes alternative castling encodings (e1h1 -> e1g1).
        moves.append(board.uci(move))
        board.push(move)

    outcome = board.outcome()
    assert outcome is not None  # guaranteed by is_game_over()
    return GameRecord(
        start_fen=initial_fen,
        moves=tuple(moves),
        result=outcome.result(),
        termination=outcome.termination,
    )
