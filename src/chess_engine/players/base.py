"""The ``Player`` contract shared by every engine, baseline and adapter."""

from typing import Protocol

import chess


class Player(Protocol):
    """Anything that can play a game of chess.

    This is a structural type: implementations do not need to inherit from it.

    Time limits and search budgets are not part of the contract yet; they will be
    added later.
    """

    name: str
    """Human-readable identifier, used in game records and results tables."""

    def new_game(self) -> None:
        """Reset per-game state. Called before the first move of every game."""
        ...

    def select_move(self, board: chess.Board) -> chess.Move:
        """Return the move to play in ``board`` for the side to move.

        Implementations must not modify ``board``. If they need to push and pop
        moves, they must work on ``board.copy()``. The returned move is always
        legal in ``board``. Callers only call this while ``board.is_game_over()``
        is false.

        ``board`` carries the move stack played since the starting position, so
        repetitions can be detected.
        """
        ...
