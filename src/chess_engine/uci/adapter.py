"""Speak the UCI protocol on behalf of a ``Player``."""

from typing import TextIO

from chess_engine.players.base import Player


class UciAdapter:
    """Turns a ``Player`` into a UCI engine."""

    def __init__(self, player: Player, name: str, author: str) -> None:
        raise NotImplementedError

    def run(self, input_stream: TextIO, output_stream: TextIO) -> None:
        """Process commands until ``quit`` or the end of ``input_stream``."""
        raise NotImplementedError
