"""Speak the UCI protocol on behalf of a ``Player``.

Only the subset needed by ``fastchess``, ``lichess-bot`` and ``python-chess`` is
implemented. The search runs synchronously: while the player is thinking, no
further commands are read, so ``stop`` has nothing to interrupt and search limits
are ignored. See ``docs/decisions/0007``.
"""

from typing import TextIO

import chess

from chess_engine.players.base import Player

NULL_MOVE = "0000"


class UciAdapter:
    """Turns a ``Player`` into a UCI engine."""

    def __init__(self, player: Player, name: str, author: str) -> None:
        self.player = player
        self.name = name
        self.author = author
        # None after a rejected ``position``: searching the previous one would
        # answer for a position the GUI is no longer in.
        self._board: chess.Board | None = chess.Board()

    def run(self, input_stream: TextIO, output_stream: TextIO) -> None:
        """Process commands until ``quit`` or the end of ``input_stream``."""
        self._output = output_stream
        for line in input_stream:
            command, *args = line.split() or [""]
            if command == "quit":
                return
            self._handle(command, args)

    def _handle(self, command: str, args: list[str]) -> None:
        # Everything else (stop, setoption, debug, unknown or empty) needs no action.
        match command:
            case "uci":
                self._send(f"id name {self.name}")
                self._send(f"id author {self.author}")
                self._send("uciok")
            case "isready":
                self._send("readyok")
            case "ucinewgame":
                self._new_game()
            case "position":
                self._set_position(args)
            case "go":
                self._go()

    def _new_game(self) -> None:
        self._board = chess.Board()
        try:
            self.player.new_game()
        except Exception as error:
            self._report(f"new_game failed: {type(error).__name__}: {error}")

    def _set_position(self, args: list[str]) -> None:
        try:
            self._board = _parse_position(args)
        except ValueError as error:
            self._board = None
            self._report(f"invalid position: {error}")

    def _go(self) -> None:
        self._send(f"bestmove {self._best_move()}")

    def _best_move(self) -> str:
        """The move to answer with, or the null move if there is none to trust."""
        board = self._board
        if board is None:  # already reported by ``position``
            return NULL_MOVE
        if board.is_game_over():
            # Player.select_move must not be called here. In drawn positions that
            # still have moves, any of them will do.
            return next((board.uci(move) for move in board.legal_moves), NULL_MOVE)
        try:
            move = self.player.select_move(board.copy())
            if not board.is_legal(move):
                self._report(
                    f"player {self.player.name} returned illegal move {move.uci()} in {board.fen()}"
                )
                return NULL_MOVE
            # board.uci() normalizes alternative castling encodings (e1h1 -> e1g1).
            return board.uci(move)
        except Exception as error:
            self._report(f"player {self.player.name} failed: {type(error).__name__}: {error}")
            return NULL_MOVE

    def _report(self, message: str) -> None:
        # One ASCII line: a newline would break the protocol and a character
        # outside the pipe's code page would crash the process on Windows.
        line = " ".join(message.splitlines())
        self._send(f"info string {line.encode('ascii', 'backslashreplace').decode('ascii')}")

    def _send(self, line: str) -> None:
        self._output.write(f"{line}\n")
        self._output.flush()


def _parse_position(args: list[str]) -> chess.Board:
    """Build the board for ``position``, keeping the move history.

    Raises:
        ValueError: the arguments, the FEN or one of the moves are not valid.
    """
    split = args.index("moves") if "moves" in args else len(args)
    setup, moves = args[:split], args[split + 1 :]

    match setup:
        case ["startpos"]:
            board = chess.Board()
        case ["fen", *fields] if fields:
            board = chess.Board(" ".join(fields))
        case _:
            raise ValueError(f"expected startpos or fen, got {' '.join(setup)!r}")

    if not board.is_valid():
        raise ValueError(f"impossible position {board.fen()} ({board.status()!r})")

    for uci in moves:
        # parse_uci accepts the null move, which is not a move of the game.
        if not board.push_uci(uci):
            raise ValueError("null move in the move list")
    return board
