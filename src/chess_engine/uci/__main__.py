"""Command line entry point: ``python -m chess_engine.uci``."""

import argparse
import sys
from collections.abc import Sequence
from typing import TextIO

from chess_engine.players import RandomPlayer
from chess_engine.uci.adapter import UciAdapter

AUTHOR = "mutiel-ds"
PLAYERS = {"random": RandomPlayer}


def main(
    argv: Sequence[str] | None = None,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    parser = argparse.ArgumentParser(prog="python -m chess_engine.uci", description=__doc__)
    # TODO: build players through chess_engine.players.registry once it is merged,
    # and add "alphabeta" to the choices.
    parser.add_argument("--player", choices=list(PLAYERS), default="random")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    player = PLAYERS[args.player](args.seed)
    adapter = UciAdapter(player, name=f"chess-lab {player.name}", author=AUTHOR)
    adapter.run(input_stream or sys.stdin, output_stream or sys.stdout)


if __name__ == "__main__":
    main()
