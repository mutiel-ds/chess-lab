"""Command line entry point: ``python -m chess_engine.uci``."""

import argparse
import sys
from collections.abc import Sequence
from typing import TextIO

from chess_engine.players.registry import FACTORIES, create_player
from chess_engine.uci.adapter import UciAdapter

AUTHOR = "mutiel-ds"


def main(
    argv: Sequence[str] | None = None,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    parser = argparse.ArgumentParser(prog="python -m chess_engine.uci", description=__doc__)
    parser.add_argument("--player", choices=sorted(FACTORIES), default="random")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random player")
    parser.add_argument("--depth", type=int, default=None, help="search depth of alphabeta")
    args = parser.parse_args(argv)

    options = {}
    if args.depth is not None:
        options["depth"] = args.depth
    try:
        player = create_player({"type": args.player, **options}, default_seed=args.seed)
    except ValueError as error:
        parser.error(str(error))
    adapter = UciAdapter(player, name=f"chess-lab {player.name}", author=AUTHOR)
    adapter.run(input_stream or sys.stdin, output_stream or sys.stdout)


if __name__ == "__main__":
    main()
