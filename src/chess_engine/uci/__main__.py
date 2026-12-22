"""Command line entry point: ``python -m chess_engine.uci``."""

import argparse
import sys
from collections.abc import Sequence
from typing import TextIO

from chess_engine.players.registry import FACTORIES, create_player
from chess_engine.uci.adapter import UciAdapter

AUTHOR = "mutiel-ds"

# Which players each option belongs to (--seed is accepted by all of them).
OPTION_OWNERS = {
    "depth": {"alphabeta"},
    "checkpoint": {"network"},
    "device": {"network"},
    "temperature": {"network"},
}


def main(
    argv: Sequence[str] | None = None,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    parser = argparse.ArgumentParser(prog="python -m chess_engine.uci", description=__doc__)
    parser.add_argument("--player", choices=sorted(FACTORIES), default="random")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random or network player")
    parser.add_argument("--depth", type=int, default=None, help="search depth of alphabeta")
    parser.add_argument("--checkpoint", default=None, help="checkpoint of the network player")
    parser.add_argument(
        "--device",
        default=None,
        help="device of the network player: auto (default), cpu, cuda, mps",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="sampling temperature of the network player; 0 (default) plays the best move",
    )
    args = parser.parse_args(argv)

    options = {}
    for name in ("depth", "checkpoint", "device", "temperature"):
        value = getattr(args, name)
        if value is None:
            continue
        if args.player not in OPTION_OWNERS[name]:
            owners = " or ".join(sorted(OPTION_OWNERS[name]))
            parser.error(f"--{name} only applies to --player {owners}, not to {args.player}")
        options[name] = value
    if args.player == "network" and "checkpoint" not in options:
        parser.error("--player network needs --checkpoint")
    try:
        player = create_player({"type": args.player, **options}, default_seed=args.seed)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    adapter = UciAdapter(player, name=f"chess-lab {player.name}", author=AUTHOR)
    adapter.run(input_stream or sys.stdin, output_stream or sys.stdout)


if __name__ == "__main__":
    main()
