"""Compare two PGN files game by game (Python arena against fastchess).

Usage:

    uv run python scripts/compare_games.py results/A/games.pgn results/B/games.pgn --player ab2

Games are matched by opening and by which colour ``--player`` has, then compared move by move. The
report lists the identical games and, for each difference, the first different move and its
probable cause. Both files must use the same player names.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from chess_engine.eval.compare import compare_games, format_comparison
from chess_engine.eval.fastchess import read_games


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arena_pgn", type=Path)
    parser.add_argument("fastchess_pgn", type=Path)
    parser.add_argument("--player", required=True, help="name of the player under test")
    parser.add_argument("--output", type=Path, default=None, help="also write the report here")
    args = parser.parse_args(argv)

    comparison = compare_games(
        read_games(args.arena_pgn), read_games(args.fastchess_pgn), args.player
    )
    report = format_comparison(comparison)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8", newline="\n")
    print(report, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
