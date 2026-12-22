"""Run a match with fastchess, described by a YAML config.

Usage:

    uv run python scripts/fastchess_match.py configs/fastchess/alphabeta_d2_vs_d3.yaml
    uv run python scripts/fastchess_match.py <config> --dry-run     # print the command only

Needs the fastchess binary (and Stockfish if the match uses it), configured through
``CHESS_LAB_FASTCHESS`` / ``CHESS_LAB_STOCKFISH`` or ``configs/local.yaml``. Writes ``games.pgn``,
``summary.txt``, ``fastchess.log`` and ``command.txt`` to ``results/<config name>/``. Relative
paths inside the config are resolved against the repository root.
"""

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from chess_engine.eval.fastchess import (
    MatchConfig,
    build_command,
    engine_from_spec,
    run_fastchess,
)
from chess_engine.tools import ToolError, resolve_tool

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = {"engines", "tc", "openings", "rounds", "concurrency", "control"}
OPTIONAL = {"player", "output_dir"}


def load_config(path: Path) -> dict[str, Any]:
    """Read and check a match config.

    Raises:
        ValueError: missing or unknown keys, or values of the wrong shape.
    """
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} is not a mapping")
    missing = REQUIRED - config.keys()
    unknown = config.keys() - REQUIRED - OPTIONAL
    if missing or unknown:
        raise ValueError(f"{path}: missing keys {sorted(missing)}, unknown {sorted(unknown)}")
    if not isinstance(config["engines"], list) or len(config["engines"]) != 2:
        raise ValueError(f"{path}: engines must list exactly two engines")
    return config


def build_match(config: dict[str, Any]) -> tuple[Path, MatchConfig, str]:
    """Binary, match and name of the player under test, resolving tools by configuration."""
    stockfish = None
    if any(entry.get("type") == "stockfish" for entry in config["engines"]):
        stockfish = resolve_tool("stockfish")
    engines = tuple(engine_from_spec(entry, stockfish, root=ROOT) for entry in config["engines"])
    match = MatchConfig(
        engines=engines,
        tc=str(config["tc"]),
        openings=ROOT / config["openings"],
        rounds=config["rounds"],
        concurrency=config["concurrency"],
    )
    return resolve_tool("fastchess"), match, config.get("player", engines[0].name)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    try:
        binary, match, player = build_match(config)
    except ToolError as error:
        raise SystemExit(str(error)) from error

    out = args.output_dir or ROOT / config.get("output_dir", f"results/{args.config.stem}")
    if args.dry_run:
        print(subprocess.list2cmdline(build_command(binary, match, out / "games.pgn")))
        return 0

    result = run_fastchess(binary, match, out, control=config["control"], player=player)
    print(result.summary, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
