"""Run a match described by a YAML config.

Usage:

    uv run python scripts/arena.py configs/arena/random_vs_random.yaml

Writes ``games.pgn`` and ``summary.txt`` to ``results/<config name>/``. Relative
paths inside the config are resolved against the repository root.
"""

import argparse
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from chess_engine.eval.arena import run_match, to_pgn
from chess_engine.eval.openings import load_openings
from chess_engine.eval.report import format_summary
from chess_engine.players.registry import create_player

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = {"seed", "players", "openings", "pairs", "control"}
OPTIONAL = {"claim_draws", "output_dir"}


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
    config.setdefault("claim_draws", True)
    if not isinstance(config["claim_draws"], bool):
        raise ValueError(f"{path}: claim_draws must be true or false")
    if not isinstance(config["players"], list) or len(config["players"]) != 2:
        raise ValueError(f"{path}: players must list exactly two entries")
    return config


def resolve_paths(spec: dict[str, Any]) -> dict[str, Any]:
    """The player entry with a relative ``checkpoint`` resolved against the repository root."""
    checkpoint = spec.get("checkpoint")
    if isinstance(checkpoint, str) and not Path(checkpoint).is_absolute():
        return {**spec, "checkpoint": str(ROOT / checkpoint)}
    return spec


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    seed = config["seed"]
    players = [
        # A string seed is hashed deterministically, one stream per player.
        create_player(
            resolve_paths(spec), default_seed=random.Random(f"{seed}:{index}").getrandbits(32)
        )
        for index, spec in enumerate(config["players"])
    ]
    openings = load_openings(ROOT / config["openings"])

    player_a, player_b = players
    match = run_match(player_a, player_b, openings, config["pairs"], config["claim_draws"])

    summary = f"Semilla: {seed}\nAperturas: {config['openings']} ({len(openings)})\n"
    summary += format_summary(match, control=config["control"], claim_draws=config["claim_draws"])

    out = args.output_dir or ROOT / config.get("output_dir", f"results/{args.config.stem}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "games.pgn").write_text(to_pgn(match), encoding="utf-8", newline="\n")
    (out / "summary.txt").write_text(summary, encoding="utf-8", newline="\n")
    print(summary, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
