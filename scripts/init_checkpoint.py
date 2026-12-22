"""Create a checkpoint with random weights from a model YAML, to try everything before training.

Usage:

    uv run python scripts/init_checkpoint.py configs/models/resnet6x64.yaml --seed 0

Writes ``checkpoints/<yaml name>_seed<seed>.pt`` (ignored by Git) unless ``--output`` is given.
It refuses to overwrite a file unless ``--force`` is given. The network is not trained: a player
made from this checkpoint plays legal but meaningless moves, so it says nothing about strength.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from chess_engine.models import build_network, load_model_config, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def default_output(model_config: Path, seed: int) -> Path:
    return ROOT / "checkpoints" / f"{model_config.stem}_seed{seed}.pt"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "model_config", type=Path, help="model YAML, e.g. configs/models/resnet6x64.yaml"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the initial weights")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="overwrite an existing checkpoint")
    args = parser.parse_args(argv)

    output = args.output or default_output(args.model_config, args.seed)
    if output.exists() and not args.force:
        raise SystemExit(f"{output} already exists; use --force to overwrite it")
    try:
        network = build_network(load_model_config(args.model_config), seed=args.seed)
    except ValueError as error:
        raise SystemExit(f"{args.model_config}: {error}") from error
    parameters = sum(parameter.numel() for parameter in network.parameters())
    save_checkpoint(
        output,
        network,
        metadata={"init": "random", "seed": args.seed, "model_config_file": args.model_config.name},
    )
    print(f"Wrote {output.name}: random weights, seed {args.seed}, {parameters} parameters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
