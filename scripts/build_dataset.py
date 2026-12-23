"""Turn the stored games of a partition into a dataset of positions.

Usage:

    uv run python scripts/build_dataset.py configs/data/datasets/lichess_2026-09_train.yaml
    uv run python scripts/build_dataset.py <config> --workers 8 --force

Reads ``<data dir>/raw/<source>.pgn.zst`` (written by ``scripts/fetch_games.py``) and writes
``<data dir>/processed/<name>/``: one ``.npy`` per column plus ``manifest.json`` (see
``chess_engine.data.dataset``). A val or test config names the processed train it is compared
with (``reference``, for the novel view) and the datasets it must share no game with
(``disjoint_from``); a game found in two of them is an error and the new dataset is removed.
``every`` and ``max_games`` take one game in every K of a larger pool, at most N, so that the
partition is spread over the whole file.
The data directory comes from ``--data-dir``, ``CHESS_LAB_DATA_DIR`` or ``data_dir`` in
``configs/local.yaml`` (default: ``data/`` in the repository root). Existing results are kept
unless ``--force`` is given.

Exit status: 0 done (or already there), 1 error.
"""

import argparse
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from chess_engine.data.build import build_dataset
from chess_engine.data.dataset import read_manifest
from chess_engine.data.dataset_config import DatasetConfig
from chess_engine.data.partitions import check_disjoint
from chess_engine.tools import resolve_data_dir


def _existing(processed: Path, name: str, role: str) -> Path:
    path = processed / name
    if not (path / "manifest.json").is_file():
        raise FileNotFoundError(f"{role} {name!r} is not built: expected {path}")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML with name, source, partition...")
    parser.add_argument("--data-dir", type=Path, help="where data lives (see resolve_data_dir)")
    parser.add_argument("--workers", type=int, help="processes to encode with (config: workers)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing dataset")
    args = parser.parse_args(argv)

    try:
        config = DatasetConfig.from_yaml(args.config)
        data_dir = args.data_dir or resolve_data_dir()
        processed = data_dir / "processed"
        output = processed / config.name
        if (output / "manifest.json").exists() and not args.force:
            print(f"Results already exist: {output} (use --force to overwrite)")
            return 0
        pgn = data_dir / "raw" / f"{config.source}.pgn.zst"
        if not pgn.is_file():
            raise FileNotFoundError(f"source {config.source!r} is not fetched: expected {pgn}")
        reference = (
            _existing(processed, config.reference, "reference") if config.reference else None
        )
        others = [_existing(processed, name, "partition") for name in config.disjoint_from]
        workers = args.workers or config.workers
        print(f"{config.name} ({config.partition}): {pgn.name}, {workers} worker(s)")
        start = time.monotonic()

        def show(positions: int, games: int) -> None:
            print(
                f"[{time.monotonic() - start:6.0f}s] {games:,} games, {positions:,} positions",
                flush=True,
            )

        build_dataset(
            pgn,
            output,
            config.partition,
            reference=reference,
            workers=workers,
            chunk_positions=config.chunk_positions,
            every=config.every,
            max_games=config.max_games,
            force=args.force,
            progress=show,
        )
        try:
            check_disjoint([*others, output])
        except ValueError:
            shutil.rmtree(output)  # never leave a dataset that leaks into another partition
            raise
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    manifest = read_manifest(output)
    print(
        f"{manifest['games']:,} games, {manifest['positions']:,} positions "
        f"({manifest['positions_without_eval']:,} without evaluation), "
        f"{manifest['bytes'] / 1e6:,.1f} MB in {time.monotonic() - start:.1f} s"
    )
    if "duplicates" in manifest:
        print(f"Train duplicates: {manifest['duplicates']}")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
