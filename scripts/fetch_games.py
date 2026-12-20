"""Select games from a monthly Lichess dump, reading it in streaming, and store them.

Usage:

    uv run python scripts/fetch_games.py configs/data/lichess_2026-09_train.yaml
    uv run python scripts/fetch_games.py <config> --source path/to/lichess_db_....pgn.zst

The source (a URL or a local ``.pgn.zst``) is decompressed as it arrives and the run stops as soon
as the quota is met, so the whole month is never downloaded. Output goes to
``<data dir>/raw/<name>.pgn.zst`` plus ``<name>.manifest.json``; the data directory comes from
``--data-dir``, ``CHESS_LAB_DATA_DIR`` or ``data_dir`` in ``configs/local.yaml`` (default:
``data/`` in the repository root). Existing results are kept unless ``--force`` is given.

Exit status: 0 done, 1 error, 2 the source ended before the quota (the files are written and the
manifest says ``incomplete``).
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from chess_engine.data.lichess import FetchConfig, Progress, fetch_games
from chess_engine.data.source import SourceError
from chess_engine.tools import resolve_data_dir


def _megabytes(count: int | None) -> str:
    return "?" if count is None else f"{count / 1e6:,.1f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML with name, source, quota and filters")
    parser.add_argument("--source", help="path or URL to read instead of the one in the config")
    parser.add_argument("--data-dir", type=Path, help="where data lives (see resolve_data_dir)")
    parser.add_argument("--force", action="store_true", help="overwrite existing results")
    parser.add_argument("--progress-every", type=int, default=100_000, metavar="GAMES")
    parser.add_argument("--max-retries", type=int, default=5, help="reconnections without progress")
    args = parser.parse_args(argv)

    try:
        config = FetchConfig.from_yaml(args.config)
        output_dir = (args.data_dir or resolve_data_dir()) / "raw"
        manifest_path = output_dir / f"{config.name}.manifest.json"
        if manifest_path.exists() and not args.force:
            print(f"Results already exist: {manifest_path} (use --force to overwrite)")
            return 0
        source = args.source or config.source
        print(f"{config.name}: {config.quota:,} games from {source}")
        start = time.monotonic()

        def show(progress: Progress) -> None:
            elapsed = time.monotonic() - start
            print(
                f"[{elapsed:6.0f}s] examined {progress.examined:,} | "
                f"selected {progress.selected:,}/{progress.quota:,} | "
                f"read {_megabytes(progress.bytes_read)}/{_megabytes(progress.total_bytes)} MB",
                flush=True,
            )

        result = fetch_games(
            config,
            output_dir,
            source=args.source,
            progress=show,
            progress_every=args.progress_every,
            max_retries=args.max_retries,
        )
    except (SourceError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    manifest = result.manifest
    print(f"Examined {manifest['examined']:,} games, selected {manifest['selected']:,}.")
    print("Discarded by reason:")
    for reason, count in manifest["discarded"].items():
        print(f"  {reason:<22}{count:>12,}")
    print(f"Selected by termination: {manifest['selected_terminations']}")
    print(f"Selected correspondence games: {manifest['selected_correspondence']}")
    print(f"Wrote {result.pgn_path}")
    print(f"Wrote {result.manifest_path}")
    if not result.complete:
        print(f"INCOMPLETE: {manifest['note']}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
