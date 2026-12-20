"""Select games from a monthly Lichess dump in streaming, store them, and read them back.

``fetch_games`` decompresses the ``.pgn.zst`` as it arrives, applies the header filters of
``filters.py``, stops as soon as the quota is met and writes:

* ``<name>.pgn.zst``: the chosen games, with their original text (``[%eval]`` and ``[%clk]``
  included);
* ``<name>.manifest.json``: origin, ``ETag``, bytes read, filters, quota, counts per discard
  reason and the id of every chosen game. It is written last, so a run that dies half way never
  leaves something that looks complete.

``iter_games`` reads the stored games back as ``chess.pgn.Game`` for the dataset builder.
"""

import hashlib
import io
import json
import os
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess.pgn
import yaml
import zstandard

from chess_engine.data.filters import REASONS, Filters, discard_reason, game_id
from chess_engine.data.rawgames import split_games
from chess_engine.data.source import open_source

FORMAT_VERSION = 1
COMPRESSION_LEVEL = 10
_NAME = re.compile(r"[A-Za-z0-9._-]+")
_CONFIG_KEYS = {"name", "source", "quota", "filters"}


class PgnError(ValueError):
    """A stored game has PGN errors (python-chess would silently cut it short)."""


@dataclass(frozen=True)
class FetchConfig:
    """What to fetch: where from, how many games, which games, and the name of the output."""

    name: str
    source: str  # path of a .pgn.zst or URL
    quota: int
    filters: Filters

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "FetchConfig":
        """Build from a (YAML) mapping.

        Raises:
            ValueError: missing or unknown keys, or invalid values.
        """
        missing = sorted({"name", "source", "quota"} - set(data))
        unknown = sorted(set(data) - _CONFIG_KEYS)
        if missing or unknown:
            raise ValueError(f"missing keys {missing}, unknown keys {unknown}")
        name, source, quota = data["name"], data["source"], data["quota"]
        if not (isinstance(name, str) and _NAME.fullmatch(name) and name.strip(".")):
            raise ValueError(f"name must be a safe file name (letters, digits, . _ -): {name!r}")
        if not (isinstance(source, str) and source):
            raise ValueError(f"source must be a path or URL: {source!r}")
        if not (isinstance(quota, int) and not isinstance(quota, bool) and quota > 0):
            raise ValueError(f"quota must be a positive integer: {quota!r}")
        return cls(name, source, quota, Filters.from_mapping(data.get("filters") or {}))

    @classmethod
    def from_yaml(cls, path: Path) -> "FetchConfig":
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path} must be a mapping")
        try:
            return cls.from_mapping(data)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error


@dataclass(frozen=True)
class Progress:
    examined: int
    selected: int
    quota: int
    bytes_read: int
    total_bytes: int | None
    finished: bool = False


@dataclass(frozen=True)
class FetchResult:
    pgn_path: Path
    manifest_path: Path
    manifest: dict[str, Any]

    @property
    def complete(self) -> bool:
        return bool(self.manifest["status"] == "complete")


def _atomic_replace(temporary: Path, final: Path) -> None:
    os.replace(temporary, final)


def fetch_games(
    config: FetchConfig,
    output_dir: Path,
    *,
    source: str | None = None,
    progress: Callable[[Progress], None] | None = None,
    progress_every: int = 100_000,
    **http_options: Any,
) -> FetchResult:
    """Stream the dump, keep the first ``config.quota`` games that pass the filters.

    ``source`` replaces ``config.source`` (for example a file downloaded by hand). The other
    options (``max_retries``, ``backoff``, ``sleep``...) configure the HTTP reader.

    Raises:
        SourceError: the origin cannot be read, or it changed during the read.
        TruncatedDumpError: the dump ends in the middle of a game.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = output_dir / f"{config.name}.pgn.zst"
    manifest_path = output_dir / f"{config.name}.manifest.json"
    pgn_part = pgn_path.with_name(pgn_path.name + ".part")
    manifest_part = manifest_path.with_name(manifest_path.name + ".part")
    location = source or config.source

    discarded: Counter[str] = Counter()
    terminations: Counter[str] = Counter()
    results: Counter[str] = Counter()
    ids: list[str] = []
    correspondence = 0
    examined = 0

    try:
        with open_source(location, **http_options) as origin:

            def report(finished: bool) -> None:
                if progress is not None:
                    progress(
                        Progress(
                            examined,
                            len(ids),
                            config.quota,
                            origin.bytes_read,
                            origin.info.size,
                            finished,
                        )
                    )

            reader = zstandard.ZstdDecompressor().stream_reader(origin, read_across_frames=True)
            compressor = zstandard.ZstdCompressor(level=COMPRESSION_LEVEL, write_checksum=True)
            with (
                pgn_part.open("wb") as handle,
                compressor.stream_writer(handle, closefd=False) as out,
            ):
                for game in split_games(reader):
                    examined += 1
                    reason = discard_reason(config.filters, game)
                    if reason is not None:
                        discarded[reason] += 1
                    else:
                        out.write(game.raw)
                        ids.append(game_id(game.headers) or "")
                        terminations[game.headers.get("Termination", "?")] += 1
                        results[game.headers["Result"]] += 1
                        correspondence += game.headers.get("TimeControl") == "-"
                    if examined % progress_every == 0:
                        report(False)
                    if len(ids) >= config.quota:
                        break
            report(True)
            origin_info = {
                "location": origin.info.location,
                "etag": origin.info.etag,
                "last_modified": origin.info.last_modified,
                "size": origin.info.size,
                "bytes_read": origin.bytes_read,
            }

        complete = len(ids) >= config.quota
        output_bytes = pgn_part.read_bytes()
        manifest: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "name": config.name,
            "status": "complete" if complete else "incomplete",
            "note": None
            if complete
            else (
                f"The source ended after {len(ids)} selected games, before the quota of "
                f"{config.quota}; {examined} games were examined."
            ),
            "quota": config.quota,
            "selected": len(ids),
            "examined": examined,
            "source": origin_info,
            "filters": config.filters.to_dict(),
            "discarded": {reason: discarded[reason] for reason in REASONS},
            "selected_terminations": dict(sorted(terminations.items())),
            "selected_results": dict(sorted(results.items())),
            "selected_correspondence": correspondence,
            "game_ids": ids,
            "output": {
                "file": pgn_path.name,
                "bytes": len(output_bytes),
                "sha256": hashlib.sha256(output_bytes).hexdigest(),
            },
        }
        manifest_part.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        # The manifest is the mark of a finished run: remove the old one before the new PGN
        # appears, and put the new one last.
        manifest_path.unlink(missing_ok=True)
        _atomic_replace(pgn_part, pgn_path)
        _atomic_replace(manifest_part, manifest_path)
    finally:
        pgn_part.unlink(missing_ok=True)
        manifest_part.unlink(missing_ok=True)

    return FetchResult(pgn_path, manifest_path, manifest)


def read_manifest(path: Path) -> dict[str, Any]:
    """Read a manifest written by ``fetch_games``.

    Raises:
        ValueError: it is not a manifest of a version this code understands.
    """
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format_version (expected {FORMAT_VERSION})")
    return manifest


def iter_games(path: Path) -> Iterator[chess.pgn.Game]:
    """The stored games of a ``.pgn.zst``, one at a time, as ``chess.pgn.Game``.

    ``python-chess`` does not fail on an illegal or unreadable move: it records the problem in
    ``game.errors`` and returns the game cut at that point. Training on cut games would be a
    silent bias, so any such game raises ``PgnError`` here.
    """
    with path.open("rb") as handle:
        reader = zstandard.ZstdDecompressor().stream_reader(handle, read_across_frames=True)
        text = io.TextIOWrapper(reader, encoding="utf-8")
        while (game := chess.pgn.read_game(text)) is not None:
            if game.errors:
                problems = "; ".join(str(error) for error in game.errors)
                site = game.headers.get("Site", "unknown site")
                raise PgnError(f"game {site} has PGN errors: {problems}")
            yield game
