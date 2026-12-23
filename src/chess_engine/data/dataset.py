"""A dataset of positions on disk: one memory-mapped ``.npy`` per column plus a manifest.

Layout of a dataset directory (``format_version`` 2, docs/decisions/0015):

* ``manifest.json``: written last; a directory without it is not a dataset.
* One ``<column>.npy`` per column of ``COLUMNS`` (and ``train_count.npy`` when there is a
  reference train). Position ``i`` is row ``i`` of every column; positions of a game are
  contiguous and in game order. The legal moves have variable length, so they live in
  ``legal_indices`` and position ``i`` owns ``legal_indices[legal_offsets[i]:legal_offsets[i+1]]``.

Raw target data are kept as they come from the PGN, always **from White's point of view**:
``eval_kind`` (none, centipawns or mate), ``eval_value`` (centipawns, or moves to mate with the
sign of the side that mates) and ``result`` (1, 0, -1). The mixed target is built later from
them, so lambda and the WDL curve can change without reprocessing. ``time_forfeit`` marks the games
that ended on the clock (won or drawn: ``result`` tells them apart); nothing is filtered here.
"""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from chess_engine.data.packing import unpack_planes
from chess_engine.encoding.moves import POLICY_SIZE

FORMAT_VERSION = 2  # 2 added time_forfeit
MANIFEST = "manifest.json"
PARTITIONS = ("train", "val", "test")

EVAL_NONE = 0
EVAL_CP = 1
EVAL_MATE = 2

# name -> (dtype, shape of one row)
COLUMNS: dict[str, tuple[str, tuple[int, ...]]] = {
    "planes": ("uint8", (136,)),  # 17 bit planes, packed
    "halfmove": ("uint8", ()),  # clock, saturated at 100
    "repetition": ("uint8", ()),  # earlier occurrences of the position: 0, 1 or 2 (or more)
    "move_index": ("int16", ()),  # policy index of the move played
    "legal_offsets": ("int64", ()),  # N + 1 entries
    "legal_indices": ("int16", ()),  # policy indices of the legal moves, ascending per position
    "eval_kind": ("uint8", ()),
    "eval_value": ("int32", ()),
    "result": ("int8", ()),
    "time_forfeit": ("bool", ()),  # the game has Termination "Time forfeit"
    "white_to_move": ("bool", ()),
    "hash": ("uint64", ()),  # position identity (identity.py)
    "game": ("int32", ()),  # index of the game in the source
    "ply": ("int16", ()),  # number of moves played before this position
}
TRAIN_COUNT = ("uint32", ())


class TestPartitionLockedError(PermissionError):
    """The test partition was opened without ``allow_test=True``."""

    __test__ = False  # not a pytest class, despite the name


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write ``data`` to ``path`` so that it is either the old file or the whole new one."""
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(part, path)


def read_manifest(directory: Path) -> dict[str, Any]:
    """Manifest of a dataset directory, without opening any column.

    Raises:
        FileNotFoundError: there is no manifest (an unfinished or foreign directory).
        ValueError: it has an unsupported ``format_version``.
    """
    path = directory / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{directory} has no {MANIFEST}: it is not a finished dataset")
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format_version (expected {FORMAT_VERSION})")
    return manifest


def expand(compact: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Turn the packed form of a batch (``PositionDataset.compact``) into training arrays."""
    batch = {
        name: array
        for name, array in compact.items()
        if name not in ("halfmove", "repetition", "legal_counts", "legal_flat")
    }
    batch["planes"] = unpack_planes(compact["planes"], compact["halfmove"], compact["repetition"])
    counts = compact["legal_counts"]
    mask = np.zeros((len(counts), POLICY_SIZE), dtype=np.bool_)
    mask[np.repeat(np.arange(len(counts)), counts), compact["legal_flat"]] = True
    batch["legal_mask"] = mask
    return batch


class PositionDataset:
    """Read access to a dataset directory. Columns are memory-mapped on first use.

    Pickles as just its path and manifest, so a ``spawn`` worker maps the files itself.
    """

    def __init__(self, path: Path, manifest: dict[str, Any]) -> None:
        self.path = path
        self.manifest = manifest
        self._columns: dict[str, np.ndarray] | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {"path": self.path, "manifest": self.manifest}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.path = state["path"]
        self.manifest = state["manifest"]
        self._columns = None

    def __len__(self) -> int:
        return int(self.manifest["positions"])

    @property
    def partition(self) -> str:
        return str(self.manifest["partition"])

    @property
    def has_reference_counts(self) -> bool:
        return "train_count" in self.manifest["columns"]

    @property
    def columns(self) -> dict[str, np.ndarray]:
        """Every column as a read-only memory map."""
        if self._columns is None:
            self._columns = {
                name: np.load(self.path / column["file"], mmap_mode="r")
                for name, column in self.manifest["columns"].items()
            }
        return self._columns

    def compact(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        """The packed rows ``indices`` (an integer array): what is cheap to move to a device.

        ``planes`` stays packed (``uint8 [B, 136]``) next to ``halfmove`` and ``repetition``,
        and the legal moves come as ``legal_flat`` (their indices, concatenated) and
        ``legal_counts``. ``expand`` (here) or ``expand_torch`` (``loader``) unpack them.
        """
        columns = self.columns
        rows = np.asarray(indices, dtype=np.int64)
        offsets = columns["legal_offsets"]
        starts = np.asarray(offsets[rows])
        counts = np.asarray(offsets[rows + 1]) - starts
        row_starts = np.cumsum(counts) - counts
        flat_positions = np.repeat(starts - row_starts, counts) + np.arange(counts.sum())

        compact: dict[str, np.ndarray] = {
            "index": rows,
            "planes": np.asarray(columns["planes"][rows]),
            "halfmove": np.asarray(columns["halfmove"][rows]),
            "repetition": np.asarray(columns["repetition"][rows]),
            "legal_counts": counts,
            "legal_flat": np.asarray(columns["legal_indices"][flat_positions]),
            "move_index": np.asarray(columns["move_index"][rows], dtype=np.int64),
            "eval_kind": np.asarray(columns["eval_kind"][rows]),
            "eval_value": np.asarray(columns["eval_value"][rows]),
            "result": np.asarray(columns["result"][rows]),
            "time_forfeit": np.asarray(columns["time_forfeit"][rows]),
            "white_to_move": np.asarray(columns["white_to_move"][rows]),
        }
        if self.has_reference_counts:
            train_count = np.asarray(columns["train_count"][rows], dtype=np.int64)
            compact["train_count"] = train_count
            if self.partition != "train":
                compact["novel"] = train_count == 0
        return compact

    def batch(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        """Training arrays for the rows ``indices``: ``planes`` ``float32 [B, 20, 8, 8]``,
        ``legal_mask`` ``bool [B, 4168]``, ``move_index``, the raw target data and, when the
        dataset has a reference train, ``train_count`` (and ``novel`` for val and test)."""
        return expand(self.compact(indices))


def open_dataset(path: Path, *, allow_test: bool = False) -> PositionDataset:
    """Open a finished dataset.

    The test partition is only for closing a milestone: it is not opened unless
    ``allow_test=True`` is passed on purpose.

    Raises:
        FileNotFoundError: no manifest.
        ValueError: unsupported format version.
        TestPartitionLockedError: it is a test partition and ``allow_test`` is false.
    """
    manifest = read_manifest(path)
    if manifest["partition"] == "test" and not allow_test:
        raise TestPartitionLockedError(
            f"{path} is the test partition, reserved for closing a milestone; "
            "pass allow_test=True to open it on purpose"
        )
    return PositionDataset(path, manifest)
