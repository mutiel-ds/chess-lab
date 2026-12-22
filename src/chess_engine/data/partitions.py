"""Splits: no game in two partitions, and the counts behind the *novel* view.

``train_count`` is the number of times a position's identity appears in a train dataset: in
the train itself (every position counts itself) or, for val and test, in the *reference* train.
A val/test position is *novel* when that count is 0. Nothing is done with the repetitions here;
they are only counted, so that the training can weight them later (docs/decisions/0011 §6).
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from chess_engine.data.dataset import (
    TRAIN_COUNT,
    read_manifest,
    write_json_atomic,
)


class SplitOverlapError(ValueError):
    """A game is in two partitions (or twice in one)."""


def check_disjoint(directories: Sequence[Path]) -> None:
    """Fail if any game id is in more than one of the datasets. Reads only the manifests.

    Raises:
        SplitOverlapError: naming the first shared game and the two datasets.
    """
    owner: dict[str, str] = {}
    for directory in directories:
        manifest = read_manifest(directory)
        for game in manifest["game_ids"]:
            if game in owner:
                raise SplitOverlapError(
                    f"game {game} is in both {owner[game]!r} and {manifest['name']!r}"
                )
        owner.update({game: manifest["name"] for game in manifest["game_ids"]})


def count_in_train(hashes: np.ndarray, train_hashes: np.ndarray) -> np.ndarray:
    """For each hash, how many times it appears in ``train_hashes`` (``uint32``, 0 if never)."""
    distinct, counts = np.unique(train_hashes, return_counts=True)
    if len(distinct) == 0:
        return np.zeros(len(hashes), dtype=np.uint32)
    where = np.minimum(np.searchsorted(distinct, hashes), len(distinct) - 1)
    found = distinct[where] == hashes
    return np.where(found, counts[where], 0).astype(np.uint32)


def reference_entry(reference: Path) -> dict[str, Any]:
    """What a manifest records about the train it was compared with."""
    manifest = read_manifest(reference)
    return {
        "name": manifest["name"],
        "source_sha256": manifest["source"]["sha256"],
        "positions": manifest["positions"],
    }


def attach_counts(
    directory: Path, manifest: dict[str, Any], counts: np.ndarray, reference: dict[str, Any] | None
) -> None:
    """Write ``train_count.npy`` into ``directory`` and describe it in ``manifest`` (in memory).

    The caller writes the manifest afterwards, which is what makes the change visible.
    """
    file = directory / "train_count.npy"
    temporary = file.with_name(file.name + ".part")
    with temporary.open("wb") as handle:
        np.save(handle, counts.astype(TRAIN_COUNT[0]))
    os.replace(temporary, file)
    manifest["columns"]["train_count"] = {
        "file": file.name,
        "dtype": TRAIN_COUNT[0],
        "shape": [len(counts)],
        "bytes": file.stat().st_size,
    }
    manifest["bytes"] = sum(column["bytes"] for column in manifest["columns"].values())
    if reference is None:
        manifest.pop("reference", None)
    else:
        manifest["reference"] = reference


def set_reference(directory: Path, reference: Path) -> None:
    """Mark the novel view of a val/test dataset against the train dataset ``reference``.

    Replaces any previous reference. The test partition can be marked without opening it.

    Raises:
        ValueError: ``directory`` is a train dataset, or ``reference`` is not.
    """
    manifest = read_manifest(directory)
    if manifest["partition"] == "train":
        raise ValueError("a train dataset counts its own positions; it takes no reference train")
    if read_manifest(reference)["partition"] != "train":
        raise ValueError(f"the reference {reference} is not a train dataset")
    counts = count_in_train(
        np.load(directory / "hash.npy", mmap_mode="r"),
        np.load(reference / "hash.npy", mmap_mode="r"),
    )
    attach_counts(directory, manifest, counts, reference_entry(reference))
    write_json_atomic(directory / "manifest.json", manifest)
