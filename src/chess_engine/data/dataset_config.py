"""Configuration of one dataset of positions (``configs/data/datasets/*.yaml``)."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from chess_engine.data.dataset import PARTITIONS

_NAME = re.compile(r"[A-Za-z0-9._-]+")
_KEYS = {
    "name",
    "source",
    "partition",
    "reference",
    "disjoint_from",
    "workers",
    "chunk_positions",
    "every",
    "max_games",
}
DEFAULT_CHUNK_POSITIONS = 262_144


def _safe_name(key: str, value: Any) -> str:
    if not (isinstance(value, str) and _NAME.fullmatch(value) and value.strip(".")):
        raise ValueError(f"{key} must be a safe file name (letters, digits, . _ -): {value!r}")
    return value


def _positive(key: str, value: Any) -> int:
    if not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
        raise ValueError(f"{key} must be a positive integer: {value!r}")
    return value


@dataclass(frozen=True)
class DatasetConfig:
    """What to build: ``processed/<name>`` from ``raw/<source>.pgn.zst``.

    ``reference`` names the processed train used for the novel view (val and test only);
    ``disjoint_from`` lists the processed datasets that must share no game with this one.
    """

    name: str
    source: str
    partition: str
    reference: str | None = None
    disjoint_from: tuple[str, ...] = ()
    workers: int = 1
    chunk_positions: int = DEFAULT_CHUNK_POSITIONS
    every: int = 1  # take one game in every K of the source, in file order
    max_games: int | None = None  # and at most this many

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "DatasetConfig":
        """Build from a (YAML) mapping.

        Raises:
            ValueError: missing or unknown keys, or invalid values.
        """
        missing = sorted({"name", "source", "partition"} - set(data))
        unknown = sorted(set(data) - _KEYS)
        if missing or unknown:
            raise ValueError(f"missing keys {missing}, unknown keys {unknown}")
        partition = data["partition"]
        if partition not in PARTITIONS:
            raise ValueError(f"partition must be one of {PARTITIONS}: {partition!r}")
        reference = data.get("reference")
        if reference is not None:
            reference = _safe_name("reference", reference)
            if partition == "train":
                raise ValueError("a train dataset takes no reference train")
        others = data.get("disjoint_from", [])
        if not isinstance(others, list):
            raise ValueError(f"disjoint_from must be a list of names: {others!r}")
        return cls(
            name=_safe_name("name", data["name"]),
            source=_safe_name("source", data["source"]),
            partition=partition,
            reference=reference,
            disjoint_from=tuple(_safe_name("disjoint_from", other) for other in others),
            workers=_positive("workers", data.get("workers", 1)),
            chunk_positions=_positive(
                "chunk_positions", data.get("chunk_positions", DEFAULT_CHUNK_POSITIONS)
            ),
            every=_positive("every", data.get("every", 1)),
            max_games=None
            if data.get("max_games") is None
            else _positive("max_games", data["max_games"]),
        )

    @classmethod
    def from_yaml(cls, path: Path) -> "DatasetConfig":
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path} must be a mapping")
        try:
            return cls.from_mapping(data)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
