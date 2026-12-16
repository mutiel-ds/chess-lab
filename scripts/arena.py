"""Run a match described by a YAML config."""

from collections.abc import Sequence
from pathlib import Path


def load_config(path: Path) -> dict:
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    raise NotImplementedError
