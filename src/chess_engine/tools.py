"""Locate external binaries (Stockfish, fastchess) by configuration, never by fixed path.

Each tool is looked up, in this order, in:

1. its environment variable (``CHESS_LAB_STOCKFISH``, ``CHESS_LAB_FASTCHESS``);
2. the same-named key of ``configs/local.yaml`` (git-ignored; copy ``configs/local.example.yaml``).

The data directory (raw dumps, processed datasets) is resolved the same way, from
``CHESS_LAB_DATA_DIR`` or the ``data_dir`` key, and defaults to ``data/`` in the repository
root. Each git worktree has its own root, so point ``CHESS_LAB_DATA_DIR`` at one folder to
share the data between them.
"""

import os
from pathlib import Path
from typing import Any

import yaml

ENV_VARS = {"stockfish": "CHESS_LAB_STOCKFISH", "fastchess": "CHESS_LAB_FASTCHESS"}
DATA_DIR_ENV_VAR = "CHESS_LAB_DATA_DIR"
DATA_DIR_KEY = "data_dir"

ROOT = Path(__file__).resolve().parents[2]


class ToolError(RuntimeError):
    """An external tool cannot be used."""


class ToolNotConfiguredError(ToolError):
    """Neither the environment variable nor the config file gives a path."""


class ToolNotFoundError(ToolError):
    """The configured path is not an existing file."""


def default_config_path() -> Path:
    return ROOT / "configs" / "local.yaml"


def _read_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping of tool name to path")
    known = {*ENV_VARS, DATA_DIR_KEY}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; known: {sorted(known)}")
    return data


def _configured(name: str, config_path: Path) -> tuple[str, str] | None:
    """The configured path of ``name`` and where it came from, or ``None``."""
    from_env = os.environ.get(ENV_VARS[name])
    if from_env:
        return from_env, f"environment variable {ENV_VARS[name]}"
    from_file = _read_config(config_path).get(name)
    if from_file:
        return str(from_file), str(config_path)
    return None


def find_tool(name: str, config_path: Path | None = None) -> Path | None:
    """Path of a configured tool, or ``None`` if it is not configured.

    Raises:
        ToolNotFoundError: it is configured but the path is not a file.
        ValueError: unknown tool name or malformed config file.
    """
    if name not in ENV_VARS:
        raise ValueError(f"Unknown tool {name!r}; known: {sorted(ENV_VARS)}")
    config = config_path or default_config_path()
    found = _configured(name, config)
    if found is None:
        return None
    raw, source = found
    path = Path(raw).expanduser()
    if not path.is_file():
        raise ToolNotFoundError(
            f"{name} is configured as {path} ({source}), but that file does not exist"
        )
    return path


def resolve_tool(name: str, config_path: Path | None = None) -> Path:
    """Path of a tool, with an error that says how to configure it.

    Raises:
        ToolNotConfiguredError: no environment variable and no key in the config file.
        ToolNotFoundError: it is configured but the path is not a file.
        ValueError: unknown tool name or malformed config file.
    """
    path = find_tool(name, config_path)
    if path is None:
        config = config_path or default_config_path()
        raise ToolNotConfiguredError(
            f"{name} is not configured: set {ENV_VARS[name]} or add a '{name}:' key "
            f"to {config} (see configs/local.example.yaml)"
        )
    return path


def resolve_data_dir(config_path: Path | None = None) -> Path:
    """Directory for data (raw dumps, datasets): it does not have to exist yet.

    In order: the ``CHESS_LAB_DATA_DIR`` environment variable (a relative path is relative to
    the working directory), the ``data_dir`` key of ``configs/local.yaml`` (a relative path is
    relative to the repository root) and ``data/`` in the repository root. ``~`` is expanded.

    Raises:
        ValueError: ``data_dir`` is not a string, or the config file is malformed.
    """
    from_env = os.environ.get(DATA_DIR_ENV_VAR)
    if from_env:
        return Path(from_env).expanduser().absolute()
    config = config_path or default_config_path()
    from_file = _read_config(config).get(DATA_DIR_KEY)
    if from_file:
        if not isinstance(from_file, str):
            raise ValueError(f"{config}: {DATA_DIR_KEY} must be a path, got {from_file!r}")
        path = Path(from_file).expanduser()
        return path if path.is_absolute() else ROOT / path
    return ROOT / "data"
