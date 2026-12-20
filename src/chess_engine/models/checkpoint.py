"""Device-independent checkpoints (``torch.save`` of plain containers and CPU tensors).

The file holds ``format_version``, the resolved model config, the weights on the CPU,
free-form ``metadata`` and an optional ``training_state`` (optimizer, step, seeds...: filled
by the training code). Everything is loaded with ``weights_only=True``, so a checkpoint
cannot run code, and nothing needs the device it was saved from.
"""

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from chess_engine.models.network import Network
from chess_engine.models.registry import build_network

FORMAT_VERSION = 1
SUPPORTED_VERSIONS = (FORMAT_VERSION,)
REQUIRED_KEYS = ("format_version", "model_config", "state_dict", "metadata", "training_state")


@dataclass
class Checkpoint:
    """A loaded checkpoint; ``network`` is on the CPU, in eval mode, with the weights loaded."""

    network: Network
    model_config: dict[str, Any]
    metadata: dict[str, Any]
    training_state: dict[str, Any] | None


def save_checkpoint(
    path: Path | str,
    network: Network,
    *,
    metadata: Mapping[str, Any] | None = None,
    training_state: Mapping[str, Any] | None = None,
) -> None:
    """Write ``network`` to ``path`` atomically (temporary file in the same folder, then rename).

    ``metadata`` and ``training_state`` must be made of dicts, lists, numbers, strings and
    tensors (what ``weights_only`` loading accepts). ``torch_version`` is added to the
    metadata.

    Raises:
        ValueError: the network has no config (it was not made by ``build_network``).
    """
    if network.config is None:
        raise ValueError("The network has no config to save; create it with build_network")
    path = Path(path)
    payload = {
        "format_version": FORMAT_VERSION,
        "model_config": network.config,
        "state_dict": {
            name: tensor.detach().cpu() for name, tensor in network.state_dict().items()
        },
        "metadata": {"torch_version": str(torch.__version__), **(metadata or {})},
        "training_state": dict(training_state) if training_state is not None else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_checkpoint(path: Path | str) -> Checkpoint:
    """Read a checkpoint and rebuild its network from the file alone.

    Raises:
        ValueError: the file is not a checkpoint or its format version is unknown.
    """
    raw = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or any(key not in raw for key in REQUIRED_KEYS):
        raise ValueError(f"{path} is not a chess_engine checkpoint")
    if raw["format_version"] not in SUPPORTED_VERSIONS:
        raise ValueError(
            f"{path} has checkpoint format version {raw['format_version']}; "
            f"this code supports: {', '.join(map(str, SUPPORTED_VERSIONS))}"
        )
    network = build_network(raw["model_config"], seed=0)
    network.load_state_dict(raw["state_dict"])
    network.eval()
    return Checkpoint(network, raw["model_config"], raw["metadata"], raw["training_state"])
