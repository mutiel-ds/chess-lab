"""Build a network from a model config (the keys of the SPEC.md §4 example).

Style as in ``players/registry.py``: an unknown name or option raises ``ValueError`` that
lists the valid ones. The config is resolved (defaults filled in) before building and
stored on the network, so a checkpoint keeps working if a default changes later.
"""

import copy
import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import yaml

from chess_engine.encoding.planes import NUM_PLANES
from chess_engine.models.base import Backbone, PolicyHead, ValueHead
from chess_engine.models.heads import FromToPolicyHead, LinearFromToPolicyHead, WDLValueHead
from chess_engine.models.network import Network
from chess_engine.models.resnet import ResNetBackbone

# Encoder name -> number of input planes.
ENCODERS: dict[str, int] = {"planes20": NUM_PLANES}
# Each factory takes the size it depends on first (input planes, or the backbone's d);
# its remaining parameters are the options of the config entry.
BACKBONES: dict[str, Callable[..., Backbone]] = {"resnet": ResNetBackbone}
POLICY_HEADS: dict[str, Callable[..., PolicyHead]] = {
    "from_to": FromToPolicyHead,
    "linear_from_to": LinearFromToPolicyHead,
}
VALUE_HEADS: dict[str, Callable[..., ValueHead]] = {"wdl": WDLValueHead}

KEYS = ("encoder", "backbone", "policy_head", "value_head")


def load_model_config(path: Path | str) -> dict[str, Any]:
    """Read a model YAML (for example ``configs/models/resnet6x64.yaml``)."""
    content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"A model config must be a mapping, got {type(content).__name__}")
    return content


def _resolve(kind: str, spec: Any, factories: Mapping[str, Callable[..., Any]]) -> dict[str, Any]:
    """``"name"`` or ``{name: ..., **options}`` -> ``{name, **every option with its default}``."""
    if isinstance(spec, str):
        spec = {"name": spec}
    if not isinstance(spec, Mapping):
        raise ValueError(f"{kind} must be a name or a mapping with 'name', got {spec!r}")
    options = dict(spec)
    if "name" not in options:
        raise ValueError(f"{kind} needs a 'name'; known: {', '.join(sorted(factories))}")
    name = options.pop("name")
    if name not in factories:
        raise ValueError(f"Unknown {kind} {name!r}; known: {', '.join(sorted(factories))}")
    parameters = list(inspect.signature(factories[name]).parameters.values())[1:]
    valid = sorted(parameter.name for parameter in parameters)
    unknown = sorted(set(options) - set(valid))
    if unknown:
        raise ValueError(
            f"Unknown option {unknown[0]!r} for {kind} {name!r}; "
            f"valid options: {', '.join(valid) or 'none'}"
        )
    resolved: dict[str, Any] = {"name": name}
    for parameter in parameters:
        if parameter.name in options:
            resolved[parameter.name] = options[parameter.name]
        elif parameter.default is inspect.Parameter.empty:
            raise ValueError(f"{kind} {name!r} needs the option {parameter.name!r}")
        else:
            resolved[parameter.name] = parameter.default
    return resolved


def _create(
    factories: Mapping[str, Callable[..., Any]], size: int, resolved: dict[str, Any]
) -> Any:
    options = {key: value for key, value in resolved.items() if key != "name"}
    return factories[resolved["name"]](size, **options)


def build_network(config: Mapping[str, Any], seed: int | None = None) -> Network:
    """Create the network described by ``config`` on the CPU.

    With ``seed`` the initial weights are reproducible and the global random state is left
    as it was.

    Raises:
        ValueError: unknown or missing key, unknown name or option, or invalid sizes.
    """
    unknown = sorted(set(config) - set(KEYS))
    if unknown:
        raise ValueError(
            f"Unknown model config key {unknown[0]!r}; known: {', '.join(sorted(KEYS))}"
        )
    for key in KEYS:
        if key not in config:
            raise ValueError(f"Missing model config key {key!r}")
    encoder = config["encoder"]
    if encoder not in ENCODERS:
        raise ValueError(f"Unknown encoder {encoder!r}; known: {', '.join(sorted(ENCODERS))}")
    resolved = {
        "encoder": encoder,
        "backbone": _resolve("backbone", config["backbone"], BACKBONES),
        "policy_head": _resolve("policy_head", config["policy_head"], POLICY_HEADS),
        "value_head": _resolve("value_head", config["value_head"], VALUE_HEADS),
    }
    with torch.random.fork_rng(devices=[]):
        if seed is not None:
            torch.manual_seed(seed)
        backbone = _create(BACKBONES, ENCODERS[encoder], resolved["backbone"])
        network = Network(
            backbone,
            _create(POLICY_HEADS, backbone.d, resolved["policy_head"]),
            _create(VALUE_HEADS, backbone.d, resolved["value_head"]),
            copy.deepcopy(resolved),
        )
    return network
