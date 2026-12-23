"""Build players from config entries."""

from collections.abc import Callable, Mapping
from typing import Any

from chess_engine.players.alphabeta import AlphaBetaPlayer
from chess_engine.players.base import Player
from chess_engine.players.random_player import RandomPlayer


def _random(default_seed: int, *, seed: int | None = None) -> Player:
    return RandomPlayer(default_seed if seed is None else seed)


def _alphabeta(_default_seed: int, *, depth: int = 3, quiescence: bool = True) -> Player:
    # The search is deterministic: there is no seed to use.
    return AlphaBetaPlayer(depth=depth, quiescence=quiescence)


def _network(
    default_seed: int,
    *,
    checkpoint: str,
    device: str = "auto",
    temperature: float = 0.0,
    seed: int | None = None,
) -> Player:
    # Imported here: the baselines must start without loading PyTorch.
    from chess_engine.players.network_player import load_network_player

    return load_network_player(
        checkpoint,
        device=device,
        temperature=temperature,
        seed=default_seed if seed is None else seed,
    )


# A factory receives the seed derived from the experiment seed, plus the options
# of the config entry as keyword arguments.
FACTORIES: dict[str, Callable[..., Player]] = {
    "random": _random,
    "alphabeta": _alphabeta,
    "network": _network,
}


def create_player(spec: Mapping[str, Any], default_seed: int) -> Player:
    """Create a player from ``{"type": ..., "name": optional, **options}``.

    Raises:
        ValueError: unknown type, or options the player does not accept.
    """
    options = dict(spec)
    kind = options.pop("type", None)
    name = options.pop("name", None)
    if kind not in FACTORIES:
        raise ValueError(f"Unknown player type {kind!r}; known: {sorted(FACTORIES)}")
    try:
        player = FACTORIES[kind](default_seed, **options)
    except TypeError as error:
        raise ValueError(f"Invalid options for player {kind!r}: {error}") from error
    if name is not None:
        player.name = name
    return player
