"""Build players from config entries."""

from collections.abc import Mapping
from typing import Any

from chess_engine.players.base import Player


def create_player(spec: Mapping[str, Any], default_seed: int) -> Player:
    raise NotImplementedError
