"""A player that picks its move with the network (and a search, ``NoSearch`` for now)."""

from pathlib import Path

import chess

from chess_engine.device import resolve_device
from chess_engine.models import load_checkpoint
from chess_engine.players.network_evaluator import NetworkEvaluator
from chess_engine.players.search import NoSearch, Search


class NetworkPlayer:
    """``Player`` made of a ``Search`` and the evaluator it queries."""

    def __init__(self, search: Search, evaluator: NetworkEvaluator, name: str) -> None:
        self.search = search
        self.evaluator = evaluator
        self.name = name

    def new_game(self) -> None:
        pass  # nothing is kept between games; the random stream is deliberately not reseeded

    def select_move(self, board: chess.Board) -> chess.Move:
        return self.search.select_move(board, self.evaluator)


def load_network_player(
    checkpoint: Path | str,
    device: str = "auto",
    temperature: float = 0.0,
    seed: int = 0,
) -> NetworkPlayer:
    """Player of a checkpoint, in evaluation mode on ``device`` (``"auto"``, ``"cpu"``, ...).

    Raises:
        ValueError: the file does not exist or is not a checkpoint, or the temperature is
            not valid.
        RuntimeError: ``device`` is not available here (there is no silent fallback).
    """
    path = Path(checkpoint)
    if not path.is_file():
        raise ValueError(f"Checkpoint not found: {path}")
    search = NoSearch(temperature, seed)
    network = load_checkpoint(path).network
    evaluator = NetworkEvaluator(network, resolve_device(device))
    name = f"network({path.stem}"
    if temperature > 0:
        name += f",T={temperature:g},seed={seed}"
    return NetworkPlayer(search, evaluator, name + ")")
