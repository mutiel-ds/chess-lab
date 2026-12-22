"""Helpers shared by the network player tests (tiny networks: CPU and fast)."""

import chess
import torch
from torch import nn

from chess_engine.encoding.moves import POLICY_SIZE, move_to_index
from chess_engine.models import NetworkOutput

TINY_CONFIG = {
    "encoder": "planes20",
    "backbone": {"name": "resnet", "blocks": 1, "filters": 8},
    "policy_head": {"name": "from_to", "dim": 8},
    "value_head": {"name": "wdl", "token_dim": 2, "hidden": 8},
}


class ForcedNetwork(nn.Module):
    """A fake network that answers the same logits for every board of the batch."""

    def __init__(self) -> None:
        super().__init__()
        self.policy = torch.zeros(POLICY_SIZE)
        self.value = torch.zeros(3)
        self.last_input: torch.Tensor | None = None
        self.calls = 0
        self.inference_mode_seen = False

    def prefer(self, move: chess.Move, turn: chess.Color, logit: float = 1e4) -> "ForcedNetwork":
        self.policy = torch.zeros(POLICY_SIZE)
        self.policy[move_to_index(move, turn)] = logit
        return self

    def forward(self, x: torch.Tensor) -> NetworkOutput:
        self.last_input = x.detach().clone()
        self.calls += 1
        self.inference_mode_seen = torch.is_inference_mode_enabled()
        batch = x.shape[0]
        return NetworkOutput(
            self.policy.to(x.device).repeat(batch, 1), self.value.to(x.device).repeat(batch, 1)
        )


def random_positions(count, seed=0):
    """Positions (with history) taken from random games, every side and many phases."""
    import random

    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        board = chess.Board()
        while not board.is_game_over() and len(boards) < count:
            board.push(rng.choice(list(board.legal_moves)))
            if rng.random() < 0.25:
                boards.append(board.copy())
    return boards
