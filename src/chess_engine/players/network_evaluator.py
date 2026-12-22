"""Evaluate boards with the network: one forward pass per batch, no gradients."""

from collections.abc import Sequence

import chess
import numpy as np
import torch
from torch import nn

from chess_engine.encoding.moves import move_to_index
from chess_engine.encoding.planes import encode_board
from chess_engine.players.evaluation import Evaluation


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max())
    probabilities: np.ndarray = shifted / shifted.sum()
    return probabilities


class NetworkEvaluator:
    """Turns a network into an ``Evaluator``.

    The network is moved to ``device`` and put in evaluation mode. Illegal moves are masked
    before the softmax by taking the softmax of the legal logits only, so their logits can
    never take probability, however large they are.
    """

    def __init__(self, network: nn.Module, device: torch.device) -> None:
        self.network = network.to(device).eval()
        self.device = device

    def evaluate(self, boards: Sequence[chess.Board]) -> list[Evaluation]:
        if not boards:
            return []
        # Check the boards first: a clear error before any work, and no forward pass wasted.
        legal = []
        for board in boards:
            moves = sorted(board.legal_moves, key=lambda move: move_to_index(move, board.turn))
            if not moves:
                raise ValueError(f"The board has no legal moves to evaluate: {board.fen()}")
            legal.append(moves)

        planes = np.stack([encode_board(board) for board in boards])
        with torch.inference_mode():
            output = self.network(torch.from_numpy(planes).to(self.device))
            policy = output.policy.double().cpu().numpy()
            value = output.value.double().cpu().numpy()

        evaluations = []
        for row, board in enumerate(boards):
            if not (np.isfinite(policy[row]).all() and np.isfinite(value[row]).all()):
                raise ValueError(f"The network gave non-finite logits for {board.fen()}")
            indices = [move_to_index(move, board.turn) for move in legal[row]]
            evaluations.append(
                Evaluation(
                    moves=tuple(legal[row]),
                    priors=_softmax(policy[row][indices]),
                    wdl=_softmax(value[row]),
                )
            )
        return evaluations
