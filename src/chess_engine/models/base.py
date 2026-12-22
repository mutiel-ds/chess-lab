"""Contracts of the interchangeable pieces of the network (see SPEC.md §4).

Anything that honors one of these contracts can replace the ResNet or the heads without
touching the rest: shapes in and out are the whole interface.
"""

from abc import ABC, abstractmethod
from typing import NamedTuple

from torch import Tensor, nn


class NetworkOutput(NamedTuple):
    """What the whole network returns for a batch of positions."""

    policy: Tensor
    """Logits ``[B, 4168]``, indexed as in ``encoding/moves.py``. Illegal moves are NOT masked."""
    value: Tensor
    """Logits ``[B, 3]`` in the order win, draw, loss for the side to move. Not probabilities:
    apply a softmax (or a log-softmax inside the loss) to get them."""


class Backbone(nn.Module, ABC):
    """``[B, 20, 8, 8]`` planes -> ``[B, 64, d]``: one vector per square.

    Token ``i`` is the oriented square ``i = rank * 8 + file``, the numbering of
    ``python-chess`` (``chess.A1 == 0``, ``chess.H8 == 63``), and ``d`` is exposed
    so the heads can be sized from it.
    """

    d: int

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor: ...


class PolicyHead(nn.Module, ABC):
    """``[B, 64, d]`` tokens -> policy logits ``[B, 4168]`` (docs/decisions/0002).

    Indices ``0..4095`` are ``origin * 64 + destination``; ``4096..4167`` are the
    underpromotions, ``4096 + file * 9 + direction * 3 + piece``. It does not mask illegal
    moves: the loss and the player do that.
    """

    d: int

    @abstractmethod
    def forward(self, tokens: Tensor) -> Tensor: ...


class ValueHead(nn.Module, ABC):
    """``[B, 64, d]`` tokens -> logits ``[B, 3]`` (win, draw, loss of the side to move)."""

    d: int

    @abstractmethod
    def forward(self, tokens: Tensor) -> Tensor: ...


def grid_to_tokens(grid: Tensor) -> Tensor:
    """``[B, d, 8, 8]`` (rank, file) -> ``[B, 64, d]`` with token ``rank * 8 + file``.

    Flattening the last two axes gives ``rank * 8 + file`` as long as rank is the first of
    them. Swapping them (``transpose`` before ``flatten``) keeps the shape and silently
    numbers the squares by file first, so the order is pinned by a test.
    """
    return grid.flatten(2).transpose(1, 2)
