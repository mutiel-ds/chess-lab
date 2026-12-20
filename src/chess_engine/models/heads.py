"""Policy and value heads over the ``[B, 64, d]`` tokens."""

import math

import torch
from torch import Tensor, nn

from chess_engine.models.base import PolicyHead, ValueHead

PROMOTION_FIRST_TOKEN = 48  # oriented a7; tokens 48..55 are the 7th rank
PROMOTION_FILES = 8
PROMOTION_UNITS = 9  # direction (3) * piece (3), see docs/decisions/0002
WDL_CLASSES = 3


def _check_positive(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


def _promotion_logits(proj: nn.Linear, tokens: Tensor) -> Tensor:
    """``d -> 9`` on the 8 tokens of the 7th rank: logits ``4096 + file * 9 + unit``."""
    seventh = tokens[:, PROMOTION_FIRST_TOKEN : PROMOTION_FIRST_TOKEN + PROMOTION_FILES]
    logits: Tensor = proj(seventh).flatten(1)  # [B, 8, 9] -> [B, 72], file-major
    return logits


class FromToPolicyHead(PolicyHead):
    """Origin-destination by scalar product: ``logit[o, t] = <from(x_o), to(x_t)> / sqrt(dim)``.

    The destination also reads its own token, so a square is described once (by the
    backbone) and used in both roles. Cost: two ``d -> dim`` projections, independent of
    the 64 squares. ``from_proj``, ``to_proj`` and ``promotion_proj`` are public so tests and
    probes can inspect them.
    """

    def __init__(self, d: int, dim: int = 64) -> None:
        super().__init__()
        _check_positive("dim", dim)
        self.d = d
        self.dim = dim
        self.from_proj = nn.Linear(d, dim)
        self.to_proj = nn.Linear(d, dim)
        self.promotion_proj = nn.Linear(d, PROMOTION_UNITS)

    def forward(self, tokens: Tensor) -> Tensor:
        origin = self.from_proj(tokens)
        destination = self.to_proj(tokens)
        scores = torch.einsum("bok,btk->bot", origin, destination) / math.sqrt(self.dim)
        return torch.cat([scores.flatten(1), _promotion_logits(self.promotion_proj, tokens)], dim=1)


class LinearFromToPolicyHead(PolicyHead):
    """Alternative: a linear ``d -> 64`` per token; ``logit[o, t] = W[t] . x_o + b[t]``.

    The destination is only a position in the output vector, with no embedding of the
    destination square: the origin token must encode everything about where it can go.
    """

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = d
        self.to_squares = nn.Linear(d, 64)
        self.promotion_proj = nn.Linear(d, PROMOTION_UNITS)

    def forward(self, tokens: Tensor) -> Tensor:
        return torch.cat(
            [self.to_squares(tokens).flatten(1), _promotion_logits(self.promotion_proj, tokens)],
            dim=1,
        )


class WDLValueHead(ValueHead):
    """Win/draw/loss logits: per-token ``d -> token_dim`` and ReLU, flatten the 64 tokens,
    then ``hidden`` units and 3 outputs.

    Flattening (instead of pooling) keeps which square each feature comes from. The output
    is logits, not probabilities, in the order win, draw, loss for the side to move.
    """

    def __init__(self, d: int, token_dim: int = 8, hidden: int = 128) -> None:
        super().__init__()
        _check_positive("token_dim", token_dim)
        _check_positive("hidden", hidden)
        self.d = d
        self.reduce = nn.Linear(d, token_dim)
        self.mix = nn.Linear(64 * token_dim, hidden)
        self.out = nn.Linear(hidden, WDL_CLASSES)
        self.relu = nn.ReLU()

    def forward(self, tokens: Tensor) -> Tensor:
        y = self.relu(self.reduce(tokens)).flatten(1)
        logits: Tensor = self.out(self.relu(self.mix(y)))
        return logits
