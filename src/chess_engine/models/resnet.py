"""Residual convolutional backbone."""

from torch import Tensor, nn

from chess_engine.models.base import Backbone, grid_to_tokens

BOARD_SIZE = 8


class ResidualBlock(nn.Module):
    """conv-BN-ReLU-conv-BN plus the input, then ReLU (no conv biases: BN has its own)."""

    def __init__(self, filters: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(filters)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        y = self.relu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        out: Tensor = self.relu(x + y)
        return out


class ResNetBackbone(Backbone):
    """Stem convolution followed by ``blocks`` residual blocks of ``filters`` channels.

    ``d`` equals ``filters``. Padding keeps the 8x8 grid, so the output has one token per
    square.
    """

    def __init__(self, in_planes: int, blocks: int = 6, filters: int = 64) -> None:
        super().__init__()
        for name, value in (("in_planes", in_planes), ("blocks", blocks), ("filters", filters)):
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        self.d = filters
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(filters) for _ in range(blocks)))

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-2:] != (BOARD_SIZE, BOARD_SIZE):
            raise ValueError(f"Expected an 8x8 board, got {tuple(x.shape[-2:])}")
        return grid_to_tokens(self.blocks(self.stem(x)))
