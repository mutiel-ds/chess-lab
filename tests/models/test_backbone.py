import chess
import pytest
import torch

from chess_engine.models.base import Backbone, grid_to_tokens
from chess_engine.models.resnet import ResidualBlock, ResNetBackbone


def make_backbone(**options):
    options = {"in_planes": 20, "blocks": 1, "filters": 8} | options
    return ResNetBackbone(**options).eval()


def test_resnet_is_a_backbone_and_exposes_d():
    backbone = make_backbone(filters=8)
    assert isinstance(backbone, Backbone)
    assert backbone.d == 8


def test_defaults_are_6_blocks_of_64_filters():
    backbone = ResNetBackbone(in_planes=20)
    assert backbone.d == 64
    assert len(backbone.blocks) == 6


@pytest.mark.parametrize("batch", [1, 2, 7])
def test_output_is_one_vector_per_square(make_input, batch):
    tokens = make_backbone(filters=8)(make_input(batch))
    assert tokens.shape == (batch, 64, 8)


@pytest.mark.parametrize("blocks", [1, 3])
def test_blocks_option_sets_the_depth(blocks):
    assert len(make_backbone(blocks=blocks).blocks) == blocks


def test_grid_to_tokens_numbers_squares_like_python_chess():
    # grid[b, c, rank, file] holds chess.square(file, rank) + 100 * c.
    grid = torch.zeros(1, 3, 8, 8)
    for square in chess.SQUARES:
        for channel in range(3):
            grid[0, channel, chess.square_rank(square), chess.square_file(square)] = (
                square + 100 * channel
            )
    tokens = grid_to_tokens(grid)
    assert tokens.shape == (1, 64, 3)
    for square in chess.SQUARES:
        for channel in range(3):
            assert tokens[0, square, channel] == square + 100 * channel


@pytest.mark.parametrize("square", [chess.H1, chess.F1, chess.G1, chess.A8])
def test_token_i_describes_square_i_not_its_transpose(make_input, square):
    # With one block, a change in the input can only reach squares within 3 steps. The
    # transposed square (rank and file swapped) is farther than that from these corners
    # and edges, so a transposed output would leave the real square unchanged.
    backbone = make_backbone(blocks=1)
    x = make_input(1)
    changed = x.clone()
    changed[0, :, chess.square_rank(square), chess.square_file(square)] += 5.0
    with torch.no_grad():
        difference = (backbone(changed) - backbone(x))[0].abs().amax(dim=1)
    transposed = chess.square(chess.square_rank(square), chess.square_file(square))
    assert difference[square] > 1e-4
    assert difference[transposed] == 0
    # Squares beyond the receptive field stay untouched.
    for other in chess.SQUARES:
        distance = max(
            abs(chess.square_rank(other) - chess.square_rank(square)),
            abs(chess.square_file(other) - chess.square_file(square)),
        )
        if distance > 3:
            assert difference[other] == 0


def test_a_board_that_is_not_8x8_is_rejected():
    with pytest.raises(ValueError, match=r"Expected an 8x8 board, got \(4, 4\)"):
        make_backbone()(torch.zeros(1, 20, 4, 4))


@pytest.mark.parametrize("options", [{"blocks": 0}, {"filters": 0}, {"in_planes": 0}])
def test_invalid_sizes_are_rejected(options):
    name = next(iter(options))
    with pytest.raises(ValueError, match=f"^{name} must be at least 1, got 0$"):
        make_backbone(**options)


def test_residual_block_adds_its_input_to_the_branch(make_input):
    block = ResidualBlock(4).eval()
    x = torch.randn(2, 4, 8, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        branch = block.norm2(block.conv2(torch.relu(block.norm1(block.conv1(x)))))
        assert not torch.allclose(branch, torch.zeros_like(branch))
        torch.testing.assert_close(block(x), torch.relu(x + branch))


def test_no_convolution_has_a_bias_because_batch_norm_follows_each_one():
    backbone = make_backbone(blocks=2)
    convolutions = [m for m in backbone.modules() if isinstance(m, torch.nn.Conv2d)]
    assert len(convolutions) == 5
    assert all(conv.bias is None for conv in convolutions)


def test_the_stem_is_convolution_then_batch_norm_then_relu(make_input):
    backbone = make_backbone()
    kinds = [type(module) for module in backbone.stem]
    assert kinds == [torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU]


def test_the_board_size_in_the_error_comes_from_the_last_two_axes():
    with pytest.raises(ValueError, match=r"got \(4, 4\)"):
        make_backbone()(torch.zeros(20, 4, 4))
