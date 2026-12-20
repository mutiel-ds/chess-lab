import chess
import pytest
import torch

from chess_engine.encoding.moves import POLICY_SIZE, move_to_index
from chess_engine.models.base import PolicyHead, ValueHead
from chess_engine.models.heads import FromToPolicyHead, LinearFromToPolicyHead, WDLValueHead

D = 6
POLICY_HEADS = [FromToPolicyHead, LinearFromToPolicyHead]
UNDERPROMOTION_START = 64 * 64


def make_tokens(batch, seed=0, d=D):
    return torch.randn(batch, 64, d, generator=torch.Generator().manual_seed(seed))


def make_policy_head(cls, d=D):
    torch.manual_seed(0)
    return cls(d, dim=8).eval() if cls is FromToPolicyHead else cls(d).eval()


def changed_logits(head, token):
    """Boolean mask over the policy logits that change when one token changes."""
    tokens = make_tokens(1)
    other = tokens.clone()
    other[0, token] += 3.0
    with torch.no_grad():
        return ((head(other) - head(tokens))[0].abs() > 1e-6).tolist()


@pytest.mark.parametrize("cls", POLICY_HEADS)
@pytest.mark.parametrize("batch", [1, 3, 8])
def test_policy_logits_cover_every_move_index(cls, batch):
    head = make_policy_head(cls)
    assert isinstance(head, PolicyHead)
    logits = head(make_tokens(batch))
    assert logits.shape == (batch, POLICY_SIZE) == (batch, 4168)
    assert torch.isfinite(logits).all()  # the head masks nothing


@pytest.mark.parametrize("cls", POLICY_HEADS)
def test_each_origin_destination_index_comes_from_its_own_tokens(cls):
    head = make_policy_head(cls)
    for token in (0, 7, 8, 27, 56, 63):
        changed = changed_logits(head, token)
        from_this_origin = {token * 64 + to for to in range(64)}
        expected = set(from_this_origin)
        if cls is FromToPolicyHead:  # the destination projection also reads the token
            expected |= {origin * 64 + token for origin in range(64)}
        got = {index for index in range(64 * 64) if changed[index]}
        assert got == expected, token


def test_origin_and_destination_are_not_interchangeable():
    # Make logit[o, d] = from(x_o) . to(x_d) / sqrt(dim) visible: the one-hot token at the
    # origin hits the feature the destination projection moves its feature to.
    d = 4
    head = FromToPolicyHead(d, dim=d)
    with torch.no_grad():
        head.from_proj.weight.copy_(torch.eye(d))
        head.from_proj.bias.zero_()
        # Cyclic, not a swap: feature 1 -> 0, 0 -> 2, 2 -> 1. A swap would be symmetric.
        head.to_proj.weight.zero_()
        for source, target in ((1, 0), (0, 2), (2, 1), (3, 3)):
            head.to_proj.weight[target, source] = 1.0
        head.to_proj.bias.zero_()
    tokens = torch.zeros(1, 64, d)
    tokens[0, 10, 0] = 1.0  # origin candidate: feature 0
    tokens[0, 20, 1] = 1.0  # destination candidate: feature 1
    logits = head(tokens)[0].detach()
    assert logits[10 * 64 + 20] == pytest.approx(1 / d**0.5)
    assert logits[20 * 64 + 10] == pytest.approx(0.0)


@pytest.mark.parametrize("cls", POLICY_HEADS)
def test_underpromotions_read_only_the_7th_rank_token_of_their_column(cls):
    head = make_policy_head(cls)
    for token in range(64):
        changed = changed_logits(head, token)
        got = {index for index in range(64 * 64, POLICY_SIZE) if changed[index]}
        if 48 <= token < 56:
            column = token - 48
            assert got == set(range(4096 + column * 9, 4096 + column * 9 + 9)), token
        else:
            assert got == set(), token


def test_underpromotion_index_matches_the_move_encoding():
    # Real promotions, both colors: the logit of the move must read the 7th-rank token of
    # the origin column and its position within the 9 logits must follow dir * 3 + piece.
    board = chess.Board()
    head = FromToPolicyHead(D, dim=8).eval()
    for turn_fen in ("w", "b"):
        board.set_fen(f"1n2k3/P6P/8/8/8/8/p6p/1N2K3 {turn_fen} - - 0 1")
        underpromotions = [
            move for move in board.legal_moves if move.promotion not in (None, chess.QUEEN)
        ]
        assert underpromotions
        for move in underpromotions:
            index = move_to_index(move, board.turn)
            assert index >= UNDERPROMOTION_START
            column = chess.square_file(move.from_square)
            tokens = make_tokens(1)
            for token in range(64):
                other = tokens.clone()
                other[0, token] += 3.0
                with torch.no_grad():
                    moved = abs(head(other)[0, index] - head(tokens)[0, index]) > 1e-6
                assert bool(moved) == (token == 48 + column), (move, token)


def test_underpromotion_layout_inside_a_column():
    head = FromToPolicyHead(D, dim=8)
    with torch.no_grad():
        head.promotion_proj.weight.zero_()
        head.promotion_proj.bias.copy_(torch.arange(9, dtype=torch.float32))
        head.promotion_proj.weight[:, 0] = torch.arange(1, 10, dtype=torch.float32)
    tokens = torch.zeros(1, 64, D)
    tokens[0, 48 + 5, 0] = 2.0  # column 5 (file f)
    logits = head(tokens)[0].detach()
    for unit in range(9):
        assert logits[4096 + 5 * 9 + unit] == pytest.approx(unit + 2.0 * (unit + 1))
        assert logits[4096 + 4 * 9 + unit] == pytest.approx(unit)  # nothing from column 4


@pytest.mark.parametrize("batch", [1, 4])
def test_value_logits_have_three_classes(batch):
    head = WDLValueHead(D, token_dim=2, hidden=8).eval()
    assert isinstance(head, ValueHead)
    logits = head(make_tokens(batch))
    assert logits.shape == (batch, 3)
    # Logits, not probabilities: no softmax is applied, so rows do not sum to 1.
    assert not torch.allclose(logits.sum(dim=1), torch.ones(batch))


def test_value_head_reads_every_square_and_knows_which_is_which():
    head = WDLValueHead(D, token_dim=4, hidden=16).eval()
    tokens = make_tokens(1)
    base = head(tokens)
    for token in range(64):
        # A ReLU can hide a push in one direction, so try both.
        responses = []
        for push in (3.0, -3.0):
            other = tokens.clone()
            other[0, token] += push
            responses.append(not torch.allclose(head(other), base))
        assert any(responses), token
    swapped = tokens[:, torch.tensor([1, 0, *range(2, 64)])]
    assert not torch.allclose(head(swapped), base)


@pytest.mark.parametrize(
    ("cls", "options"),
    [
        (FromToPolicyHead, {"dim": 0}),
        (WDLValueHead, {"token_dim": 0}),
        (WDLValueHead, {"hidden": 0}),
    ],
)
def test_invalid_head_sizes_are_rejected(cls, options):
    name = next(iter(options))
    with pytest.raises(ValueError, match=f"^{name} must be at least 1, got 0$"):
        cls(D, **options)


@pytest.mark.parametrize(
    ("cls", "options"),
    [
        (FromToPolicyHead, {"dim": 1}),
        (WDLValueHead, {"token_dim": 1}),
        (WDLValueHead, {"hidden": 1}),
    ],
)
def test_the_smallest_valid_head_sizes_are_accepted(cls, options):
    assert cls(D, **options).d == D


@pytest.mark.parametrize("cls", [FromToPolicyHead, LinearFromToPolicyHead, WDLValueHead])
def test_heads_expose_the_d_they_expect(cls):
    assert cls(D).d == D


def test_head_defaults_are_64_for_the_dot_product_and_8_by_128_for_the_value_head():
    assert FromToPolicyHead(D).dim == 64
    value_head = WDLValueHead(D)
    assert value_head.reduce.out_features == 8
    assert value_head.mix.out_features == 128
