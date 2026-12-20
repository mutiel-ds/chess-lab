import pytest
import torch
from torch import nn

from chess_engine.encoding.moves import POLICY_SIZE
from chess_engine.models.base import Backbone, NetworkOutput
from chess_engine.models.heads import FromToPolicyHead, WDLValueHead
from chess_engine.models.network import Network
from chess_engine.models.registry import build_network


@pytest.mark.parametrize("batch", [1, 2, 5])
def test_forward_returns_named_policy_and_value(tiny_network, make_input, batch):
    output = tiny_network(make_input(batch))
    assert isinstance(output, NetworkOutput)
    assert output._fields == ("policy", "value")
    assert output.policy.shape == (batch, POLICY_SIZE)
    assert output.value.shape == (batch, 3)


@pytest.mark.parametrize("policy_head", ["from_to", "linear_from_to"])
def test_every_parameter_receives_a_gradient(tiny_config, make_input, policy_head):
    tiny_config["policy_head"] = {"name": policy_head}
    network = build_network(tiny_config, seed=0).train()
    output = network(make_input(4))
    generator = torch.Generator().manual_seed(1)
    # Random weights per logit: a plain sum would cancel through the softmax-like symmetry.
    loss = (output.policy * torch.randn(output.policy.shape, generator=generator)).sum() + (
        output.value * torch.randn(output.value.shape, generator=generator)
    ).sum()
    loss.backward()
    for name, parameter in network.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum() > 0, name


def test_in_eval_mode_a_position_does_not_depend_on_the_rest_of_the_batch(tiny_network, make_input):
    tiny_network.eval()
    batch = make_input(5)
    with torch.no_grad():
        together = tiny_network(batch)
        for i in range(5):
            alone = tiny_network(batch[i : i + 1])
            torch.testing.assert_close(together.policy[i : i + 1], alone.policy, atol=1e-5, rtol=0)
            torch.testing.assert_close(together.value[i : i + 1], alone.value, atol=1e-5, rtol=0)


def test_the_same_seed_gives_the_same_weights(tiny_config):
    first = build_network(tiny_config, seed=3)
    second = build_network(tiny_config, seed=3)
    other = build_network(tiny_config, seed=4)
    for name, tensor in first.state_dict().items():
        assert torch.equal(tensor, second.state_dict()[name]), name
    assert any(
        not torch.equal(tensor, other.state_dict()[name])
        for name, tensor in first.state_dict().items()
    )


def test_building_with_a_seed_leaves_the_global_random_state_alone(tiny_config):
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    build_network(tiny_config, seed=9)
    assert torch.equal(torch.rand(3), expected)


class ConvBackbone(Backbone):
    """A different backbone: one 1x1 convolution. Anything honoring the contract plugs in."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = d
        self.conv = nn.Conv2d(20, d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(2).transpose(1, 2)


def test_any_backbone_honoring_the_contract_plugs_into_the_network(make_input):
    network = Network(ConvBackbone(6), FromToPolicyHead(6, dim=4), WDLValueHead(6))
    output = network(make_input(2))
    assert output.policy.shape == (2, POLICY_SIZE)
    assert output.value.shape == (2, 3)


def test_heads_must_match_the_backbone_d():
    with pytest.raises(ValueError, match="policy head.*d=5.*backbone.*d=6"):
        Network(ConvBackbone(6), FromToPolicyHead(5), WDLValueHead(6))
    with pytest.raises(ValueError, match="value head.*d=5.*backbone.*d=6"):
        Network(ConvBackbone(6), FromToPolicyHead(6), WDLValueHead(5))


def test_a_network_built_by_hand_has_no_config():
    assert Network(ConvBackbone(6), FromToPolicyHead(6), WDLValueHead(6)).config is None


def test_the_size_mismatch_message_names_the_head_and_both_sizes():
    with pytest.raises(
        ValueError, match="^The policy head expects d=5 but the backbone gives d=6$"
    ):
        Network(ConvBackbone(6), FromToPolicyHead(5), WDLValueHead(6))
    with pytest.raises(ValueError, match="^The value head expects d=5 but the backbone gives d=6$"):
        Network(ConvBackbone(6), FromToPolicyHead(6), WDLValueHead(5))
