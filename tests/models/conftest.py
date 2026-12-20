import copy

import pytest
import torch

from chess_engine.models.registry import build_network

# A tiny network: the tests run on the CPU and must be fast.
TINY_CONFIG = {
    "encoder": "planes20",
    "backbone": {"name": "resnet", "blocks": 1, "filters": 8},
    "policy_head": {"name": "from_to", "dim": 8},
    "value_head": {"name": "wdl", "token_dim": 2, "hidden": 8},
}


@pytest.fixture
def tiny_config():
    return copy.deepcopy(TINY_CONFIG)


@pytest.fixture
def tiny_network(tiny_config):
    return build_network(tiny_config, seed=0)


@pytest.fixture
def make_input():
    def make(batch, seed=0):
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(batch, 20, 8, 8, generator=generator)

    return make


@pytest.fixture(autouse=True)
def seed_torch():
    """Heads built without a seed must not depend on which tests ran before."""
    torch.manual_seed(0)
