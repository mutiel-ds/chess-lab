"""Fixtures of the network player tests."""

import copy

import pytest
from netsupport import TINY_CONFIG, ForcedNetwork

from chess_engine.models import build_network, save_checkpoint


@pytest.fixture
def forced():
    return ForcedNetwork()


@pytest.fixture
def tiny_config():
    return copy.deepcopy(TINY_CONFIG)


@pytest.fixture
def tiny_network(tiny_config):
    return build_network(tiny_config, seed=0)


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("checkpoints") / "tiny.pt"
    save_checkpoint(path, build_network(copy.deepcopy(TINY_CONFIG), seed=3))
    return path
