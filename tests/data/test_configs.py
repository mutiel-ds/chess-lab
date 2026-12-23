"""The shipped configs fetch the months and sizes decided in docs/decisions/0011 and 0015 §4."""

from pathlib import Path

import pytest

from chess_engine.data.dataset_config import DatasetConfig
from chess_engine.data.filters import Filters
from chess_engine.data.lichess import FetchConfig

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "data"

EXPECTED = {
    "lichess_2026-09_train.yaml": ("lichess_2026-09_train", "2026-09", 100_000),
    # Pools: the val and test datasets take 1 game in every 8 of them (0015 §4).
    "lichess_2026-10_pool.yaml": ("lichess_2026-10_pool", "2026-10", 40_000),
    "lichess_2026-11_pool.yaml": ("lichess_2026-11_pool", "2026-11", 40_000),
}


def test_there_is_one_config_per_partition():
    assert sorted(p.name for p in CONFIGS.glob("*.yaml")) == sorted(EXPECTED)


@pytest.mark.parametrize(("file", "expected"), EXPECTED.items())
def test_each_config_points_at_its_month_with_its_quota(file, expected):
    name, month, quota = expected

    config = FetchConfig.from_yaml(CONFIGS / file)

    assert config.name == name
    assert config.quota == quota
    assert config.source == (
        f"https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
    )


@pytest.mark.parametrize("file", EXPECTED)
def test_all_partitions_use_the_same_filters(file):
    config = FetchConfig.from_yaml(CONFIGS / file)

    assert config.filters == Filters()


def test_every_dataset_is_built_from_games_that_a_config_fetches():
    quotas = {c.name: c.quota for c in map(FetchConfig.from_yaml, CONFIGS.glob("*.yaml"))}
    datasets = [DatasetConfig.from_yaml(p) for p in (CONFIGS / "datasets").glob("*.yaml")]

    assert {dataset.source for dataset in datasets} == set(quotas)
    for dataset in datasets:
        if dataset.max_games is not None:
            assert quotas[dataset.source] >= dataset.every * (dataset.max_games - 1) + 1
