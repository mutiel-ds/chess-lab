"""The shipped configs describe the three months and sizes decided in docs/decisions/0011."""

from pathlib import Path

import pytest

from chess_engine.data.filters import Filters
from chess_engine.data.lichess import FetchConfig

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "data"

EXPECTED = {
    "lichess_2026-09_train.yaml": ("lichess_2026-09_train", "2026-09", 100_000),
    "lichess_2026-10_val.yaml": ("lichess_2026-10_val", "2026-10", 5_000),
    "lichess_2026-11_test.yaml": ("lichess_2026-11_test", "2026-11", 5_000),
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
