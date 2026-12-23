"""The ``time_forfeit`` column: games that ended on the clock are marked, not filtered."""

import json

import numpy as np
import pytest
import torch
from dataset_helpers import Spec, write_specs

from chess_engine.data.build import build_dataset
from chess_engine.data.dataset import open_dataset
from chess_engine.data.loader import BatchLoader

SANS = ["e4", "e5", "Nf3"]
SPECS = [
    Spec("normal01", SANS, "1-0", [None] * 3, "Normal"),
    Spec("clockwin", SANS[:2], "0-1", [None] * 2, "Time forfeit"),
    Spec("clockdrw", SANS, "1/2-1/2", [None] * 3, "Time forfeit"),
    Spec("abandon1", SANS[:2], "1-0", [None] * 2, "Abandoned"),
    Spec("noheader", SANS[:1], "1-0", [None], None),
]
EXPECTED = [False] * 3 + [True] * 2 + [True] * 3 + [False] * 2 + [False]


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    root = tmp_path_factory.mktemp("forfeit")
    return build_dataset(write_specs(root / "g.pgn.zst", SPECS), root / "ds", partition="train")


def test_every_position_of_a_game_lost_on_time_is_marked_draws_included(path):
    dataset = open_dataset(path)

    column = dataset.columns["time_forfeit"]

    assert column.dtype == np.bool_
    assert list(column) == EXPECTED
    assert len(dataset) == len(EXPECTED)  # nothing is filtered out
    assert dataset.manifest["columns"]["time_forfeit"]["shape"] == [len(EXPECTED)]


def test_the_manifest_counts_the_games_that_ended_on_the_clock(path):
    assert open_dataset(path).manifest["time_forfeit_games"] == 2


def test_the_mark_is_in_the_packed_and_the_unpacked_batch(path):
    dataset = open_dataset(path)
    rows = np.arange(len(dataset))

    for batch in (dataset.compact(rows), dataset.batch(rows)):
        assert batch["time_forfeit"].dtype == np.bool_
        assert list(batch["time_forfeit"]) == EXPECTED


@pytest.mark.parametrize("unpack_on", ["worker", "device"])
def test_the_loader_delivers_the_mark_however_it_unpacks(path, unpack_on):
    loader = BatchLoader(
        open_dataset(path), batch_size=64, seed=0, shuffle=False, unpack_on=unpack_on
    )

    (batch,) = list(loader)

    assert batch["time_forfeit"].dtype == torch.bool
    assert batch["time_forfeit"].tolist() == EXPECTED


def test_a_dataset_without_the_column_is_not_opened_as_complete(tmp_path):
    old = build_dataset(write_specs(tmp_path / "g.pgn.zst", SPECS), tmp_path / "ds", "train")
    manifest = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    manifest["format_version"] = 1
    del manifest["columns"]["time_forfeit"]
    (old / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="format_version"):
        open_dataset(old)
