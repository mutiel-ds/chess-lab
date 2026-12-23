"""Splits: no game in two partitions, the novel view, repetitions in train, protected test."""

import json
from collections import Counter

import numpy as np
import pytest
from dataset_helpers import Spec, random_specs, replay, write_specs

from chess_engine.data.build import build_dataset
from chess_engine.data.dataset import TestPartitionLockedError, open_dataset
from chess_engine.data.identity import position_hash
from chess_engine.data.partitions import SplitOverlapError, check_disjoint, set_reference


def build(tmp_path, name, partition, specs, **options):
    pgn = write_specs(tmp_path / f"{name}.pgn.zst", specs)
    return build_dataset(pgn, tmp_path / name, partition, **options)


def hashes(specs):
    return [position_hash(board) for spec in specs for board, _ in replay(spec.sans)]


TRAIN = [
    Spec("trainaaa", ["e4", "e5", "d4", "exd4"], "1-0", [None] * 4),
    Spec("trainbbb", ["d4", "d5", "c4", "e6"], "0-1", [None] * 4),
]
# Positions 3 and 4 of this game are the color-swapped mirrors of train positions: after
# 1.e3 e5 2.e4 d5 (White to move) is the mirror of train's 1.e4 e5 2.d4 (Black to move), and
# 1.e3 e5 2.e4 (Black to move) the mirror of train's 1.e4 e5 (White to move). They are the
# same position for the network, so they are not novel; positions 1 and 2 are new.
VAL = [Spec("valaaaaa", ["e3", "e5", "e4", "d5", "Nf3"], "1/2-1/2", [None] * 5)]


def test_disjoint_partitions_pass(tmp_path):
    train = build(tmp_path, "train", "train", random_specs(1000, 3))
    val = build(tmp_path, "val", "val", random_specs(2000, 2))

    check_disjoint([train, val])


def test_a_game_in_two_partitions_fails_and_names_the_game_and_the_datasets(tmp_path):
    shared = Spec("sharedgm", ["e4", "e5"], "1-0", [None, None])
    train = build(tmp_path, "train", "train", [*random_specs(1100, 2), shared])
    val = build(tmp_path, "val", "val", [shared, *random_specs(1200, 2)])

    with pytest.raises(SplitOverlapError, match="sharedgm") as error:
        check_disjoint([train, val])

    assert "train" in str(error.value)
    assert "val" in str(error.value)


def test_the_check_covers_three_partitions(tmp_path):
    shared = Spec("sharedgm", ["e4", "e5"], "1-0", [None, None])
    train = build(tmp_path, "train", "train", random_specs(1300, 2))
    val = build(tmp_path, "val", "val", random_specs(1400, 2))
    test = build(tmp_path, "test", "test", [shared, *random_specs(1500, 1)])
    other = build(tmp_path, "other", "val", [shared])

    check_disjoint([train, val, test])
    with pytest.raises(SplitOverlapError, match="sharedgm"):
        check_disjoint([train, val, test, other])


def test_checking_does_not_need_the_test_flag(tmp_path):
    train = build(tmp_path, "train", "train", random_specs(1600, 2))
    test = build(tmp_path, "test", "test", random_specs(1700, 2))

    check_disjoint([train, test])  # only the manifests are read


def test_train_counts_how_many_times_each_position_appears_in_train(tmp_path):
    train = build(tmp_path, "train", "train", TRAIN)

    counts = Counter(hashes(TRAIN))
    assert list(open_dataset(train).columns["train_count"]) == [counts[h] for h in hashes(TRAIN)]


def test_val_positions_are_novel_when_their_identity_is_not_in_the_reference_train(tmp_path):
    train = build(tmp_path, "train", "train", TRAIN)
    val = build(tmp_path, "val", "val", VAL, reference=train)

    dataset = open_dataset(val)
    batch = dataset.batch(np.arange(len(dataset)))
    train_counts = Counter(hashes(TRAIN))
    expected = [train_counts[h] for h in hashes(VAL)]
    assert list(batch["train_count"]) == expected
    assert list(batch["novel"]) == [count == 0 for count in expected]
    assert expected[0] == 2  # the start position, once per train game
    assert expected[3] == expected[4] == 1  # mirrors of train positions: the same identity
    assert batch["novel"].tolist() == [False, True, True, False, False]


def test_the_manifest_records_which_train_was_the_reference(tmp_path):
    train = build(tmp_path, "train", "train", TRAIN)
    val = build(tmp_path, "val", "val", VAL, reference=train)

    manifest = json.loads((val / "manifest.json").read_text(encoding="utf-8"))
    train_manifest = json.loads((train / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["reference"] == {
        "name": "train",
        "source_sha256": train_manifest["source"]["sha256"],
        "positions": train_manifest["positions"],
    }


def test_a_dataset_without_reference_has_no_novel_view(tmp_path):
    val = build(tmp_path, "val", "val", VAL)

    dataset = open_dataset(val)
    batch = dataset.batch(np.arange(len(dataset)))
    assert "novel" not in batch
    assert "train_count" not in batch
    assert "reference" not in dataset.manifest


def test_the_reference_can_be_changed_afterwards(tmp_path):
    train_a = build(tmp_path, "train_a", "train", TRAIN)
    train_b = build(tmp_path, "train_b", "train", random_specs(1800, 3))
    val = build(tmp_path, "val", "val", VAL, reference=train_a)
    before = open_dataset(val).batch(np.arange(5))["train_count"].tolist()

    set_reference(val, train_b)

    dataset = open_dataset(val)
    assert dataset.manifest["reference"]["name"] == "train_b"
    after = dataset.batch(np.arange(5))["train_count"].tolist()
    assert after != before
    train_b_counts = Counter(hashes(random_specs(1800, 3)))
    assert after == [train_b_counts[h] for h in hashes(VAL)]
    assert sorted(p.name for p in val.iterdir() if p.name.endswith(".part")) == []


def test_only_a_train_dataset_can_be_a_reference(tmp_path):
    val = build(tmp_path, "val", "val", VAL)
    other = build(tmp_path, "other", "val", random_specs(1900, 1))

    with pytest.raises(ValueError, match="train"):
        set_reference(val, other)


def test_a_train_dataset_cannot_get_another_reference(tmp_path):
    a = build(tmp_path, "a", "train", TRAIN)
    b = build(tmp_path, "b", "train", random_specs(2100, 2))

    with pytest.raises(ValueError, match="train"):
        set_reference(a, b)


def test_test_is_locked_without_the_explicit_option(tmp_path):
    train = build(tmp_path, "train", "train", TRAIN)
    test = build(tmp_path, "test", "test", VAL, reference=train)  # building it is not opening it

    with pytest.raises(TestPartitionLockedError, match="allow_test"):
        open_dataset(test)
    assert len(open_dataset(test, allow_test=True)) == 5
    assert open_dataset(test, allow_test=True).partition == "test"


def test_train_and_val_open_without_the_option(tmp_path):
    train = build(tmp_path, "train", "train", TRAIN)
    val = build(tmp_path, "val", "val", VAL)

    assert open_dataset(train).partition == "train"
    assert open_dataset(val).partition == "val"


def test_a_directory_without_manifest_is_not_a_dataset(tmp_path, train_dir):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "planes.npy").write_bytes((train_dir / "planes.npy").read_bytes())

    with pytest.raises(FileNotFoundError, match="manifest"):
        open_dataset(broken)


def test_an_unknown_format_version_is_rejected(tmp_path):
    train = build(tmp_path, "train", "train", TRAIN)
    manifest = json.loads((train / "manifest.json").read_text(encoding="utf-8"))
    manifest["format_version"] = 99
    (train / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="format_version"):
        open_dataset(train)
