"""Batches for training: shapes, exactness, shuffling, resuming, per-game cap, workers."""

import numpy as np
import pytest
import torch
from dataset_helpers import Spec, random_specs, write_specs

from chess_engine.data.build import build_dataset
from chess_engine.data.dataset import open_dataset
from chess_engine.data.loader import BatchLoader
from chess_engine.encoding.moves import POLICY_SIZE


@pytest.fixture(scope="module")
def datasets(tmp_path_factory, train_specs):
    root = tmp_path_factory.mktemp("loader")
    train = build_dataset(write_specs(root / "t.pgn.zst", train_specs), root / "t", "train")
    val = build_dataset(
        write_specs(root / "v.pgn.zst", random_specs(5000, 4)), root / "v", "val", reference=train
    )
    plain = build_dataset(write_specs(root / "p.pgn.zst", random_specs(5100, 3)), root / "p", "val")
    return open_dataset(train), open_dataset(val), open_dataset(plain)


def epoch_batches(loader, epoch=0, start_batch=0):
    loader.set_epoch(epoch, start_batch=start_batch)
    return list(loader)


def indices_of(batches):
    return np.concatenate([b["index"].numpy() for b in batches])


def test_a_batch_has_named_tensors_with_the_documented_shapes_and_dtypes(datasets):
    train, _, _ = datasets
    loader = BatchLoader(train, batch_size=32, seed=0)

    batch = next(iter(loader))

    assert batch["planes"].shape == (32, 20, 8, 8)
    assert batch["planes"].dtype == torch.float32
    assert batch["legal_mask"].shape == (32, POLICY_SIZE)
    assert batch["legal_mask"].dtype == torch.bool
    expected = {
        "index": torch.int64,
        "move_index": torch.int64,
        "eval_kind": torch.uint8,
        "eval_value": torch.int32,
        "result": torch.int8,
        "white_to_move": torch.bool,
        "train_count": torch.int64,
        "time_forfeit": torch.bool,
    }
    for name, dtype in expected.items():
        assert batch[name].shape == (32,), name
        assert batch[name].dtype == dtype, name
    assert set(batch) == {"planes", "legal_mask", *expected}  # a train set has no novel mark


def test_the_novel_mark_and_train_counts_appear_only_when_there_is_a_reference(datasets):
    _, val, plain = datasets

    with_reference = next(iter(BatchLoader(val, batch_size=16, seed=0)))
    without = next(iter(BatchLoader(plain, batch_size=16, seed=0)))

    assert with_reference["novel"].dtype == torch.bool
    assert with_reference["train_count"].shape == (16,)
    assert "novel" not in without
    assert "train_count" not in without


def test_the_batches_hold_exactly_the_stored_positions(datasets):
    train, _, _ = datasets
    batches = epoch_batches(BatchLoader(train, batch_size=50, seed=3))

    for batch in batches:
        direct = train.batch(batch["index"].numpy())
        for name, array in direct.items():
            assert batch[name].numpy().tobytes() == array.tobytes(), name


def test_an_epoch_visits_every_position_once_and_the_last_batch_is_shorter(datasets):
    train, _, _ = datasets
    loader = BatchLoader(train, batch_size=100, seed=0)

    batches = epoch_batches(loader)

    assert len(loader) == len(batches) == -(-len(train) // 100)
    assert sorted(indices_of(batches)) == list(range(len(train)))
    assert [len(b["index"]) for b in batches[:-1]] == [100] * (len(batches) - 1)
    assert len(batches[-1]["index"]) == len(train) - 100 * (len(batches) - 1)


def test_drop_last_removes_the_incomplete_batch(datasets):
    train, _, _ = datasets
    loader = BatchLoader(train, batch_size=100, seed=0, drop_last=True)

    batches = epoch_batches(loader)

    assert len(batches) == len(loader) == len(train) // 100
    assert all(len(b["index"]) == 100 for b in batches)


def test_without_shuffling_the_order_is_the_stored_order(datasets):
    train, _, _ = datasets

    batches = epoch_batches(BatchLoader(train, batch_size=64, seed=0, shuffle=False))

    assert list(indices_of(batches)) == list(range(len(train)))


def test_the_shuffle_is_reproducible_and_differs_by_epoch_and_by_seed(datasets):
    train, _, _ = datasets

    first = indices_of(epoch_batches(BatchLoader(train, batch_size=64, seed=7), epoch=0))
    again = indices_of(epoch_batches(BatchLoader(train, batch_size=64, seed=7), epoch=0))
    next_epoch = indices_of(epoch_batches(BatchLoader(train, batch_size=64, seed=7), epoch=1))
    other_seed = indices_of(epoch_batches(BatchLoader(train, batch_size=64, seed=8), epoch=0))

    assert np.array_equal(first, again)
    assert not np.array_equal(first, next_epoch)
    assert not np.array_equal(first, other_seed)
    assert not np.array_equal(first, np.arange(len(train)))
    assert sorted(next_epoch) == list(range(len(train)))


def test_the_same_loader_repeats_an_epoch_and_changes_with_set_epoch(datasets):
    train, _, _ = datasets
    loader = BatchLoader(train, batch_size=64, seed=1)

    a = indices_of(epoch_batches(loader, epoch=2))
    b = indices_of(epoch_batches(loader, epoch=2))
    c = indices_of(epoch_batches(loader, epoch=3))

    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_resuming_in_the_middle_of_an_epoch_gives_the_rest_of_the_same_epoch(datasets):
    train, _, _ = datasets
    loader = BatchLoader(train, batch_size=64, seed=5)
    full = epoch_batches(loader, epoch=1)

    rest = epoch_batches(loader, epoch=1, start_batch=3)

    assert len(rest) == len(full) - 3 == len(loader)
    for got, want in zip(rest, full[3:], strict=True):
        assert torch.equal(got["index"], want["index"])
        assert torch.equal(got["planes"], want["planes"])


def test_resuming_past_the_end_of_the_epoch_is_an_error(datasets):
    train, _, _ = datasets
    loader = BatchLoader(train, batch_size=64, seed=5)

    with pytest.raises(ValueError, match="start_batch"):
        loader.set_epoch(0, start_batch=len(loader) + 1)
    with pytest.raises(ValueError, match="start_batch"):
        loader.set_epoch(0, start_batch=-1)
    loader.set_epoch(0, start_batch=len(loader))  # the end itself is an empty epoch
    assert list(loader) == []


def test_max_per_game_caps_every_game_and_keeps_the_short_ones_whole(datasets):
    train, _, _ = datasets
    games = train.columns["game"]
    sizes = np.bincount(games)
    loader = BatchLoader(train, batch_size=32, seed=0, max_per_game=5)

    taken = indices_of(epoch_batches(loader))

    per_game = np.bincount(games[taken], minlength=len(sizes))
    assert list(per_game) == [min(5, size) for size in sizes]
    assert len(taken) == len(set(taken)) == sum(min(5, size) for size in sizes)
    assert len(loader) == -(-len(taken) // 32)


def test_the_per_game_selection_is_reproducible_and_depends_on_the_seed(datasets):
    train, _, _ = datasets

    def taken(seed, epoch=0, **options):
        loader = BatchLoader(train, batch_size=32, seed=seed, max_per_game=5, **options)
        return sorted(indices_of(epoch_batches(loader, epoch=epoch)))

    assert taken(1) == taken(1)
    assert taken(1) != taken(2)
    assert taken(1, epoch=0) == taken(1, epoch=1)  # fixed subset by default
    assert taken(1, epoch=0, resample_each_epoch=True) != taken(
        1, epoch=1, resample_each_epoch=True
    )


def test_two_workers_with_spawn_give_the_same_batches_as_none(datasets):
    train, _, _ = datasets
    plain = epoch_batches(BatchLoader(train, batch_size=50, seed=9, max_per_game=20), epoch=1)

    loader = BatchLoader(train, batch_size=50, seed=9, max_per_game=20, num_workers=2)
    workers = epoch_batches(loader, epoch=1)

    assert loader.start_method == "spawn"
    assert len(workers) == len(plain)
    for got, want in zip(workers, plain, strict=True):
        assert got.keys() == want.keys()
        for name in want:
            assert torch.equal(got[name], want[name]), name


def test_unpacking_on_the_device_gives_the_same_tensors(datasets):
    _, val, _ = datasets
    on_worker = epoch_batches(BatchLoader(val, batch_size=40, seed=2))

    on_device = epoch_batches(
        BatchLoader(val, batch_size=40, seed=2, device="cpu", unpack_on="device")
    )

    assert len(on_device) == len(on_worker)
    for got, want in zip(on_device, on_worker, strict=True):
        assert got.keys() == want.keys()
        for name in want:
            assert got[name].dtype == want[name].dtype, name
            assert torch.equal(got[name], want[name]), name


def test_batches_are_placed_on_the_requested_device(datasets):
    train, _, _ = datasets

    batch = next(iter(BatchLoader(train, batch_size=8, seed=0, device="cpu")))

    assert all(t.device.type == "cpu" for t in batch.values())


def test_bad_arguments_are_rejected(datasets):
    train, _, _ = datasets
    for options in (
        {"batch_size": 0},
        {"batch_size": 8, "max_per_game": 0},
        {"batch_size": 8, "num_workers": -1},
        {"batch_size": 8, "unpack_on": "gpu"},
    ):
        with pytest.raises(ValueError):
            BatchLoader(train, seed=0, **options)


def test_a_single_position_dataset_still_makes_a_batch(tmp_path):
    spec = Spec("onemove0", ["e4"], "1-0", [None])
    path = build_dataset(write_specs(tmp_path / "g.pgn.zst", [spec]), tmp_path / "d", "train")

    (batch,) = epoch_batches(BatchLoader(open_dataset(path), batch_size=16, seed=0))

    assert batch["planes"].shape == (1, 20, 8, 8)


def test_consecutive_epochs_with_workers_match_the_single_process_loader(datasets):
    train, _, _ = datasets
    plain = BatchLoader(train, batch_size=64, seed=4)
    workers = BatchLoader(train, batch_size=64, seed=4, num_workers=2)

    for epoch in (0, 1, 2):
        want = epoch_batches(plain, epoch=epoch)
        got = epoch_batches(workers, epoch=epoch, start_batch=epoch)
        assert len(got) == len(want) - epoch
        for a, b in zip(got, want[epoch:], strict=True):
            assert torch.equal(a["index"], b["index"])
            assert torch.equal(a["planes"], b["planes"])
