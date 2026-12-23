"""Edge cases of the dataset modules: limits, error messages, empty inputs and devices."""

import json
import pickle

import numpy as np
import pytest
import torch
import zstandard
from dataset_helpers import Spec, game_text, random_specs, write_pgn_zst, write_specs

from chess_engine.data.build import build_dataset, parse_game
from chess_engine.data.dataset import EVAL_CP, EVAL_NONE, TestPartitionLockedError, open_dataset
from chess_engine.data.dataset_config import DatasetConfig
from chess_engine.data.lichess import PgnError
from chess_engine.data.loader import BatchLoader, expand_torch
from chess_engine.data.packing import pack_planes
from chess_engine.data.partitions import attach_counts, count_in_train, set_reference

SHORT = ["e4", "e5", "Nf3"]
ACCELERATOR = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
)
needs_accelerator = pytest.mark.skipif(ACCELERATOR is None, reason="needs cuda or mps")


def short_specs(count):
    return [Spec(f"short{i:03d}", SHORT, "1-0", [None] * 3) for i in range(count)]


def build(tmp_path, specs, name="ds", partition="train", **options):
    pgn = write_specs(tmp_path / f"{name}.pgn.zst", specs)
    return build_dataset(pgn, tmp_path / name, partition, **options)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    return build(tmp_path_factory.mktemp("edges"), random_specs(40, 3))


# --- build ------------------------------------------------------------------------------------


def test_a_level_evaluation_is_zero_and_so_is_a_missing_one(tmp_path):
    spec = Spec("evalzero", SHORT, "1-0", ["0.00", None, "0.10"])

    dataset = open_dataset(build(tmp_path, [spec]))

    assert list(dataset.columns["eval_kind"]) == [EVAL_NONE, EVAL_CP, EVAL_NONE]
    assert list(dataset.columns["eval_value"]) == [0, 0, 0]


def test_the_columns_of_a_built_dataset_are_what_their_names_say(tmp_path):
    spec = Spec("columns1", SHORT, "1-0", [None] * 3)

    dataset = open_dataset(build(tmp_path, [spec]))

    assert list(dataset.columns["white_to_move"]) == [True, False, True]
    assert dataset.manifest["columns"]["train_count"]["file"] == "train_count.npy"
    for name, column in dataset.manifest["columns"].items():
        assert column["shape"] == list(dataset.columns[name].shape), name


def test_a_text_without_a_game_is_an_error():
    with pytest.raises(PgnError, match="^a stored game could not be read$"):
        parse_game("")


def test_the_error_of_an_illegal_game_says_what_was_wrong():
    with pytest.raises(PgnError, match="abcd1234 has PGN errors: illegal san"):
        parse_game(game_text(["e4", "e4"], "abcd1234"))


def test_a_source_of_several_zstd_frames_is_read_to_the_end(tmp_path):
    compressor = zstandard.ZstdCompressor()
    pgn = tmp_path / "g.pgn.zst"
    pgn.write_bytes(
        b"".join(compressor.compress(spec.text.encode("utf-8")) for spec in short_specs(3))
    )

    path = build_dataset(pgn, tmp_path / "ds", "train")

    assert open_dataset(path).manifest["games"] == 3


def test_more_games_than_fit_in_one_task_are_all_built(tmp_path):
    specs = short_specs(70)

    dataset = open_dataset(build(tmp_path, specs))

    assert dataset.manifest["game_ids"] == [spec.game_id for spec in specs]


def test_a_game_without_a_lichess_id_is_an_error(tmp_path):
    text = game_text(SHORT, "abcd1234").replace("https://lichess.org/abcd1234", "?")
    pgn = write_pgn_zst(tmp_path / "g.pgn.zst", [text])

    with pytest.raises(ValueError, match="^a stored game has no Lichess id"):
        build_dataset(pgn, tmp_path / "ds", "train")


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [(4, [(6, 2), (9, 3)]), (6, [(6, 2), (9, 3)]), (7, [(9, 3), (9, 3)])],
)
def test_progress_is_reported_each_time_a_chunk_fills_up(tmp_path, chunk, expected):
    reports = []

    build(
        tmp_path,
        short_specs(3),
        chunk_positions=chunk,
        progress=lambda positions, games: reports.append((positions, games)),
    )

    assert reports == expected


def test_a_maximum_of_one_game_is_allowed(tmp_path):
    dataset = open_dataset(build(tmp_path, short_specs(3), max_games=1))

    assert dataset.manifest["games"] == 1


def test_the_parent_directories_of_the_output_are_created(tmp_path):
    pgn = write_specs(tmp_path / "g.pgn.zst", short_specs(1))

    path = build_dataset(pgn, tmp_path / "a" / "b" / "ds", "train")

    assert open_dataset(path).manifest["games"] == 1


def test_the_errors_of_a_build_say_what_is_wrong(tmp_path):
    pgn = write_specs(tmp_path / "g.pgn.zst", short_specs(1))
    empty = write_pgn_zst(tmp_path / "empty.pgn.zst", [])
    train = build_dataset(pgn, tmp_path / "train", "train")
    val = build_dataset(pgn, tmp_path / "val", "val")

    with pytest.raises(ValueError, match="^a train dataset counts its own positions"):
        build_dataset(pgn, tmp_path / "x", "train", reference=train)
    with pytest.raises(ValueError, match="is not a train dataset"):
        build_dataset(pgn, tmp_path / "x", "val", reference=val)
    with pytest.raises(FileExistsError, match="already exists"):
        build_dataset(pgn, train, "train")
    with pytest.raises(ValueError, match=r"empty\.pgn\.zst has no games"):
        build_dataset(empty, tmp_path / "x", "train")


# --- dataset and partitions -------------------------------------------------------------------


def test_a_pickled_dataset_reads_the_same_positions(small):
    dataset = open_dataset(small)
    len(dataset.columns["hash"])  # already mapped: the maps must not travel

    copy = pickle.loads(pickle.dumps(dataset))

    assert copy.path == dataset.path
    assert copy.manifest == dataset.manifest
    assert np.array_equal(copy.columns["hash"], dataset.columns["hash"])


def test_the_locked_test_partition_says_how_to_open_it(tmp_path):
    path = build(tmp_path, short_specs(1), partition="test")

    with pytest.raises(TestPartitionLockedError, match="pass allow_test=True to open it"):
        open_dataset(path)


def test_counts_against_an_empty_train_are_all_zero():
    counts = count_in_train(np.array([1, 2, 3], dtype=np.uint64), np.array([], dtype=np.uint64))

    assert counts.dtype == np.uint32
    assert list(counts) == [0, 0, 0]


def test_counts_against_a_train_with_one_distinct_position():
    train = np.array([5, 5], dtype=np.uint64)

    counts = count_in_train(np.array([1, 5, 9], dtype=np.uint64), train)

    assert counts.dtype == np.uint32
    assert list(counts) == [0, 2, 0]


def test_a_hash_above_every_train_hash_is_counted_as_new():
    train = np.array([1, 2, 2], dtype=np.uint64)

    assert list(count_in_train(np.array([9, 2], dtype=np.uint64), train)) == [0, 2]


def test_counts_without_a_reference_drop_the_previous_one(tmp_path):
    manifest = {"columns": {}, "reference": {"name": "old"}}

    attach_counts(tmp_path, manifest, np.array([1, 2], dtype=np.uint32), None)

    assert "reference" not in manifest
    assert manifest["columns"]["train_count"]["shape"] == [2]


def test_a_train_dataset_says_why_it_takes_no_reference(small):
    with pytest.raises(ValueError, match="^a train dataset counts its own positions"):
        set_reference(small, small)


def test_setting_a_reference_rewrites_the_manifest(tmp_path, small):
    val = build(tmp_path, short_specs(1), partition="val")

    set_reference(val, small)

    assert "reference" in json.loads((val / "manifest.json").read_text(encoding="utf-8"))


# --- configuration ----------------------------------------------------------------------------

GOOD = {"name": "x", "source": "y", "partition": "val"}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"wrong": 1}, r"^missing keys \[\], unknown keys \['wrong'\]"),
        ({"partition": "other"}, "^partition must be one of"),
        ({"name": ".."}, "^name must be a safe file name"),
        ({"source": "a/b"}, "^source must be a safe file name"),
        ({"reference": "."}, "^reference must be a safe file name"),
        ({"disjoint_from": "a"}, "^disjoint_from must be a list of names"),
        ({"disjoint_from": ["a b"]}, "^disjoint_from must be a safe file name"),
        ({"partition": "train", "reference": "r"}, "^a train dataset takes no reference train"),
        ({"workers": 0}, "^workers must be a positive integer"),
        ({"chunk_positions": 0}, "^chunk_positions must be a positive integer"),
        ({"every": 0}, "^every must be a positive integer"),
        ({"max_games": 0}, "^max_games must be a positive integer"),
    ],
)
def test_each_bad_config_value_is_named_in_the_error(changes, message):
    with pytest.raises(ValueError, match=message):
        DatasetConfig.from_mapping({**GOOD, **changes})


def test_a_one_letter_name_is_a_name():
    assert DatasetConfig.from_mapping({**GOOD, "name": "X"}).name == "X"


def test_a_config_file_is_read_as_utf_8(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("# Ámbito\nname: x\nsource: y\npartition: val\n", encoding="utf-8")

    assert DatasetConfig.from_yaml(path).name == "x"


def test_the_errors_of_a_config_file_name_the_file(tmp_path):
    not_mapping = tmp_path / "list.yaml"
    not_mapping.write_text("- a\n", encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nsource: y\npartition: other\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"list\.yaml must be a mapping"):
        DatasetConfig.from_yaml(not_mapping)
    with pytest.raises(ValueError, match=r"bad\.yaml: partition must be one of"):
        DatasetConfig.from_yaml(bad)


# --- packing ----------------------------------------------------------------------------------


def planes_with(index, value, square=None):
    planes = np.zeros((20, 8, 8), dtype=np.float32)
    if square is None:
        planes[index] = value
    else:
        planes[index][square] = value
    return planes


@pytest.mark.parametrize(
    ("planes", "message"),
    [
        (np.zeros((20, 8, 7), dtype=np.float32), r"^expected shape \(20, 8, 8\)"),
        (planes_with(0, 0.5), "^the piece, castling and en passant planes must be binary"),
        (planes_with(17, 0.5, (3, 3)), "^the halfmove plane is not constant"),
        (planes_with(17, 1.5), "^the halfmove plane 1.5 is not"),
        (planes_with(17, 0.015), "^the halfmove plane .* is not"),
        (planes_with(18, 1.0, (3, 3)), "^the repetition plane is not constant"),
        (planes_with(19, 1.0, (3, 3)), "^the repetition plane is not constant"),
        (planes_with(18, 0.5), "^invalid repetition planes"),
    ],
)
def test_planes_the_encoder_cannot_produce_are_rejected_with_the_reason(planes, message):
    with pytest.raises(ValueError, match=message):
        pack_planes(planes)


# --- loader -----------------------------------------------------------------------------------


def test_one_position_per_batch_and_per_game_are_allowed(small):
    dataset = open_dataset(small)

    batches = list(BatchLoader(dataset, batch_size=1, seed=0, max_per_game=1))

    assert [len(b["index"]) for b in batches] == [1, 1, 1]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"batch_size": 0}, "^batch_size must be positive"),
        ({"max_per_game": 0}, "^max_per_game must be positive"),
        ({"num_workers": -1}, "^num_workers cannot be negative"),
        ({"unpack_on": "gpu"}, "^unpack_on must be 'worker' or 'device'"),
    ],
)
def test_each_bad_loader_argument_is_named_in_the_error(small, options, message):
    with pytest.raises(ValueError, match=message):
        BatchLoader(open_dataset(small), **{"batch_size": 8, "seed": 0, **options})


def test_a_new_loader_starts_at_epoch_zero(small):
    dataset = open_dataset(small)
    loader = BatchLoader(dataset, batch_size=16, seed=3)
    fresh = [b["index"] for b in loader]

    loader.set_epoch(0)

    assert all(torch.equal(a, b["index"]) for a, b in zip(fresh, loader, strict=True))


@pytest.mark.parametrize("workers", [1, 2])
def test_workers_are_spawned_and_kept_between_epochs(small, workers):
    loader = BatchLoader(open_dataset(small), batch_size=16, seed=0, num_workers=workers)

    torch_loader = loader._torch_loader()  # building it starts no process

    assert torch_loader.num_workers == workers
    assert torch_loader.persistent_workers
    assert torch_loader.multiprocessing_context.get_start_method() == "spawn"
    assert not torch_loader.pin_memory


def test_by_default_batches_are_read_in_this_process(small):
    assert BatchLoader(open_dataset(small), batch_size=16, seed=0).num_workers == 0


@needs_accelerator
def test_a_compact_batch_is_unpacked_on_its_own_device(small):
    dataset = open_dataset(small)
    compact = {k: torch.from_numpy(v) for k, v in dataset.compact(np.arange(20)).items()}

    want = expand_torch(dict(compact))
    got = expand_torch({k: v.to(ACCELERATOR) for k, v in compact.items()})

    assert got.keys() == want.keys()
    for name in want:
        assert got[name].device.type == ACCELERATOR, name
        assert torch.equal(got[name].cpu(), want[name]), name


@needs_accelerator
@pytest.mark.parametrize("unpack_on", ["worker", "device"])
def test_batches_are_delivered_on_the_accelerator(small, unpack_on):
    loader = BatchLoader(
        open_dataset(small), batch_size=8, seed=0, device=ACCELERATOR, unpack_on=unpack_on
    )

    batch = next(iter(loader))

    assert {t.device.type for t in batch.values()} == {ACCELERATOR}
    assert loader._torch_loader().pin_memory == (ACCELERATOR == "cuda")
