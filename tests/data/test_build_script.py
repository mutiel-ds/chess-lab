"""scripts/build_dataset.py and the dataset configs: games on disk -> datasets of positions."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from dataset_helpers import Spec, random_specs, write_specs

from chess_engine.data.dataset import open_dataset
from chess_engine.data.dataset_config import DatasetConfig

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "data" / "datasets"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "build_dataset_script", ROOT / "scripts" / "build_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("CHESS_LAB_DATA_DIR", raising=False)


def raw(tmp_path, name, specs):
    return write_specs(tmp_path / "data" / "raw" / f"{name}.pgn.zst", specs)


def config(tmp_path, name, source=None, **extra):
    path = tmp_path / f"{name}.yaml"
    body = {"name": name, "source": source or name, "partition": "train", **extra}
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def run(tmp_path, cfg, *args):
    return load_script().main([str(cfg), "--data-dir", str(tmp_path / "data"), *args])


def processed(tmp_path, name):
    return tmp_path / "data" / "processed" / name


@pytest.fixture
def raw_dir(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)


def test_it_builds_the_dataset_under_processed_and_reports_it(tmp_path, capsys, raw_dir):
    raw(tmp_path, "games", random_specs(10, 3))

    code = run(tmp_path, config(tmp_path, "mini_train", source="games"))

    assert code == 0
    dataset = open_dataset(processed(tmp_path, "mini_train"))
    assert dataset.manifest["games"] == 3
    assert dataset.manifest["source"]["file"] == "games.pgn.zst"
    output = capsys.readouterr().out
    assert f"{len(dataset):,} positions" in output
    assert "3 games" in output


def test_existing_results_are_kept_unless_forced(tmp_path, capsys, raw_dir):
    raw(tmp_path, "games", random_specs(20, 2))
    cfg = config(tmp_path, "mini_train", source="games")
    assert run(tmp_path, cfg) == 0
    before = (processed(tmp_path, "mini_train") / "manifest.json").read_bytes()
    raw(tmp_path, "games", random_specs(30, 4))

    assert run(tmp_path, cfg) == 0
    assert "already exist" in capsys.readouterr().out
    assert (processed(tmp_path, "mini_train") / "manifest.json").read_bytes() == before

    assert run(tmp_path, cfg, "--force") == 0
    assert open_dataset(processed(tmp_path, "mini_train")).manifest["games"] == 4


def test_val_is_built_against_the_train_it_names_and_checked_for_leaks(tmp_path, raw_dir):
    raw(tmp_path, "t", random_specs(40, 3))
    raw(tmp_path, "v", random_specs(50, 2))
    assert run(tmp_path, config(tmp_path, "mini_train", source="t")) == 0

    code = run(
        tmp_path,
        config(
            tmp_path, "mini_val", source="v", partition="val",
            reference="mini_train", disjoint_from=["mini_train"],
        ),
    )  # fmt: skip

    assert code == 0
    val = open_dataset(processed(tmp_path, "mini_val"))
    assert val.manifest["reference"]["name"] == "mini_train"
    assert val.has_reference_counts


def test_a_game_in_two_partitions_fails_and_removes_the_new_dataset(tmp_path, capsys, raw_dir):
    shared = Spec("sharedgm", ["e4", "e5"], "1-0", [None, None])
    raw(tmp_path, "t", [*random_specs(60, 2), shared])
    raw(tmp_path, "v", [shared, *random_specs(70, 2)])
    assert run(tmp_path, config(tmp_path, "mini_train", source="t")) == 0

    code = run(
        tmp_path,
        config(tmp_path, "mini_val", source="v", partition="val", disjoint_from=["mini_train"]),
    )

    assert code == 1
    assert "sharedgm" in capsys.readouterr().err
    assert not processed(tmp_path, "mini_val").exists()
    assert processed(tmp_path, "mini_train").exists()


def test_a_forced_rebuild_that_leaks_keeps_the_previous_dataset(tmp_path, capsys, raw_dir):
    shared = Spec("sharedgm", ["e4", "e5"], "1-0", [None, None])
    raw(tmp_path, "t", [*random_specs(60, 2), shared])
    raw(tmp_path, "v", random_specs(70, 2))
    assert run(tmp_path, config(tmp_path, "mini_train", source="t")) == 0
    cfg = config(tmp_path, "mini_val", source="v", partition="val", disjoint_from=["mini_train"])
    assert run(tmp_path, cfg) == 0
    output = processed(tmp_path, "mini_val")
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    raw(tmp_path, "v", [shared, *random_specs(80, 2)])

    assert run(tmp_path, cfg, "--force") == 1

    assert "sharedgm" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    assert sorted(p.name for p in output.parent.iterdir()) == ["mini_train", "mini_val"]


def test_a_missing_reference_or_source_is_an_error_that_says_what_to_do(tmp_path, capsys, raw_dir):
    raw(tmp_path, "v", random_specs(80, 2))

    code = run(
        tmp_path, config(tmp_path, "mini_val", source="v", partition="val", reference="nope")
    )
    assert code == 1
    assert "nope" in capsys.readouterr().err

    assert run(tmp_path, config(tmp_path, "mini_other", source="absent")) == 1
    assert "absent" in capsys.readouterr().err


def test_an_illegal_game_is_an_error_and_leaves_no_dataset(tmp_path, capsys, raw_dir):
    bad = Spec("badgame0", ["e4", "Ke3"], "1-0", [None, None])
    raw(tmp_path, "games", [*random_specs(90, 1), bad])

    assert run(tmp_path, config(tmp_path, "mini_train", source="games")) == 1

    assert "badgame0" in capsys.readouterr().err
    assert not processed(tmp_path, "mini_train").exists()
    assert not list((tmp_path / "data" / "processed").glob("*.part"))


def test_the_workers_option_does_not_change_the_result(tmp_path, raw_dir):
    raw(tmp_path, "games", random_specs(100, 5))
    assert run(tmp_path, config(tmp_path, "one", source="games")) == 0
    assert run(tmp_path, config(tmp_path, "two", source="games"), "--workers", "2") == 0

    one, two = processed(tmp_path, "one"), processed(tmp_path, "two")
    for file in sorted(p.name for p in one.iterdir() if p.suffix == ".npy"):
        assert (one / file).read_bytes() == (two / file).read_bytes(), file


def test_the_config_rejects_unknown_and_missing_keys_and_bad_values():
    good = {"name": "x", "source": "y", "partition": "train"}

    assert DatasetConfig.from_mapping(good).workers == 1
    default = DatasetConfig.from_mapping(good)
    assert (default.every, default.max_games) == (1, None)
    taking = DatasetConfig.from_mapping({**good, "every": 8, "max_games": 5000})
    assert (taking.every, taking.max_games) == (8, 5000)
    for bad in (
        {**good, "wrong": 1},
        {"name": "x", "source": "y"},
        {**good, "partition": "other"},
        {**good, "name": "../x"},
        {**good, "workers": 0},
        {**good, "every": 0},
        {**good, "max_games": 0},
        {**good, "every": "8"},
        {**good, "chunk_positions": 0},
        {**good, "reference": 3},
        {**good, "disjoint_from": "a"},
        {**good, "partition": "train", "reference": "other"},
    ):
        with pytest.raises(ValueError):
            DatasetConfig.from_mapping(bad)


def test_the_shipped_configs_follow_the_decided_partitions():
    configs = {p.stem: DatasetConfig.from_yaml(p) for p in sorted(CONFIGS.glob("*.yaml"))}

    assert set(configs) == {
        "lichess_2026-09_train",
        "lichess_2026-10_val",
        "lichess_2026-11_test",
    }
    train, val, test = configs.values()
    assert (train.partition, val.partition, test.partition) == ("train", "val", "test")
    assert train.source == train.name  # processed/<name> from raw/<source>.pgn.zst
    assert (val.source, test.source) == ("lichess_2026-10_pool", "lichess_2026-11_pool")
    # Decided "for now" (docs/decisions/0015 §4): 1 of every 8, at most 5,000.
    for cfg in (val, test):
        assert (cfg.every, cfg.max_games) == (8, 5000)
    assert (train.every, train.max_games) == (1, None)
    assert train.reference is None
    assert val.reference == test.reference == train.name
    assert set(val.disjoint_from) == {train.name}
    assert set(test.disjoint_from) == {train.name, val.name}
    assert json.dumps(sorted(c.workers for c in configs.values()))  # all valid


def test_the_script_takes_one_game_in_every_k(tmp_path, raw_dir):
    raw(tmp_path, "pool", random_specs(200, 9))

    code = run(tmp_path, config(tmp_path, "mini_val", source="pool", partition="val", every=4))

    assert code == 0
    manifest = open_dataset(processed(tmp_path, "mini_val")).manifest
    assert manifest["selection"] == {"every": 4, "max_games": None}
    assert manifest["games"] == 3
