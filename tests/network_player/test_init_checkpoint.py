"""scripts/init_checkpoint.py: random-weight checkpoints, to try everything before training."""

import importlib.util
from pathlib import Path

import pytest
import torch
import yaml
from chess_engine.players.network_player import load_network_player
from netsupport import TINY_CONFIG

from chess_engine.models import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "init_checkpoint_script", ROOT / "scripts" / "init_checkpoint.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model_yaml(tmp_path):
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(TINY_CONFIG), encoding="utf-8")
    return path


def test_writes_a_loadable_checkpoint(model_yaml, tmp_path):
    out = tmp_path / "out" / "tiny.pt"

    assert load_script().main([str(model_yaml), "--seed", "5", "--output", str(out)]) == 0

    checkpoint = load_checkpoint(out)
    assert checkpoint.model_config["backbone"]["filters"] == 8
    assert checkpoint.metadata["seed"] == 5
    assert checkpoint.metadata["init"] == "random"
    assert str(tmp_path) not in str(checkpoint.metadata)  # no local paths in the file


def test_same_seed_same_weights_and_other_seed_other_weights(model_yaml, tmp_path):
    script = load_script()
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        script.main(
            [str(model_yaml), "--seed", str(seed), "--output", str(tmp_path / f"{name}.pt")]
        )

    a, b, c = (load_checkpoint(tmp_path / f"{name}.pt").network.state_dict() for name in "abc")

    assert all(torch.equal(a[key], b[key]) for key in a)
    assert any(not torch.equal(a[key], c[key]) for key in a)


def test_the_checkpoint_plays(model_yaml, tmp_path):
    out = tmp_path / "tiny.pt"
    load_script().main([str(model_yaml), "--seed", "0", "--output", str(out)])

    player = load_network_player(out, device="cpu")

    import chess

    assert player.select_move(chess.Board()) in chess.Board().legal_moves


def test_does_not_overwrite_without_force(model_yaml, tmp_path):
    out = tmp_path / "tiny.pt"
    script = load_script()
    script.main([str(model_yaml), "--output", str(out)])
    before = out.read_bytes()

    with pytest.raises(SystemExit, match="already exists"):
        script.main([str(model_yaml), "--seed", "9", "--output", str(out)])

    assert out.read_bytes() == before
    assert script.main([str(model_yaml), "--seed", "9", "--output", str(out), "--force"]) == 0
    assert out.read_bytes() != before


def test_default_output_is_under_checkpoints(model_yaml):
    script = load_script()

    assert script.default_output(model_yaml, seed=3) == ROOT / "checkpoints" / "tiny_seed3.pt"


def test_bad_model_yaml_is_a_clear_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({**TINY_CONFIG, "backbone": "vit"}), encoding="utf-8")

    with pytest.raises(SystemExit, match="vit"):
        load_script().main([str(bad), "--output", str(tmp_path / "x.pt")])


def test_the_committed_model_config_builds():
    config = yaml.safe_load((ROOT / "configs" / "models" / "resnet6x64.yaml").read_text("utf-8"))

    assert config["backbone"]["filters"] == 64


def test_the_checkpoints_folder_is_ignored_by_git():
    assert "/checkpoints/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
