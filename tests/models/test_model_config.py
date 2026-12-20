from pathlib import Path

import pytest
import yaml

from chess_engine.models.registry import (
    BACKBONES,
    ENCODERS,
    POLICY_HEADS,
    VALUE_HEADS,
    build_network,
    load_model_config,
)

DEFAULT_CONFIG = Path(__file__).parents[2] / "configs" / "models" / "resnet6x64.yaml"


def test_the_default_config_builds_the_6_block_64_filter_resnet():
    network = build_network(load_model_config(DEFAULT_CONFIG), seed=0)
    assert network.backbone.d == 64
    assert len(network.backbone.blocks) == 6
    assert network.config["backbone"] == {"name": "resnet", "blocks": 6, "filters": 64}


def test_the_default_config_has_the_keys_of_the_spec_example():
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert set(config) == {"encoder", "backbone", "policy_head", "value_head"}


def test_a_bare_name_is_enough_and_defaults_are_recorded_in_the_config():
    network = build_network(
        {
            "encoder": "planes20",
            "backbone": "resnet",
            "policy_head": "from_to",
            "value_head": "wdl",
        },
        seed=0,
    )
    assert network.config["backbone"] == {"name": "resnet", "blocks": 6, "filters": 64}
    assert network.config["policy_head"] == {"name": "from_to", "dim": 64}
    assert network.config["value_head"] == {"name": "wdl", "token_dim": 8, "hidden": 128}


def test_rebuilding_from_the_recorded_config_gives_the_same_architecture(tiny_network):
    again = build_network(tiny_network.config, seed=1)
    assert again.config == tiny_network.config
    shapes = {name: tensor.shape for name, tensor in tiny_network.state_dict().items()}
    assert shapes == {name: tensor.shape for name, tensor in again.state_dict().items()}


def test_the_registries_list_what_the_spec_names():
    assert "resnet" in BACKBONES
    assert {"from_to", "linear_from_to"} <= set(POLICY_HEADS)
    assert "wdl" in VALUE_HEADS
    assert "planes20" in ENCODERS


@pytest.mark.parametrize(
    ("key", "kind", "known"),
    [
        ("backbone", "backbone", "resnet"),
        ("policy_head", "policy_head", "from_to, linear_from_to"),
        ("value_head", "value_head", "wdl"),
        ("encoder", "encoder", "planes20"),
    ],
)
def test_an_unknown_name_lists_the_valid_ones(tiny_config, key, kind, known):
    tiny_config[key] = "nope"
    with pytest.raises(ValueError) as error:
        build_network(tiny_config)
    assert f"Unknown {kind} 'nope'; known: {known}" in str(error.value)


@pytest.mark.parametrize(
    ("key", "known"),
    [("backbone", "blocks, filters"), ("policy_head", "dim"), ("value_head", "hidden, token_dim")],
)
def test_an_unknown_option_lists_the_valid_ones(tiny_config, key, known):
    tiny_config[key] = {**tiny_config[key], "bogus": 1}
    with pytest.raises(ValueError) as error:
        build_network(tiny_config)
    message = str(error.value)
    assert "'bogus'" in message
    assert f"valid options: {known}" in message


def test_an_option_the_head_does_not_take_is_rejected(tiny_config):
    tiny_config["policy_head"] = {"name": "linear_from_to", "dim": 8}
    with pytest.raises(ValueError, match="valid options: none"):
        build_network(tiny_config)


def test_an_entry_without_a_name_is_rejected(tiny_config):
    tiny_config["backbone"] = {"blocks": 2}
    with pytest.raises(ValueError, match="needs a 'name'"):
        build_network(tiny_config)


def test_an_entry_that_is_not_a_name_or_a_mapping_is_rejected(tiny_config):
    tiny_config["backbone"] = 6
    with pytest.raises(ValueError, match="backbone"):
        build_network(tiny_config)


def test_an_unknown_top_level_key_lists_the_valid_ones(tiny_config):
    tiny_config["search"] = {"name": "mcts"}
    expected = (
        "Unknown model config key 'search'; known: backbone, encoder, policy_head, value_head"
    )
    with pytest.raises(ValueError, match=expected):
        build_network(tiny_config)


def test_a_missing_key_is_reported(tiny_config):
    del tiny_config["value_head"]
    with pytest.raises(ValueError, match="Missing model config key 'value_head'"):
        build_network(tiny_config)


def test_invalid_option_values_are_reported_with_their_component(tiny_config):
    tiny_config["backbone"]["blocks"] = 0
    with pytest.raises(ValueError, match="blocks"):
        build_network(tiny_config)


def test_the_config_passed_in_is_not_modified(tiny_config):
    before = {key: value for key, value in tiny_config.items()}
    build_network(tiny_config)
    assert tiny_config == before


def test_load_model_config_reads_yaml(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("backbone: {name: resnet, blocks: 2}\n", encoding="utf-8")
    assert load_model_config(path) == {"backbone": {"name": "resnet", "blocks": 2}}


def test_load_model_config_rejects_a_file_that_is_not_a_mapping(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_model_config(path)


def test_the_unknown_encoder_message_lists_the_valid_ones(tiny_config):
    tiny_config["encoder"] = "nope"
    with pytest.raises(ValueError, match="^Unknown encoder 'nope'; known: planes20$"):
        build_network(tiny_config)


def test_a_nameless_entry_lists_the_valid_names(tiny_config):
    tiny_config["policy_head"] = {"dim": 4}
    with pytest.raises(ValueError, match="needs a 'name'; known: from_to, linear_from_to"):
        build_network(tiny_config)


def test_a_required_option_that_is_missing_is_reported(tiny_config, monkeypatch):
    monkeypatch.setitem(BACKBONES, "needy", lambda in_planes, depth: None)
    tiny_config["backbone"] = "needy"
    with pytest.raises(ValueError, match="^backbone 'needy' needs the option 'depth'$"):
        build_network(tiny_config)


def test_a_yaml_that_is_not_a_mapping_says_what_it_is(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="got list"):
        load_model_config(path)


def test_model_yaml_is_read_as_utf8_whatever_the_system_encoding(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_bytes("note: señal\n".encode())
    assert load_model_config(path) == {"note": "señal"}
