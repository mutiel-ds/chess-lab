import os
import pathlib

import pytest
import torch

from chess_engine.device import resolve_device
from chess_engine.models.checkpoint import FORMAT_VERSION, load_checkpoint, save_checkpoint
from chess_engine.models.network import Network


def outputs(network, x):
    network.eval()
    with torch.no_grad():
        return network(x)


def test_save_then_load_gives_identical_outputs(tiny_network, make_input, tmp_path):
    path = tmp_path / "net.pt"
    save_checkpoint(path, tiny_network)
    loaded = load_checkpoint(path).network
    x = make_input(3)
    before, after = outputs(tiny_network, x), outputs(loaded, x)
    assert torch.equal(before.policy, after.policy)
    assert torch.equal(before.value, after.value)


def test_the_file_alone_rebuilds_the_network(tiny_network, tmp_path):
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    checkpoint = load_checkpoint(tmp_path / "net.pt")
    assert isinstance(checkpoint.network, Network)
    assert checkpoint.network.config == tiny_network.config
    assert checkpoint.model_config == tiny_network.config


def test_the_loaded_network_is_in_eval_mode_on_the_cpu(tiny_network, tmp_path):
    tiny_network.train()
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    loaded = load_checkpoint(tmp_path / "net.pt").network
    assert not loaded.training
    assert all(parameter.device.type == "cpu" for parameter in loaded.parameters())


def test_batch_norm_statistics_are_saved(tiny_network, make_input, tmp_path):
    tiny_network.train()
    tiny_network(make_input(8))  # moves the running statistics away from their defaults
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    loaded = load_checkpoint(tmp_path / "net.pt").network
    x = make_input(2, seed=5)
    assert torch.equal(outputs(tiny_network, x).policy, outputs(loaded, x).policy)


def test_metadata_and_training_state_come_back(tiny_network, tmp_path):
    optimizer = torch.optim.Adam(tiny_network.parameters())
    tiny_network(torch.zeros(1, 20, 8, 8)).policy.sum().backward()
    optimizer.step()
    state = {"optimizer": optimizer.state_dict(), "step": 7, "seeds": {"torch": 1234}}
    save_checkpoint(
        tmp_path / "net.pt",
        tiny_network,
        metadata={"note": "pilot", "run": 3},
        training_state=state,
    )
    checkpoint = load_checkpoint(tmp_path / "net.pt")
    assert checkpoint.metadata["note"] == "pilot"
    assert checkpoint.metadata["run"] == 3
    assert checkpoint.metadata["torch_version"] == torch.__version__
    assert checkpoint.training_state["step"] == 7
    assert checkpoint.training_state["seeds"] == {"torch": 1234}
    fresh = torch.optim.Adam(checkpoint.network.parameters())
    fresh.load_state_dict(checkpoint.training_state["optimizer"])  # does not raise


def test_without_training_state_it_is_none(tiny_network, tmp_path):
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    checkpoint = load_checkpoint(tmp_path / "net.pt")
    assert checkpoint.training_state is None
    assert checkpoint.metadata == {"torch_version": torch.__version__}


def test_the_file_carries_a_format_version(tiny_network, tmp_path):
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    raw = torch.load(tmp_path / "net.pt", weights_only=True)
    assert raw["format_version"] == FORMAT_VERSION == 1


def test_an_unknown_format_version_is_rejected_with_a_clear_error(tiny_network, tmp_path):
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    raw = torch.load(tmp_path / "net.pt", weights_only=True)
    raw["format_version"] = 99
    torch.save(raw, tmp_path / "future.pt")
    with pytest.raises(ValueError, match=r"format version 99; this code supports: 1$"):
        load_checkpoint(tmp_path / "future.pt")


@pytest.mark.parametrize("content", [[1, 2], {"format_version": 1}, {"state_dict": {}}])
def test_a_file_that_is_not_a_checkpoint_is_rejected(tmp_path, content):
    torch.save(content, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="not a chess_engine checkpoint"):
        load_checkpoint(tmp_path / "bad.pt")


def test_loading_refuses_arbitrary_pickled_objects(tiny_network, tmp_path):
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    raw = torch.load(tmp_path / "net.pt", weights_only=True)
    raw["metadata"]["object"] = pathlib.Path("somewhere")  # not allowed with weights_only
    torch.save(raw, tmp_path / "unsafe.pt")
    with pytest.raises(Exception, match="[Ww]eights"):
        load_checkpoint(tmp_path / "unsafe.pt")


def test_saving_creates_missing_folders_and_leaves_no_temporary_file(tiny_network, tmp_path):
    path = tmp_path / "runs" / "one" / "net.pt"
    save_checkpoint(path, tiny_network)
    assert [entry.name for entry in path.parent.iterdir()] == ["net.pt"]


def test_a_failed_save_keeps_the_previous_checkpoint(tiny_network, tmp_path, monkeypatch):
    path = tmp_path / "net.pt"
    save_checkpoint(path, tiny_network)
    before = path.read_bytes()

    def broken_save(obj, file, *args, **kwargs):
        file.write(b"half a checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, tiny_network)
    assert path.read_bytes() == before
    assert [entry.name for entry in tmp_path.iterdir()] == ["net.pt"]


def test_a_network_without_config_cannot_be_saved(tmp_path):
    from chess_engine.models.heads import FromToPolicyHead, WDLValueHead
    from chess_engine.models.resnet import ResNetBackbone

    network = Network(ResNetBackbone(20, blocks=1, filters=8), FromToPolicyHead(8), WDLValueHead(8))
    with pytest.raises(
        ValueError, match="^The network has no config to save; create it with build_network$"
    ):
        save_checkpoint(tmp_path / "net.pt", network)


@pytest.mark.skipif(resolve_device("auto").type == "cpu", reason="no accelerator here")
def test_a_checkpoint_saved_from_the_accelerator_loads_on_the_cpu(
    tiny_network, make_input, tmp_path
):
    device = resolve_device("auto")
    cpu_reference = outputs(tiny_network, make_input(2))
    save_checkpoint(tmp_path / "net.pt", tiny_network.to(device))
    raw = torch.load(tmp_path / "net.pt", weights_only=True)  # no map_location
    assert all(tensor.device.type == "cpu" for tensor in raw["state_dict"].values())
    loaded = load_checkpoint(tmp_path / "net.pt").network
    assert all(parameter.device.type == "cpu" for parameter in loaded.parameters())
    after = outputs(loaded, make_input(2))
    torch.testing.assert_close(after.policy, cpu_reference.policy, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(after.value, cpu_reference.value, atol=1e-3, rtol=1e-3)


def test_the_temporary_file_is_next_to_the_target_and_named_after_it(
    tiny_network, tmp_path, monkeypatch
):
    seen = []
    real_replace = os.replace

    def spy(source, destination):
        seen.append((pathlib.Path(source), pathlib.Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", spy)
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    [(source, destination)] = seen
    assert destination == tmp_path / "net.pt"
    assert source.parent == tmp_path
    assert source.name.startswith("net.pt")
    assert source.name.endswith(".tmp")


def test_loading_asks_torch_for_cpu_tensors_and_weights_only(tiny_network, tmp_path, monkeypatch):
    save_checkpoint(tmp_path / "net.pt", tiny_network)
    calls = []
    real_load = torch.load

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    load_checkpoint(tmp_path / "net.pt")
    assert calls == [{"map_location": "cpu", "weights_only": True}]
