import pytest
import torch

from chess_engine.device import resolve_device


@pytest.fixture
def available(monkeypatch):
    """Pretend that only the given accelerators exist on this machine."""

    def set_available(*names):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: "cuda" in names)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: "mps" in names)

    return set_available


@pytest.mark.parametrize(
    ("accelerators", "expected"),
    [(("cuda", "mps"), "cuda"), (("cuda",), "cuda"), (("mps",), "mps"), ((), "cpu")],
)
def test_auto_picks_the_best_available_device(available, accelerators, expected):
    available(*accelerators)
    assert resolve_device("auto") == torch.device(expected)


def test_auto_is_the_default(available):
    available("mps")
    assert resolve_device() == torch.device("mps")


def test_cpu_can_be_forced_when_there_is_an_accelerator(available):
    available("cuda", "mps")
    assert resolve_device("cpu") == torch.device("cpu")


@pytest.mark.parametrize("name", ["cuda", "mps"])
def test_an_available_accelerator_can_be_requested(available, name):
    available(name)
    assert resolve_device(name) == torch.device(name)


@pytest.mark.parametrize(("name", "other"), [("cuda", "mps"), ("mps", "cuda")])
def test_a_missing_accelerator_is_an_error_and_not_a_silent_fallback(available, name, other):
    available(other)
    with pytest.raises(RuntimeError, match=f"'{name}' is not available") as error:
        resolve_device(name)
    assert str(error.value).endswith(
        "; check the installed extra (docs/decisions/0010) or use 'auto'"
    )


@pytest.mark.parametrize("name", ["gpu", "", "CUDA"])
def test_an_unknown_name_is_an_error_that_lists_the_valid_ones(name):
    with pytest.raises(ValueError, match=f"'{name}'; known: auto, cpu, cuda, mps$"):
        resolve_device(name)
