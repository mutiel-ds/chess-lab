"""Choose where PyTorch runs (see docs/decisions/0010)."""

import torch

DEVICE_NAMES = ("auto", "cpu", "cuda", "mps")


def _is_available(name: str) -> bool:
    if name == "cuda":
        return torch.cuda.is_available()
    if name == "mps":
        return torch.backends.mps.is_available()
    return True


def resolve_device(name: str = "auto") -> torch.device:
    """Device for ``name``; ``"auto"`` prefers CUDA, then MPS, then the CPU.

    Raises:
        ValueError: ``name`` is not one of ``DEVICE_NAMES``.
        RuntimeError: that device is not available here. There is no silent fallback to
            the CPU: a long training run would look fine and be far slower.
    """
    if name not in DEVICE_NAMES:
        raise ValueError(f"Unknown device {name!r}; known: {', '.join(DEVICE_NAMES)}")
    if name == "auto":
        name = next(candidate for candidate in ("cuda", "mps", "cpu") if _is_available(candidate))
    if not _is_available(name):
        raise RuntimeError(
            f"Device {name!r} is not available (PyTorch {torch.__version__}); "
            "check the installed extra (docs/decisions/0010) or use 'auto'"
        )
    return torch.device(name)
