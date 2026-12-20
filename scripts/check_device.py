"""Check that PyTorch computes correctly on this machine's accelerator.

    uv run python scripts/check_device.py [--device auto|cpu|cuda|mps]

Runs the same training step of a small convolutional network on the CPU and on the device,
and exits with status 1 if the loss or any updated weight differs beyond a small tolerance.
"""

import argparse
import copy
import sys

import torch
from torch import nn

from chess_engine.device import DEVICE_NAMES, resolve_device

TOLERANCE = 1e-4


def training_step(model: nn.Module, inputs: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Take one SGD step on ``device``; return the loss and new weights as one CPU vector."""
    model = copy.deepcopy(model).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = model(inputs.to(device)).square().mean()
    loss.backward()
    optimizer.step()
    values = [loss.detach(), *(parameter.detach() for parameter in model.parameters())]
    return torch.cat([value.flatten().cpu() for value in values])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=DEVICE_NAMES, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"PyTorch {torch.__version__}, device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}, CUDA {torch.version.cuda}")

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(20, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1),
    )
    inputs = torch.randn(256, 20, 8, 8)
    reference = training_step(model, inputs, torch.device("cpu"))
    difference = (training_step(model, inputs, device) - reference).abs().max().item()
    # "not <=" so that NaN counts as a failure.
    if not difference <= TOLERANCE:
        print(f"FAILED: results differ from the CPU by up to {difference:.2e}")
        return 1
    print(f"OK: one training step matches the CPU (largest difference {difference:.2e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
