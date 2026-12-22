"""The whole network: backbone plus policy and value heads."""

from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn

from chess_engine.models.base import Backbone, NetworkOutput, PolicyHead, ValueHead


class Network(nn.Module):
    """``[B, 20, 8, 8]`` -> ``NetworkOutput(policy [B, 4168], value [B, 3])``.

    Any pieces honoring the contracts of ``models/base.py`` can be combined. ``config`` is
    the resolved model config (set by ``build_network``); checkpoints need it to rebuild the
    network from the file alone.
    """

    def __init__(
        self,
        backbone: Backbone,
        policy_head: PolicyHead,
        value_head: ValueHead,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        for label, head in (("policy head", policy_head), ("value head", value_head)):
            if head.d != backbone.d:
                raise ValueError(
                    f"The {label} expects d={head.d} but the backbone gives d={backbone.d}"
                )
        self.backbone = backbone
        self.policy_head = policy_head
        self.value_head = value_head
        self.config = dict(config) if config is not None else None

    def forward(self, x: Tensor) -> NetworkOutput:
        tokens = self.backbone(x)
        return NetworkOutput(self.policy_head(tokens), self.value_head(tokens))
