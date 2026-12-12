from __future__ import annotations

from enum import StrEnum
from typing import Any

import torch
from torch import Tensor, nn
from transformers import Qwen3ForCausalLM


class Route(StrEnum):
    BASE = "base"
    WRITER = "writer"
    ALWAYS = "always"


TARGETS = {
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "qo+mlp": ("gate_proj", "up_proj", "down_proj", "q_proj", "o_proj"),
    "all": ("gate_proj", "up_proj", "down_proj", "q_proj", "o_proj", "k_proj", "v_proj"),
}


class Adapter(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int):
        super().__init__()
        self.linear = linear
        self.down = nn.Linear(linear.in_features, rank, bias=False, device=linear.weight.device)
        self.up = nn.Linear(rank, linear.out_features, bias=False, device=linear.weight.device)
        nn.init.zeros_(self.up.weight)
        self.mask: Tensor | None = None
        self.calls = 0

    def forward(self, x: Tensor) -> Tensor:
        y = self.linear(x)
        if self.mask is None:
            return y
        self.calls += 1
        delta = self.up(self.down(x.float())).to(y.dtype)
        return torch.where(self.mask, y + delta, y)


class Writer(nn.Module):
    def __init__(self, base: Qwen3ForCausalLM, rank: int = 8, targets: str = "qo+mlp"):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base = base.requires_grad_(False)
        self.adapters: list[Adapter] = []
        for layer in base.model.layers:
            for name in TARGETS[targets]:
                parent = layer.mlp if name in TARGETS["mlp"] else layer.self_attn
                linear = getattr(parent, name)
                if not isinstance(linear, nn.Linear):
                    raise TypeError(f"expected a Qwen3 linear layer at {name}")
                adapter = Adapter(linear, rank)
                setattr(parent, name, adapter)
                self.adapters.append(adapter)
        self.positions = 0

    def weights(self) -> dict[str, nn.Parameter]:
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    def forward(self, ids: list[int], prose: list[bool], route: Route, **kwargs: Any) -> Any:
        if len(ids) != len(prose) or not ids:
            raise ValueError("supply one routing decision per input token")
        device = self.base.device
        active = {
            Route.BASE: [False] * len(ids),
            Route.ALWAYS: [True] * len(ids),
            Route.WRITER: prose,
        }[route]
        if any(active):
            mask = torch.tensor(active, device=device).view(1, -1, 1)
            for adapter in self.adapters:
                adapter.mask = mask
        try:
            result = self.base(input_ids=torch.tensor([ids], device=device), **kwargs)
            self.positions += sum(active)
            return result
        finally:
            for adapter in self.adapters:
                adapter.mask = None
