from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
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


@dataclass
class Routing:
    mask: Tensor | None = None
    calls: int = 0

    @contextmanager
    def use(self, mask: Tensor | None) -> Iterator[None]:
        previous, self.mask = self.mask, mask
        try:
            yield
        finally:
            self.mask = previous

    def contexts(self) -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
        return nullcontext(), self.use(self.mask)


class Adapter(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, routing: Routing):
        super().__init__()
        self.linear = linear
        self.down = nn.Linear(linear.in_features, rank, bias=False, device=linear.weight.device)
        self.up = nn.Linear(rank, linear.out_features, bias=False, device=linear.weight.device)
        nn.init.zeros_(self.up.weight)
        self.routing = routing
        self.calls = 0

    def forward(self, x: Tensor) -> Tensor:
        y = self.linear(x)
        if self.routing.mask is None:
            return y
        self.calls += 1
        self.routing.calls += 1
        delta = self.up(self.down(x.float())).to(y.dtype)
        return torch.where(self.routing.mask, y + delta, y)


class Writer(nn.Module):
    def __init__(self, base: Qwen3ForCausalLM, rank: int = 8, targets: str = "qo+mlp"):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base = base.requires_grad_(False)
        self.routing = Routing()
        self.adapters: list[Adapter] = []
        for layer in base.model.layers:
            for name in TARGETS[targets]:
                parent = layer.mlp if name in TARGETS["mlp"] else layer.self_attn
                linear = getattr(parent, name)
                if not isinstance(linear, nn.Linear):
                    raise TypeError(f"expected a Qwen3 linear layer at {name}")
                adapter = Adapter(linear, rank, self.routing)
                setattr(parent, name, adapter)
                self.adapters.append(adapter)
        self.positions = 0

    def weights(self) -> dict[str, nn.Parameter]:
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    def checkpoint_layers(self) -> None:
        self.base.activation_checkpointing_enable(
            activation_checkpointing_kwargs={
                "use_reentrant": False,
                "context_fn": self.routing.contexts,
            }
        )

    def forward(self, ids: list[int], prose: list[bool], route: Route, **kwargs: Any) -> Any:
        return self.batch([ids], [prose], route, **kwargs)

    def batch(
        self,
        ids: list[list[int]],
        prose: list[list[bool]],
        route: Route,
        *,
        hidden: bool = False,
        **kwargs: Any,
    ) -> Any:
        if (
            not ids
            or not ids[0]
            or any(
                len(row) != len(ids[0]) or len(row) != len(flags)
                for row, flags in zip(ids, prose, strict=True)
            )
        ):
            raise ValueError("supply one routing decision per input token in a rectangular batch")
        device = self.base.device
        count = (
            sum(map(sum, prose))
            if route == Route.WRITER
            else (len(ids) * len(ids[0]) if route == Route.ALWAYS else 0)
        )
        mask = None
        if count:
            mask = (
                torch.tensor(prose, device=device, dtype=torch.bool).unsqueeze(-1)
                if route == Route.WRITER
                else torch.ones((), device=device, dtype=torch.bool)
            )
        calls = self.routing.calls
        with self.routing.use(mask):
            fn = self.base.model if hidden else self.base
            result = fn(input_ids=torch.tensor(ids, device=device), **kwargs)
        expected = len(self.adapters) if count else 0
        if self.routing.calls - calls != expected:
            raise RuntimeError(f"adapter calls disagree with {route} routing")
        self.positions += count
        return result
