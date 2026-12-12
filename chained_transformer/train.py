from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from chained_transformer.data import Pair, Sequence, Tokenizer, sequence
from chained_transformer.model import Route, Writer


def scores(
    model: Writer, seq: Sequence, route: Route, *, prose_only: bool
) -> tuple[Tensor, Tensor]:
    active = (
        seq.prose[:-1]
        if prose_only
        else [i >= seq.prompt_length - 1 for i in range(len(seq.ids) - 1)]
    )
    indices = torch.tensor([i for i, a in enumerate(active) if a], device=model.base.device)
    if not len(indices):
        raise ValueError("no training targets")
    logits = model(
        seq.ids[:-1], seq.prose[:-1], route, logits_to_keep=indices, use_cache=False
    ).logits[0]
    target = torch.tensor(seq.ids[1:], device=indices.device)[indices]
    logp = logits.float().log_softmax(-1)
    return logp.gather(1, target[:, None]).flatten(), logp


def preference(model: Writer, seq: Sequence, route: Route) -> Tensor:
    ref, _ = scores(model, seq, Route.BASE, prose_only=True)
    logp, _ = scores(model, seq, route, prose_only=True)
    return (logp - ref).sum()


@dataclass(frozen=True)
class Recipe:
    objective: Literal["sft", "dpo"] = "sft"
    beta: float = 0.1
    replay: float = 0.25
    kl: float = 0.1

    def loss(self, model: Writer, tokenizer: Tokenizer, row: Pair, route: Route) -> Tensor:
        if row.split != "train" or route not in {Route.WRITER, Route.ALWAYS}:
            raise ValueError("train only on training pairs with an active adapter")
        chosen = sequence(row, tokenizer, row.revision)
        original = sequence(row, tokenizer, row.original)
        if self.objective == "dpo" and row.revision != row.original:
            margin = preference(model, chosen, route) - preference(model, original, route)
            loss = -F.logsigmoid(self.beta * margin)
        else:
            loss = -scores(model, chosen, route, prose_only=True)[0].mean()
        if self.replay or self.kl:
            tokens, policy = scores(model, original, route, prose_only=False)
            loss = loss - self.replay * tokens.mean()
            if self.kl:
                _, ref = scores(model, original, Route.BASE, prose_only=False)
                loss = loss + self.kl * F.kl_div(
                    policy, ref, log_target=True, reduction="batchmean"
                )
        return loss
