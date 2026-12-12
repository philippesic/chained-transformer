from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from chained_transformer.data import Pair, Sequence, Tokenizer, sequence
from chained_transformer.model import Route, Writer


def scores(
    model: Writer,
    seq: Sequence,
    route: Route,
    *,
    prose_only: bool,
    reference: bool = False,
    chunk: int = 128,
) -> tuple[Tensor, Tensor]:
    active = (
        seq.prose[:-1]
        if prose_only
        else [i >= seq.prompt_length - 1 for i in range(len(seq.ids) - 1)]
    )
    positions = [i for i, a in enumerate(active) if a]
    if not positions:
        raise ValueError("no training targets")
    indices = torch.tensor(positions, device=model.base.device)
    targets = torch.tensor(seq.ids[1:], device=indices.device)[indices]

    def states(mode: Route) -> Tensor:
        out = model(seq.ids[:-1], seq.prose[:-1], mode, hidden=True, use_cache=False)
        return out.last_hidden_state[0, indices]

    with torch.no_grad():
        ref = states(Route.BASE) if reference else None
    policy = states(route)

    def project(h: Tensor, y: Tensor, base: Tensor | None) -> tuple[Tensor, Tensor]:
        logp = model.base.lm_head(h).float().log_softmax(-1)
        token = logp.gather(1, y[:, None]).flatten()
        if base is None:
            return token, torch.zeros_like(token)
        with torch.no_grad():
            prior = model.base.lm_head(base).float().log_softmax(-1)
        return token, F.kl_div(logp, prior, log_target=True, reduction="none").sum(-1)

    parts = []
    for start in range(0, len(positions), chunk):
        block = slice(start, start + chunk)
        args = (policy[block], targets[block], ref[block] if ref is not None else None)
        parts.append(
            checkpoint(project, *args, use_reentrant=False)
            if policy.requires_grad
            else project(*args)
        )
    tokens, kl = zip(*parts, strict=True)
    return torch.cat(tokens), torch.cat(kl)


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
        tokens, kl = scores(model, chosen, route, prose_only=False, reference=bool(self.kl))
        flags = chosen.prose[chosen.prompt_length - 1 : -1]
        prose = torch.tensor(flags, device=tokens.device)
        first = flags.index(True)
        if self.objective == "dpo" and row.original != row.revision:
            original = sequence(row, tokenizer, row.original)
            with torch.no_grad():
                ref_good = scores(model, chosen, Route.BASE, prose_only=True)[0]
                ref_bad = scores(model, original, Route.BASE, prose_only=True)[0]
            rejected = scores(model, original, route, prose_only=True)[0]
            margin = (tokens[prose] - ref_good).sum() - (rejected - ref_bad).sum()
            loss = -F.logsigmoid(self.beta * margin)
        else:
            loss = -tokens[prose].mean()
        penalty = self.kl * kl - self.replay * tokens
        if first and route == Route.ALWAYS:
            loss = loss + penalty[:first].mean()
        technical = ~prose[first:]
        if False in flags[first:]:
            loss = loss + penalty[first:][technical].mean()
        return loss


def fit(
    model: Writer,
    tok: Tokenizer,
    recipe: Recipe,
    route: Route,
    train: list[Pair],
    dev: list[Pair],
    epochs: int,
    lr: float,
    accumulate: int,
    seed: int,
) -> list[dict[str, float]]:
    optimizer = torch.optim.AdamW(model.weights().values(), lr=lr)
    rng = random.Random(seed)
    history = []
    if not model.base.is_activation_checkpointing:
        model.checkpoint_layers()
    for epoch in range(epochs):
        model.train()
        order = rng.sample(train, len(train))
        total = 0.0
        for start in range(0, len(order), accumulate):
            batch = order[start : start + accumulate]
            optimizer.zero_grad(set_to_none=True)
            for row in batch:
                loss = recipe.loss(model, tok, row, route)
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite loss on {row.task}")
                (loss / len(batch)).backward()
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.weights().values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            nll = [
                -float(
                    scores(model, sequence(r, tok, r.revision), route, prose_only=True)[0].mean()
                )
                for r in dev
            ]
        history.append(
            dict(epoch=epoch + 1, train_loss=total / len(train), dev_prose_nll=sum(nll) / len(dev))
        )
    return history
