from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor
from transformers import DynamicCache

from chained_transformer.data import Tokenizer, encode
from chained_transformer.model import Route, Writer
from chained_transformer.modes import TURN_CLOSE, TURN_OPEN, ModeTracker


@dataclass
class Session:
    model: Writer
    tokenizer: Tokenizer
    route: Route
    tracker: ModeTracker = field(default_factory=ModeTracker)
    cache: DynamicCache = field(default_factory=DynamicCache)
    processed: int = 0
    active: int = 0
    stop: str = "limit"

    @torch.no_grad()
    def advance(self, ids: list[int]) -> Tensor:
        prose = [self.tracker.feed(self.tokenizer.decode([i])) for i in ids]
        before = self.model.positions
        result = self.model(
            ids, prose, self.route, cache=self.cache, use_cache=True, logits_to_keep=1
        )
        self.active += self.model.positions - before
        self.processed += len(ids)
        if result.cache is not self.cache or self.cache.get_seq_length() != self.processed:
            raise RuntimeError("expected a single growing Qwen cache")
        return result.logits[0, -1]

    def complete(self, prefix: str, limit: int) -> tuple[str, bool]:
        if limit < 1:
            raise ValueError("token limit must be positive")
        logits = self.advance(encode(self.tokenizer, prefix))
        self.stop = "limit"
        generated: list[int] = []
        for _ in range(limit):
            token = int(logits.argmax())
            logits = self.advance([token])
            generated.append(token)
            if not self.tracker.assistant:
                text = self.tokenizer.decode(generated)
                self.stop = "turn_end" if text.endswith(TURN_CLOSE) else "unexpected_turn"
                return text.removesuffix(TURN_CLOSE), self.stop == "turn_end"
            if self.tokenizer.decode([token]) == "<|endoftext|>":
                self.stop = "end_of_text"
                break
        return self.tokenizer.decode(generated), False


@dataclass
class Completion:
    response: str = ""
    stop: str = "limit"
    processed: int = 0
    active: int = 0
    calls: int = 0
    thinking: int = 0


@torch.no_grad()
def complete_batch(
    model: Writer, tokenizer: Tokenizer, route: Route, prefixes: list[str], limit: int
) -> list[Completion]:
    if limit < 1 or not prefixes:
        raise ValueError("a positive limit and at least one prompt are required")
    device = model.base.device
    cache = DynamicCache()
    trackers = [ModeTracker() for _ in prefixes]
    outputs = [Completion() for _ in prefixes]
    generated: list[list[int]] = [[] for _ in prefixes]
    inputs = [encode(tokenizer, p) for p in prefixes]
    width = max(map(len, inputs))
    offsets = torch.tensor([width - len(p) for p in inputs], device=device)[:, None]
    positions = torch.arange(width + limit, device=device)[None, :] - offsets
    attention = positions.ge(0).long()
    positions.clamp_min_(0)
    start = 0
    for step in range(limit):
        tokens = []
        masks = []
        enabled = []
        for ids, tracker, out in zip(inputs, trackers, outputs, strict=True):
            pad = (width if step == 0 else 1) - len(ids)
            flags = [tracker.feed(tokenizer.decode([t])) for t in ids]
            count = {Route.BASE: 0, Route.ALWAYS: len(ids), Route.WRITER: sum(flags)}[route]
            out.processed += len(ids)
            out.active += count
            enabled.append(bool(count))
            tokens.append([0] * pad + ids)
            masks.append([False] * pad + flags)
        end = width + step
        before = model.routing.calls
        result = model.batch(
            tokens,
            masks,
            route,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
            position_ids=positions[:, start:end],
            attention_mask=attention[:, :end],
        )
        if result.cache is not cache or cache.get_seq_length() != end:
            raise RuntimeError("batched cache lost its prefix")
        calls = model.routing.calls - before
        inputs = []
        for i, token in enumerate(result.logits[:, -1].argmax(-1).tolist()):
            out = outputs[i]
            if out.stop != "limit":
                inputs.append([])
                continue
            if enabled[i]:
                out.calls += calls
            generated[i].append(token)
            if not trackers[i].thinking_done:
                out.thinking += 1
            piece = tokenizer.decode([token])
            if piece == "<|endoftext|>":
                out.stop = "end_of_text"
            elif (trackers[i].recent + piece).endswith(TURN_CLOSE):
                out.stop = "turn_end"
            elif (trackers[i].recent + piece).endswith(TURN_OPEN):
                out.stop = "unexpected_turn"
            inputs.append([token] if out.stop == "limit" else [])
        if not any(inputs):
            break
        start = end
    for out, ids in zip(outputs, generated, strict=True):
        out.response = tokenizer.decode(ids).removesuffix(TURN_CLOSE)
    return outputs
