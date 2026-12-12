from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor
from transformers import DynamicCache

from chained_transformer.data import Tokenizer, encode
from chained_transformer.model import Route, Writer
from chained_transformer.modes import TURN_CLOSE, ModeTracker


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
