from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from chained_transformer.modes import (
    ASSISTANT,
    THINK_CLOSE,
    TURN_CLOSE,
    TURN_OPEN,
    ModeTracker,
    protected_blocks,
)


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


def user_turn(prompt: str) -> str:
    return f"{TURN_OPEN}user\n{prompt}{TURN_CLOSE}\n{ASSISTANT}"


@dataclass(frozen=True)
class Pair:
    task: str
    audience: str
    split: str
    source: str
    prompt: str
    thinking: str
    original: str
    revision: str
    required: list[str]
    exact: str | None = None
    followup: str | None = None
    followup_exact: str | None = None

    def __post_init__(self) -> None:
        if self.audience not in {"newcomer", "expert"} or self.split not in {
            "train",
            "dev",
            "audit",
        }:
            raise ValueError("expected newcomer/expert and train/dev/audit")
        if self.exact is not None and self.revision.strip() != self.exact:
            raise ValueError("revision violates exact output constraint")
        if (self.followup is None) != (self.followup_exact is None):
            raise ValueError("supply a follow-up prompt and its expected answer together")
        for text in (
            self.task,
            self.source,
            self.prompt,
            self.thinking,
            self.original,
            self.revision,
            *(t for t in (self.followup, self.followup_exact) if t is not None),
        ):
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty field, including thinking, is invalid")
            if any(
                tag in text
                for tag in (TURN_OPEN, TURN_CLOSE, "<think>", THINK_CLOSE, "<|endoftext|>")
            ):
                raise ValueError("unexpected chat marker")
        if protected_blocks(self.original) != protected_blocks(self.revision):
            raise ValueError("code or tool block changed")
        if not isinstance(self.required, list) or not all(
            isinstance(s, str) and s.strip() and s in self.original and s in self.revision
            for s in self.required
        ):
            raise ValueError("missing required literal")

    @property
    def prefix(self) -> str:
        return user_turn(self.prompt)

    @property
    def handoff(self) -> str:
        return self.prefix + "<think>\n" + self.thinking + "\n" + THINK_CLOSE


def read_pairs(path: Path) -> list[Pair]:
    rows = []
    splits: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = Pair(**json.loads(line))
            if (row.task, row.audience) in seen:
                raise ValueError("duplicate task and audience")
            seen.add((row.task, row.audience))
            for key in ("task:" + row.task, "prompt:" + " ".join(row.prompt.casefold().split())):
                if splits.setdefault(key, row.split) != row.split:
                    raise ValueError("task or prompt crosses splits")
            rows.append(row)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty dataset")
    unpaired = [task for task, n in Counter(r.task for r in rows).items() if n != 2]
    if unpaired:
        raise ValueError(f"{path}: missing an audience for {unpaired[:5]}")
    return rows


@dataclass(frozen=True)
class Sequence:
    ids: list[int]
    prose: list[bool]
    prompt_length: int


def encode(tokenizer: Tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def sequence(row: Pair, tokenizer: Tokenizer, answer: str) -> Sequence:
    prefix = encode(tokenizer, row.handoff)
    ids = prefix + encode(tokenizer, "\n\n" + answer + TURN_CLOSE)
    tracker = ModeTracker()
    prose = [tracker.feed(tokenizer.decode([i])) for i in ids]
    if not prose[len(prefix) - 1] or any(prose[: len(prefix) - 1]) or tracker.assistant:
        raise ValueError("tokenizer did not preserve Qwen chat markers")
    return Sequence(ids, prose, len(encode(tokenizer, row.prefix)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate paired examples without loading a model")
    parser.add_argument("path", type=Path)
    options = parser.parse_args()
    pairs = read_pairs(options.path)
    print(
        f"{len(pairs) // 2} paired tasks, {len(pairs)} rows", dict(Counter(r.split for r in pairs))
    )
