from __future__ import annotations

import random

import pytest

from chained_transformer.modes import (
    ASSISTANT,
    THINK_CLOSE,
    TURN_CLOSE,
    TURN_OPEN,
    ModeTracker,
    protected_blocks,
)

PREFIX = TURN_OPEN + "user\n</think>\n```\n" + TURN_CLOSE + "\n" + ASSISTANT + "<think>\n```draft\n"
ANSWER = PREFIX + THINK_CLOSE


@pytest.mark.parametrize("fence", ["```", "~~~~", "````"])
def test_next_token_boundaries(fence: str) -> None:
    tracker = ModeTracker()
    assert not any(tracker.feed(c) for c in PREFIX)
    assert tracker.feed(THINK_CLOSE)
    assert tracker.feed("inline ```x``` and </think>\n")
    assert tracker.feed("   " + fence + "python")
    assert not tracker.feed("\n")
    assert not tracker.feed("<tool_call>\n" + fence + "python\n")
    assert not tracker.feed(fence[:-1] + "\n")
    assert tracker.feed(fence + "  \n")
    assert not tracker.feed("<tool_call>")
    assert not tracker.feed("x\n```\n")
    assert tracker.feed("</tool_call>")
    assert not tracker.feed(TURN_CLOSE)
    assert not tracker.feed(PREFIX)
    assert tracker.feed(THINK_CLOSE)


def test_turn_resets_unclosed_block() -> None:
    tracker = ModeTracker()
    assert not tracker.feed(ANSWER + "\n```\nfoo" + TURN_CLOSE)
    assert not tracker.feed(PREFIX)
    assert tracker.feed(THINK_CLOSE)


@pytest.mark.parametrize("seed", range(8))
def test_chunk_independence(seed: int) -> None:
    text = ANSWER + "\n```py\nx=1\n```\nhi <tool_call>xyz</tool_call>ok" + TURN_CLOSE + ANSWER
    cuts = [0, *sorted(random.Random(seed).sample(range(1, len(text)), 35)), len(text)]
    tracker = ModeTracker()
    expected = [tracker.feed(c) for c in text]
    tracker = ModeTracker()
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        assert tracker.feed(text[start:end]) == expected[end - 1]


def test_exact_protected_text() -> None:
    blocks = ["```py\nprint(1)\n```", "<tool_call>1</tool_call>", "~~~\na\n~~~"]
    assert protected_blocks("\nProse\n".join(blocks)) == blocks
    for text in ["\n```py\nabc", "hello <tool_call>"]:
        with pytest.raises(ValueError, match="unclosed"):
            protected_blocks(text)
