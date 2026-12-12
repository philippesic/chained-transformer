from __future__ import annotations

from pathlib import Path

import pytest

from evals.ifeval import BENCHMARKS, IFBENCH, IFEVAL, clean_kwargs, registry, variants
from evals.types import Problem


def test_both_benchmarks_are_registered() -> None:
    from evals.run import BENCHMARKS as ALL

    assert ALL["ifeval"] is IFEVAL and ALL["ifbench"] is IFBENCH
    assert set(BENCHMARKS) == {"ifeval", "ifbench"}


def test_clean_kwargs_drops_unset_arguments() -> None:
    assert clean_kwargs({"N": None, "keyword": "cat"}) == {"keyword": "cat"}


def test_loose_variants_drop_first_and_last_lines_and_asterisks() -> None:
    out = variants("Sure!\n**body**\nBye")
    assert "**body**" in out and "body" in out and "Sure!\nbody\nBye" in out
    assert len(out) == 8


def problem(name: str, instruction: str, kwargs: dict[str, object]) -> Problem:
    return Problem(
        name,
        f"{name}/0",
        "Write about cats.",
        {"instruction_id_list": [instruction], "kwargs": [kwargs]},
    )


@pytest.mark.network
def test_ifbench_scores_answer_after_thinking_only() -> None:
    assert "keywords:existence" in registry("ifbench")
    p = problem("ifbench", "keywords:existence", {"keywords": ["cat"]})
    good = "<think>\nno feline words here\n</think>\n\nA cat sat."
    hidden = "<think>\na cat\n</think>\n\nA dog sat."
    unclosed = "<think>\nA cat sat."
    scores = IFBENCH.score([p, p, p], {}, Path("."), 1)
    assert [s.passed for s in scores] == [False, False, False]
    for text, expect in ((good, True), (hidden, False), (unclosed, False)):
        (score,) = IFBENCH.score([p], {p.task_id: text}, Path("."), 1)
        assert score.passed is expect


@pytest.mark.network
def test_ifeval_uses_the_pinned_google_verifier() -> None:
    p = problem("ifeval", "change_case:english_lowercase", {})
    (low,) = IFEVAL.score([p], {p.task_id: "<think>\n</think>\n\nall lower case."}, Path("."), 1)
    (up,) = IFEVAL.score([p], {p.task_id: "<think>\n</think>\n\nNot Lower."}, Path("."), 1)
    assert low.passed and not up.passed


def test_hidden_and_unfinished_text_cannot_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    class Contains:
        def __init__(self, name: str) -> None:
            self.name = name

        def build_description(self) -> None:
            pass

        def get_instruction_args(self) -> list[str]:
            return []

        def check_following(self, text: str) -> bool:
            return self.name in text

    monkeypatch.setattr("evals.ifeval.registry", lambda name: {"cat": Contains})
    p = problem("ifeval", "cat", {})
    for text, want in (
        ("<think>cat</think>dog", False),
        ("<think>cat", False),
        ("</think>cat", True),
    ):
        (score,) = IFEVAL.score([p], {p.task_id: text}, Path("."), 1)
        assert score.passed is want
