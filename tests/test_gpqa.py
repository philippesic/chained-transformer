from __future__ import annotations

from collections import Counter
from pathlib import Path

from evals import gpqa
from evals.run import BENCHMARKS


def _row(i: int) -> dict[str, str]:
    return {
        "Record ID": f"rec{i}",
        "Question": f"Which is right {i}?",
        "Correct Answer": "right",
        "Incorrect Answer 1": "w1",
        "Incorrect Answer 2": "w2",
        "Incorrect Answer 3": "w3",
        "High-level domain": "Physics",
    }


def test_registered() -> None:
    assert BENCHMARKS["gpqa_diamond"] is gpqa.BENCHMARK


def test_options_are_fixed_and_the_gold_letter_is_balanced() -> None:
    rows = [_row(i) for i in range(198)]
    problems = gpqa.balanced(rows)
    assert problems == gpqa.balanced(rows)
    for p in problems:
        assert f"{p.meta['answer']}) right" in p.prompt
    counts = Counter(p.meta["answer"] for p in problems)
    assert sorted(counts.values()) == [49, 49, 50, 50]


def test_extract_takes_the_last_answer_line_then_a_boxed_letter() -> None:
    assert gpqa.extract("Answer: B\n\nAnswer: C") == "C"
    assert gpqa.extract("**Answer: (d)**") == "D"
    assert gpqa.extract("The answer is $\\boxed{A}$") == "A"
    assert gpqa.extract("I think B is plausible.") is None


def test_score_needs_closed_thinking_and_the_gold_letter() -> None:
    p = gpqa.problem_of(_row(1), 2)
    gold = p.meta["answer"]
    wrong = "ABCD"[("ABCD".index(gold) + 1) % 4]
    cases = {
        f"<think>\nok\n</think>\n\nAnswer: {gold}": True,
        f"<think>\nok\n</think>\n\nAnswer: {wrong}": False,
        f"<think>\nAnswer: {gold}": False,
        "": False,
    }
    for text, expected in cases.items():
        (score,) = gpqa.BENCHMARK.score([p], {p.task_id: text}, Path("."), 1)
        assert score.passed is expected
    assert gpqa.BENCHMARK.score([p], {}, Path("."), 1)[0].detail["missing_response"]
