from __future__ import annotations

from pathlib import Path

import pytest

from evals import matharena
from evals.math500 import Record
from evals.run import BENCHMARKS


def test_competitions_are_registered() -> None:
    assert BENCHMARKS["aime2026"].name == "aime2026"
    assert BENCHMARKS["hmmt_feb2026"].name == "hmmt_feb2026"


def test_load_prefixes_ids_and_asks_for_a_boxed_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    recs = [Record(str(i), f"Problem {i}", str(i * 7), None, None) for i in range(1, 31)]
    monkeypatch.setattr(matharena, "records", lambda dataset: (recs, {"dataset": dataset}))
    loaded = matharena.BENCHMARKS["aime2026"].load(2, None)
    first = loaded.problems[0]
    assert first.task_id == "aime2026/1" and first.meta["answer"] == "7"
    assert first.prompt.startswith("Problem 1\n\n") and "\\boxed{}" in first.prompt
    assert loaded.source["count"] == 30 and loaded.source["loaded"] == 2


def test_load_rejects_a_wrong_problem_count(monkeypatch: pytest.MonkeyPatch) -> None:
    recs = [Record("1", "p", "1", None, None)]
    monkeypatch.setattr(matharena, "records", lambda dataset: (recs, {}))
    with pytest.raises(ValueError, match="expected 30"):
        matharena.BENCHMARKS["aime2026"].load(None, None)


def test_scores_reference_and_wrong_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("math_verify")
    recs = [
        Record(str(i), f"Problem {i}", a, None, None)
        for i, a in enumerate(["277", "-\\frac{1}{21}"] * 15)
    ]
    monkeypatch.setattr(matharena, "records", lambda dataset: (recs, {}))
    bench = matharena.BENCHMARKS["aime2026"]
    problems = bench.load(2, None).problems
    right = {p.task_id: str(bench.reference_response(p)) for p in problems}
    wrong = {p.task_id: right[problems[1 - i].task_id] for i, p in enumerate(problems)}
    assert [s.passed for s in bench.score(problems, right, tmp_path, 1)] == [True, True]
    assert [s.passed for s in bench.score(problems, wrong, tmp_path, 1)] == [False, False]
