from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from chained_transformer.__main__ import main
from chained_transformer.data import read_pairs
from evals import math500
from evals.predict import predict
from evals.rate import rate
from evals.review import Answer, intact, summarize, write_ballots
from evals.run import grade
from evals.types import Loaded, Problem


def test_full_rehearsal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "run"
    monkeypatch.setattr(
        sys, "argv", ["writer", "--out", str(out), "--objective", "dpo", "--limit", "3"]
    )
    main()
    assert (out / "writer.safetensors").read_bytes() != (out / "plain.safetensors").read_bytes()
    answers = [json.loads(s) for s in (out / "answers.jsonl").read_text().splitlines()]
    assert len(answers) == 16
    for row in answers:
        assert not row["finished"] and not row["intact"]
        if row["arm"] == "base" or (row["arm"] == "writer" and not row["handoff"]):
            assert row["calls"] == row["active"] == 0
        elif row["arm"] == "writer":
            assert row["calls"] > 0 and 0 < row["active"] < row["processed"]
        else:
            assert row["active"] == row["processed"]
    key = json.loads((out / "key.json").read_text())
    ballots = [json.loads(s) for s in (out / "ballots.jsonl").read_text().splitlines()]
    assert len(key) == len(ballots) == 2
    assert all(set(b) == {"id", "prompt", "audience", "answers"} for b in ballots)
    assert all(len(set(b["answers"])) == len(b["answers"]) for b in ballots)
    replies = iter(["redo", "skip", "save", "save"])
    monkeypatch.setattr("builtins.input", lambda q: "n" if "compliant" in q else next(replies))
    for _ in range(3):
        rate(out / "ballots.jsonl", out / "ratings.jsonl")
    rated = [json.loads(line) for line in (out / "ratings.jsonl").read_text().splitlines()]
    assert len(rated) == 2 and summarize(key, rated)["plain"]["failures"] == 2
    with pytest.raises(ValueError, match="rank"):
        summarize(key, ballots)
    with pytest.raises(ValueError, match="exactly once"):
        summarize(key, rated[:-1])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["writer end-to-end"]["finished"] == 0
    assert summary["writer end-to-end"]["followup_total"] == 1
    assert summary["writer end-to-end"]["followup_pass"] == 0
    for arm in ("base", "static", "plain", "writer"):
        path = out / f"{arm}.jsonl"
        predict(out, arm, [Problem("math500", "x", "2+2?")], 2, path)
        response = json.loads(path.read_text())
        assert not response["finished"] and response["task_id"] == "x"
        assert (response["active"] > 0) == (arm in {"static", "plain"})
    with pytest.raises(FileExistsError):
        main()


def test_bad_handoffs_fail() -> None:
    code, _, math, expert = read_pairs(Path("examples/pairs.jsonl"))
    assert intact(expert, "25%", True)
    assert not intact(expert, "The answer is 25%.", True)
    assert intact(code, code.revision, True)
    assert not intact(code, code.revision.replace("len(items)", "len(items)+1"), True)
    assert not intact(math, "25%", False)
    assert not intact(math, "Beautifully written but wrong.", True)


def test_grade_every_selected_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench = math500.BENCHMARK
    problems = [Problem("math500", i, "2+2", {"answer": "4"}) for i in ("x", "y")]
    monkeypatch.setattr(bench, "load", lambda limit, source: Loaded(problems, {}))
    responses = {"x": "<think>ok</think>\\boxed{4}", "y": "<think>\\boxed{4}"}
    with pytest.raises(ValueError, match="exactly one"):
        grade(bench, ["x"], responses, tmp_path / "missing")
    scores = grade(bench, ["y", "x"], responses, tmp_path / "grades")
    assert [s.passed for s in scores] == [False, True]


def test_independent_training_and_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from evals.compare import main as compare

    for arm, lr in (("plain", "0.002"), ("writer", "0.001")):
        folder = tmp_path / arm
        monkeypatch.setattr(
            sys,
            "argv",
            ["train", "--arm", arm, "--lr", lr, "--out", str(folder), "--accumulate", "2"],
        )
        main()
        assert set(json.loads((folder / "losses.json").read_text())) == {arm}
        assert not (folder / "answers.jsonl").exists()
    args = [
        "compare",
        "--writer",
        str(tmp_path / "writer"),
        "--plain",
        str(tmp_path / "plain"),
        "--limit",
        "2",
        "--out",
        str(tmp_path / "evaluation"),
    ]
    args.extend(["--cache", str(tmp_path / "cache")])
    monkeypatch.setattr(sys, "argv", args)
    compare()
    assert len((tmp_path / "evaluation" / "answers.jsonl").read_text().splitlines()) == 16
    args[args.index("--out") + 1] = str(tmp_path / "repeat")
    args.extend(["--ballots", "end-to-end"])
    compare()
    repeat = tmp_path / "repeat"
    assert all(
        json.loads(line)["reused"] for line in (repeat / "answers.jsonl").read_text().splitlines()
    )
    assert all(
        json.loads(line)["answers"] == [""]
        for line in (repeat / "ballots.jsonl").read_text().splitlines()
    )
    weights = tmp_path / "plain" / "plain.safetensors"
    weights.write_bytes((tmp_path / "writer" / "writer.safetensors").read_bytes())
    changed = tmp_path / "changed"
    args[args.index("--out") + 1] = str(changed)
    compare()
    for line in (changed / "answers.jsonl").read_text().splitlines():
        record = json.loads(line)
        assert record["reused"] == (record["arm"] != "plain")
    manifest = tmp_path / "plain" / "manifest.json"
    config = json.loads(manifest.read_text())
    config["settings"]["seed"] += 1
    manifest.write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        compare()


def test_distinct_blind_answers_share_ranks_and_gate_failures(tmp_path: Path) -> None:
    row = read_pairs(Path("examples/pairs.jsonl"))[0]
    answers = {
        k: Answer(v, True, k != "static", 1, 0, 0, "turn_end", None, None, None, None)
        for k, v in dict(base="same", writer="best", static="wrong", plain="same").items()
    }
    write_ballots(tmp_path, [(row, answers)], 42)
    ballot = json.loads((tmp_path / "ballots.jsonl").read_text())
    assert sorted(ballot["answers"]) == ["best", "same", "wrong"]
    key = json.loads((tmp_path / "key.json").read_text())
    ranks = [2 if text == "same" else 1 for text in ballot["answers"]]
    report = summarize(key, [dict(id=ballot["id"], ranks=ranks)])
    assert report["writer"]["credit_vs_base"] == 1
    assert report["plain"]["credit_vs_base"] == 0.5
    assert report["static"]["credit_vs_base"] == 0
    assert report["static"]["by_audience"]["newcomer"]["failures"] == 1


def test_prediction_resume_replays_only_partial_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train", "--arm", "writer", "--out", str(out)])
    main()
    prompts = [Problem("math500", str(i), "hi" * (i + 1)) for i in range(5)]
    path = out / "answers.jsonl"
    predict(out, "static", prompts, 4, path, batch_size=2)
    expected = path.read_bytes()
    lines = expected.splitlines(keepends=True)
    assert all(json.loads(line)["calls"] > 0 for line in lines)
    path.write_bytes(b"".join(lines[:3]) + lines[3][:15])
    with pytest.raises(ValueError, match="cannot resume"):
        predict(out, "static", prompts, 4, path, batch_size=1, resume=True)
    predict(out, "static", prompts, 4, path, batch_size=2, resume=True)
    assert path.read_bytes() == expected
    predict(out, "static", prompts, 4, path, batch_size=2, resume=True)
    assert path.read_bytes() == expected
    path.write_bytes(b'{"task_id": "unrelated"}')
    with pytest.raises(ValueError, match="unrecognized"):
        predict(out, "static", prompts, 4, path, batch_size=2, resume=True)
    assert path.read_bytes() == b'{"task_id": "unrelated"}'
