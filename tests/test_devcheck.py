from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from chained_transformer import devcheck
from chained_transformer.checkpoint import load_checkpoint
from chained_transformer.devcheck import DevItem, DevSettings
from tools.tiny_checkpoint import build


def test_usable_tests_need_real_asserts_on_a_named_function() -> None:
    raw = json.dumps(["assert add(1, 2) == 3", "assert add(0, 0) == 0"])
    assert devcheck.usable_tests(raw, "Write `add`.") is not None
    assert devcheck.usable_tests(raw, "Write a function.") is None
    assert devcheck.usable_tests(json.dumps(["assert f() == None"]), "f") is None
    assert devcheck.usable_tests(json.dumps(["print(f())"]), "f") is None


def test_code_scoring_runs_the_tests_against_the_last_python_block() -> None:
    item = DevItem("code", "t/1", "Write `add`.", tests=["assert add(2, 3) == 5"])
    right = (
        "Here:\n```python\ndef add(a, b):\n    return a + b\n```\n"
        "Usage:\n```python\nprint(add(1, 2))\n```\n"
    )
    wrong = "```python\ndef add(a, b):\n    return a - b\n```\n"
    for response, expected in ((right, True), (wrong, False)):
        responses = {"t/1": devcheck.as_turn(response, thinking=False)}
        assert devcheck.score_code([item], responses, DevSettings(workers=1)) == [expected]


def test_saved_sets_load_back_with_a_stable_hash(tmp_path: Path) -> None:
    items = [DevItem("math", "m/1", "1+1?", "2"), DevItem("code", "c/1", "f", tests=["assert f()"])]
    devcheck.save(items, tmp_path / "set", {"seed": 0})
    assert devcheck.load(tmp_path / "set") == items
    source = json.loads((tmp_path / "set" / "source.json").read_text())
    assert source["content_sha256"] == devcheck.content_hash(items)
    assert source["counts"] == {"math": 1, "code": 1, "think": 0, "chat": 0, "prefixed": 0}


@pytest.mark.parametrize("variant", ["lora", None])
def test_run_reports_every_kind_and_restores_training_mode(
    tmp_path: Path, variant: str | None
) -> None:
    path = build(tmp_path / "model", variant)  # type: ignore[arg-type]
    built = load_checkpoint(path, dtype=torch.float32)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    items = [
        DevItem("math", "m/1", "What is $2+2$?", "4"),
        DevItem("code", "c/1", "Write `add`.", tests=["assert add(1, 1) == 2"]),
        DevItem("think", "t/1", "What is $2+2$?", "4"),
        DevItem("chat", "s/1", "How do I ask a good question?"),
    ]
    built.model.train()
    out = devcheck.run(
        built.model,
        built.routing,
        tok,
        items,
        tmp_path / "work",
        DevSettings(answer_tokens=12, think_tokens=8, think_min=2, workers=1),
    )
    assert built.model.training
    assert set(out) == {"math", "code", "think", "chat"}
    assert 0.0 <= out["math"]["accuracy"] <= 1.0
    assert 0.0 <= out["code"]["pass_rate"] <= 1.0
    assert 0.0 <= out["think"]["think_rate"] <= 1.0
    assert out["chat"]["n"] == 1 and "bold_per_1k_words" in out["chat"]


def test_writing_stats_count_model_habits() -> None:
    text = "Certainly! Here is **one** idea — and **another**.\n\n### Summary\n- a\n- b"
    stats = devcheck.writing_stats([text])
    assert stats["bold_per_1k_words"] > 0
    assert stats["em_dash_per_1k_words"] > 0
    assert stats["header_rate"] == 1.0
    assert stats["stock_opener_rate"] == 1.0
    plain = devcheck.writing_stats(["Yes, that works. Just keep the key safe."])
    assert plain["bold_per_1k_words"] == plain["em_dash_per_1k_words"] == 0.0


def test_rotation_takes_every_nth_item_of_each_kind() -> None:
    from chained_transformer.devcheck import DevItem, rotation

    items = [DevItem("math", f"m{i}", "p") for i in range(5)]
    items += [DevItem("chat", f"c{i}", "p") for i in range(3)]
    first = [i.task_id for i in rotation(items, 2, 0)]
    second = [i.task_id for i in rotation(items, 2, 1)]
    assert first == ["m0", "m2", "m4", "c0", "c2"] and second == ["m1", "m3", "c1"]
    assert len(rotation(items, 1, 0)) == len(items)


def test_phrase_rate_counts_profile_phrases_per_thousand_words() -> None:
    from tools.phrase_profile import overused, phrase_rate

    model = ["Here's a breakdown of the plan. Let me know if you'd like help."] * 20
    human = ["The plan works, but test it first."] * 20
    found = {r["phrase"] for r in overused(model, human, min_count=5, min_ratio=5.0)}
    assert "here's a breakdown" in found
    assert phrase_rate(["here's a breakdown of it"], ["here's a breakdown"]) == 200.0
    assert phrase_rate(["nothing to see"], ["here's a breakdown"]) == 0.0


def test_gsm8k_answers_are_the_number_after_the_marker() -> None:
    assert devcheck.gsm8k_answer("She pays 3 * 4 = <<3*4=12>>12.\n#### 12") == "12"
    assert devcheck.gsm8k_answer("#### 1,250") == "1250"
    assert devcheck.gsm8k_answer("#### -3.5") == "-3.5"
    assert devcheck.gsm8k_answer("no marker 12") is None
    assert devcheck.gsm8k_answer("#### twelve") is None


def test_math_scoring_grades_gsm8k_style_answers_exactly(tmp_path: Path) -> None:
    item = DevItem("math", "gsm8k-train/1", "How many?", "1250")
    for text, expected in (
        ("So the total is $\\boxed{1250}$.", True),
        ("So the total is $\\boxed{1,250}$.", True),
        ("So the total is $\\boxed{1205}$.", False),
        ("", False),
    ):
        responses = {item.task_id: devcheck.as_turn(text, thinking=False)}
        assert devcheck.score_math([item], responses, tmp_path, DevSettings(workers=1)) == [
            expected
        ]


def test_cut_before_first_fence_keeps_the_text_before_the_fence_line() -> None:
    text = "<think>\nplan\n</think>\n\nHere:\n```python\nx = 1\n```\n"
    assert devcheck.cut_before_first_fence(text) == "<think>\nplan\n</think>\n\nHere:\n"
    assert devcheck.cut_before_first_fence("no code") is None


def test_prefixed_items_come_from_finished_answers_that_reach_code(tmp_path: Path) -> None:
    items = [
        DevItem("code", "c/1", "Write `add`.", tests=["assert add(1, 1) == 2"]),
        DevItem("code", "c/2", "Write `sub`.", tests=["assert sub(1, 1) == 0"]),
        DevItem("code", "c/3", "Write `mul`.", tests=["assert mul(1, 1) == 1"]),
    ]
    devcheck.save(items, tmp_path / "base", {"seed": 0})
    answers = tmp_path / "answers.jsonl"
    rows = [
        {"task_id": "c/1", "text": "<think>\nok\n</think>\n\n```python\ndef add", "finished": True},
        {"task_id": "c/2", "text": "<think>\nlong", "finished": False},
        {"task_id": "c/3", "text": "<think>\nok\n</think>\n\nno code", "finished": True},
    ]
    answers.write_text("".join(json.dumps(r) + "\n" for r in rows))
    source = devcheck.with_prefixes(tmp_path / "base", answers, tmp_path / "out")
    assert source["counts"]["prefixed"] == 1 and source["counts"]["code"] == 3
    (item,) = [i for i in devcheck.load(tmp_path / "out") if i.kind == "prefixed"]
    assert item.task_id == "c/1" and item.prefix == "<think>\nok\n</think>\n\n"
    assert item.tests == ["assert add(1, 1) == 2"]


def test_prefixed_check_grades_prefix_plus_continuation(tmp_path: Path) -> None:
    path = build(tmp_path / "model", "lora")
    built = load_checkpoint(path, dtype=torch.float32)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    prefix = "<think>\nok\n</think>\n\n```python\ndef add(a, b):\n    return a + b\n```\n"
    items = [DevItem("prefixed", "p/1", "Write `add`.", None, ["assert add(1, 1) == 2"], prefix)]
    out = devcheck.run(
        built.model,
        built.routing,
        tok,
        items,
        tmp_path / "work",
        DevSettings(answer_tokens=6, workers=1),
    )
    assert out["prefixed"]["n"] == 1 and out["prefixed"]["pass_rate"] == 1.0
    assert 0.0 <= out["prefixed"]["fence_entry"] <= 1.0
