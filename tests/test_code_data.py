from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chained_transformer.code_data import (
    EMPTY_THINK,
    code_closes,
    code_rows,
    final_code_end,
    passing_rows,
)
from chained_transformer.data import SliceStats, labelled_rows
from chained_transformer.model import BASE_MODEL, load_tokenizer
from chained_transformer.modes import MODE_NAMES, segment_labels


def write_shard(path: Path, scores: list[float], outputs: list[str] | None = None) -> Path:
    n = len(scores)
    table = pa.table(
        {
            "id": [f"t{i}" for i in range(n)],
            "input": [f"Write f{i}." for i in range(n)],
            "output": outputs
            or [f"```python\ndef f{i}():\n    return {i}\n```\nDone." for i in range(n)],
            "domain": ["generic"] * n,
            "unit_tests": [json.dumps([f"assert f{i}() == {i}"]) for i in range(n)],
            "average_test_score": scores,
        }
    )
    pq.write_table(table, path)
    return path


def test_passing_rows_filters_skips_and_limits(tmp_path: Path) -> None:
    shard = write_shard(tmp_path / "a.parquet", [1.0, 0.5, 1.0, 1.0, 0.9, 1.0])
    rows = list(passing_rows([shard], limit=2, min_score=1.0, skip=1))
    assert [r["conversations"][0]["value"] for r in rows] == ["Write f2.", "Write f3."]
    assert rows[0]["conversations"][1]["value"].startswith(EMPTY_THINK)


def test_rows_label_fenced_code_as_code_after_empty_thinking(tmp_path: Path) -> None:
    try:
        load_tokenizer()
    except OSError as exc:
        pytest.skip(f"cannot load the Qwen3 tokenizer: {exc}")
    shard = write_shard(tmp_path / "a.parquet", [1.0])
    stats = SliceStats()
    (record,) = labelled_rows(0, 1, BASE_MODEL, stats, source=lambda: passing_rows([shard], 1, 1.0))
    assert record["complete"]
    labels = [
        MODE_NAMES[lab]
        for lab, keep in zip(segment_labels(record["mode_ids"]), record["loss_mask"], strict=True)
        if keep
    ]
    assert labels.count("code") > labels.count("answer") > 0
    assert stats.loss_tokens_by_label["code"] == labels.count("code")


def test_passing_rows_carry_task_ids_and_tests_and_drop_unclosed_code(tmp_path: Path) -> None:
    outputs = ["```python\ndef f0():\n    return 0", "no code here", "```python\nx = 2\n```"]
    shard = write_shard(tmp_path / "a.parquet", [1.0, 1.0, 1.0], outputs)
    (row,) = passing_rows([shard], limit=5, min_score=1.0)
    assert row["extra"] == {"task_id": "t2", "unit_tests": ["assert f2() == 2"]}


def test_code_closes_needs_every_fence_closed() -> None:
    assert code_closes("Here:\n```python\nx = 1\n```\nDone.")
    assert not code_closes("Here:\n```python\nx = 1\n")
    assert not code_closes("plain words")
    assert not code_closes("```python\na\n```\n```python\nb")


def test_final_code_end_counts_through_the_closing_fence() -> None:
    assert final_code_end([2, 2, 1, 1, 1, 2, 2]) == 6
    assert final_code_end([2, 2, 2]) == -1


def test_code_rows_mark_where_the_final_code_ends(tmp_path: Path) -> None:
    try:
        tok = load_tokenizer()
    except OSError as exc:
        pytest.skip(f"cannot load the Qwen3 tokenizer: {exc}")
    shard = write_shard(tmp_path / "a.parquet", [1.0])
    (record,) = code_rows(
        rows=0,
        num_shards=1,
        tokenizer_name=BASE_MODEL,
        stats=SliceStats(),
        source=lambda: passing_rows([shard], 1, 1.0),
    )
    assert record["task_id"] == "t0" and record["unit_tests"] == ["assert f0() == 0"]
    kept = str(tok.decode(record["input_ids"][: record["final_code_end"]]))
    assert kept.endswith("```\n") and "return 0" in kept
    assert "Done" not in kept
