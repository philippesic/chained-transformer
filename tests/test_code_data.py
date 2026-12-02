from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chained_transformer.code_data import EMPTY_THINK, passing_rows
from chained_transformer.data import SliceStats, labelled_rows
from chained_transformer.model import BASE_MODEL, load_tokenizer
from chained_transformer.modes import MODE_NAMES, segment_labels


def write_shard(path: Path, scores: list[float]) -> Path:
    table = pa.table(
        {
            "input": [f"Write f{i}." for i in range(len(scores))],
            "output": [
                f"```python\ndef f{i}():\n    return {i}\n```\nDone." for i in range(len(scores))
            ],
            "domain": ["generic"] * len(scores),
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
