from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset

from tools.heldout_loss import main
from tools.tiny_checkpoint import build


def _row(start: int, complete: bool = True) -> dict[str, object]:
    ids = [start + i for i in range(24)]
    return {
        "input_ids": ids,
        "mode_ids": [0] * 8 + [1] * 8 + [2] * 8,
        "loss_mask": [0] * 4 + [1] * 20,
        "complete": complete,
        "domain": "code",
    }


def test_same_weights_give_zero_difference_and_excluded_rows_drop(tmp_path: Path) -> None:
    Dataset.from_list([_row(10), _row(40), _row(70, complete=False), _row(100)]).save_to_disk(
        str(tmp_path / "data")
    )
    Dataset.from_list([_row(40)]).save_to_disk(str(tmp_path / "train"))
    full = build(tmp_path / "full", "full")
    plain = build(tmp_path / "plain", None)
    argv = ["--models", f"a={full}", f"b={full}", f"p={plain}", "--data", str(tmp_path / "data")]
    argv += ["--exclude", str(tmp_path / "train"), "--reference", "a", "--device", "cpu"]
    main([*argv, "--seq-len", "32", "--out", str(tmp_path / "out")])
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["models"]["a"]["rows"] == 2
    assert summary["models"]["a"]["all"]["tokens"] == 2 * 20
    same = summary["minus_reference"]["by_model"]["b"]
    assert same["all"]["mean_row_diff"] == 0.0 and same["code"]["mean_row_diff"] == 0.0
    assert "p" in summary["minus_reference"]["by_model"]
    lines = (tmp_path / "out" / "rows.jsonl").read_text().splitlines()
    main([*argv, "--seq-len", "32", "--out", str(tmp_path / "out")])
    assert len((tmp_path / "out" / "rows.jsonl").read_text().splitlines()) == len(lines) == 6
