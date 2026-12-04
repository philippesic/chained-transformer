from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from evals.math500 import Math500, Record, content_sha256, oracle_checks
from evals.types import Loaded, Problem

COMPETITIONS = {
    "aime2026": ("MathArena/aime_2026", 30),
    "hmmt_feb2026": ("MathArena/hmmt_feb_2026", 33),
}


def records(dataset: str) -> tuple[list[Record], dict[str, Any]]:
    from datasets import load_dataset

    rows = load_dataset(dataset, split="train")
    info: dict[str, Any] = {
        "kind": "hf",
        "dataset": dataset,
        "split": "train",
        "fingerprint": getattr(rows, "_fingerprint", None),
    }
    out = []
    for row in rows:
        answer = str(row["answer"]).strip()
        problem = str(row["problem"])
        if not answer or not problem:
            raise ValueError(f"{dataset} row {row['problem_idx']} has no problem or answer")
        out.append(Record(str(row["problem_idx"]), problem, answer, None, None))
    return out, info


class MathArena(Math500):
    def __init__(self, name: str) -> None:
        self.name = name
        self.dataset, self.expected = COMPETITIONS[name]

    def load(self, limit: int | None, source: str | None) -> Loaded:
        if source not in (None, "hf"):
            raise ValueError(f"{self.name} loads only from Hugging Face, not {source!r}")
        recs, info = records(self.dataset)
        if len(recs) != self.expected:
            raise ValueError(
                f"expected {self.expected} problems in {self.dataset}, got {len(recs)}"
            )
        picked = recs if limit is None else recs[:limit]
        info.update(
            benchmark=self.name,
            count=len(recs),
            loaded=len(picked),
            content_sha256=content_sha256(recs),
        )
        problems = [
            Problem(
                benchmark=self.name,
                task_id=f"{self.name}/{r.unique_id}",
                prompt=f"{r.problem}\n\nPlease reason step by step, and put your final answer "
                "within \\boxed{}.",
                meta={"answer": r.answer, "subject": None, "level": None},
            )
            for r in picked
        ]
        return Loaded(problems=problems, source=info)


BENCHMARKS = {name: MathArena(name) for name in COMPETITIONS}


def main() -> None:
    parser = argparse.ArgumentParser(description="MathArena scorer oracle checks")
    parser.add_argument("--competition", choices=list(COMPETITIONS), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as workdir:
        report = oracle_checks(
            None, None, args.workers, Path(workdir), BENCHMARKS[args.competition]
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for name in ("reference", "shifted_answers", "box_only_in_unclosed_thinking"):
        print(name, report[name]["primary"], "lenient", report[name]["lenient"])


if __name__ == "__main__":
    main()
