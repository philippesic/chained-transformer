from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from evals import humanevalplus, ifeval, math500
from evals.types import Benchmark, Score

BENCHMARKS: dict[str, Benchmark] = {
    "math500": math500.BENCHMARK,
    "humanevalplus": humanevalplus.BENCHMARK,
    **ifeval.BENCHMARKS,
}
SPLITS = Path(__file__).with_name("data") / "benchmark-splits.json"


def grade(
    bench: Benchmark, ids: list[str], responses: dict[str, str], out: Path, workers: int = 1
) -> list[Score]:
    if not ids or len(set(ids)) != len(ids) or set(responses) != set(ids):
        raise ValueError("provide exactly one response per selected task, including failures")
    loaded = bench.load(None, None)
    problems = {p.task_id: p for p in loaded.problems}
    if missing := set(ids) - problems.keys():
        raise ValueError(f"benchmark has changed, missing {sorted(missing)[:3]}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "source.json").write_text(json.dumps(loaded.source, indent=2))
    scores = bench.score([problems[i] for i in ids], responses, out, workers)
    if [s.task_id for s in scores] != ids:
        raise ValueError("scorer lost or reordered problems")
    (out / "scores.jsonl").write_text("".join(json.dumps(asdict(s)) + "\n" for s in scores))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade a frozen split of thinking-on responses")
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("responses", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=["dev", "final"], default="dev")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    ids = json.loads(SPLITS.read_text())["benchmarks"][args.benchmark].get(args.split)
    if not ids:
        parser.error(f"no {args.split} split for {args.benchmark}")
    responses: dict[str, str] = {}
    for line in args.responses.read_text().splitlines():
        row = json.loads(line)
        if row["task_id"] in responses or not isinstance(row["response"], str):
            parser.error("duplicate task or non-text response")
        responses[row["task_id"]] = row["response"] if row["finished"] is True else ""
    scores = grade(BENCHMARKS[args.benchmark], ids, responses, args.out, args.workers)
    print(f"{sum(s.passed for s in scores)}/{len(scores)} passed")


if __name__ == "__main__":
    main()
