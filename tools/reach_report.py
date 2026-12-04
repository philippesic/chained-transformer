from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

SAMPLE_MARK = "#s"
BOOTSTRAP = 10_000


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def per_task(run: Path, bench: str) -> dict[str, dict[str, Any]]:
    scores = read_jsonl(run / bench / "scores.jsonl")
    responses = {r["task_id"]: r for r in read_jsonl(run / bench / "responses.jsonl")}
    out: dict[str, dict[str, Any]] = {}
    for s in scores:
        key = f"{s['task_id']}{SAMPLE_MARK}{s['sample']}" if "sample" in s else s["task_id"]
        text = responses[key]["text"]
        row = out.setdefault(s["task_id"], {"passed": [], "fence": [], "capped": [], "rethink": []})
        row["passed"].append(bool(s["passed"]))
        row["fence"].append(text.lstrip().startswith("```"))
        row["capped"].append(not responses[key]["finished"])
        row["rethink"].append("<think>" in text)
    return out


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return statistics.fmean(x for r in rows for x in r[field]) if rows else float("nan")


def interval(diffs: list[float], seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choice(diffs) for _ in diffs) for _ in range(BOOTSTRAP))
    return means[int(0.025 * BOOTSTRAP)], means[int(0.975 * BOOTSTRAP) - 1]


def compare(
    meta: list[dict[str, Any]], base: Path, other: Path, bench: str, total: int
) -> dict[str, Any]:
    a, b = per_task(base, bench), per_task(other, bench)
    report: dict[str, Any] = {"prefixes": len(meta), "total_problems": total, "groups": {}}
    for name, keep in (("original_pass", True), ("original_fail", False), ("all", None)):
        ids = [m["task_id"] for m in meta if keep is None or m["base_passed"] is keep]
        diffs = [
            statistics.fmean(map(float, b[t]["passed"]))
            - statistics.fmean(map(float, a[t]["passed"]))
            for t in ids
        ]
        low, high = interval(diffs)
        group: dict[str, Any] = {"tasks": len(ids)}
        for arm, data in (("base", a), ("other", b)):
            rows = [data[t] for t in ids]
            group[arm] = {
                "pass_rate": round(rate(rows, "passed"), 4),
                "fence_entry": round(rate(rows, "fence"), 4),
                "cap_hits": sum(x for r in rows for x in r["capped"]),
                "return_to_thinking": sum(x for r in rows for x in r["rethink"]),
            }
        group["mean_diff"] = round(statistics.fmean(diffs), 4)
        group["diff_95"] = [round(low, 4), round(high, 4)]
        group["points_of_total"] = round(100 * sum(diffs) / total, 2)
        group["points_95"] = [
            round(100 * low * len(ids) / total, 2),
            round(100 * high * len(ids) / total, 2),
        ]
        group["tasks_better"] = sum(d > 0 for d in diffs)
        group["tasks_worse"] = sum(d < 0 for d in diffs)
        report["groups"][name] = group
    report["per_task"] = {
        m["task_id"]: {
            "original_pass": m["base_passed"],
            "base": sum(a[m["task_id"]]["passed"]),
            "other": sum(b[m["task_id"]]["passed"]),
            "samples": len(a[m["task_id"]]["passed"]),
        }
        for m in meta
    }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Paired identical-prefix continuations: pass rates, fence entry, cap hits"
    )
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--other", type=Path, required=True)
    parser.add_argument("--bench", default="humanevalplus")
    parser.add_argument(
        "--total", type=int, default=80, help="problems the points are counted over"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare(read_jsonl(args.meta), args.base, args.other, args.bench, args.total)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["groups"], indent=1))


if __name__ == "__main__":
    main()
