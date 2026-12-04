from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from evals.run import BENCHMARKS, SAMPLE_SALT, SPLITS, sample_key
from evals.types import Problem

Keep = Callable[[Problem], bool]


def ranked(name: str, keep: Keep | None = None) -> list[str]:
    problems = BENCHMARKS[name].load(None, None).problems
    chosen = [p for p in problems if keep is None or keep(p)]
    return [p.task_id for p in sorted(chosen, key=lambda p: sample_key(name, p.task_id))]


def easy_or_medium(p: Problem) -> bool:
    return p.meta.get("difficulty") in ("easy", "medium")


PLAN: dict[str, dict[str, Any]] = {
    "humanevalplus": {"dev": (0, None)},
    "math500": {"dev": (0, 125), "final": (250, 500)},
    "livecodebench": {"dev": (0, 32), "final": (32, 48), "keep": easy_or_medium},
    "ifeval": {"dev": (0, 32), "final": (32, 132)},
    "ifbench": {"final": (0, None)},
    "code2bench": {"final": (0, None), "exclude": {"sc/95"}},
    "aime2026": {"final": (0, None)},
    "hmmt_feb2026": {"final": (0, None)},
    "gpqa_diamond": {"final": (0, None)},
}


def build(names: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in names:
        plan = PLAN[name]
        order = [t for t in ranked(name, plan.get("keep")) if t not in plan.get("exclude", set())]
        entry: dict[str, Any] = {"available": len(order)}
        for split in ("dev", "final"):
            if split in plan:
                start, stop = plan[split]
                entry[split] = order[start:stop]
        dev, final = set(entry.get("dev", [])), set(entry.get("final", []))
        if dev & final:
            raise ValueError(f"{name} dev and final splits overlap")
        out[name] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the frozen dev and final problem lists")
    parser.add_argument("--benchmarks", nargs="+", default=list(PLAN))
    parser.add_argument("--out", type=Path, default=SPLITS)
    args = parser.parse_args()
    built = build(args.benchmarks)
    kept = json.loads(args.out.read_text())["benchmarks"] if args.out.exists() else {}
    report = {
        "salt": SAMPLE_SALT,
        "rule": "hash rank of each benchmark's problems; MATH500 ranks 0-249 and HumanEval+ "
        "were inspected during the 4B screening, so they serve only as dev and regression checks; "
        "code2bench sc/95 (Levenshtein distance) is left out: 38% of its 13-grams appear in one "
        "OpenCodeInstruct training row, the highest overlap of any benchmark problem",
        "benchmarks": {**kept, **built},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for name, entry in built.items():
        print(name, entry["available"], {k: len(v) for k, v in entry.items() if k != "available"})


if __name__ == "__main__":
    main()
