from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from chained_transformer.data import Pair
from chained_transformer.modes import protected_blocks


@dataclass(frozen=True)
class Answer:
    text: str
    finished: bool
    intact: bool
    processed: int
    active: int
    calls: int
    stop: str
    exact: bool | None
    followup: str | None
    followup_stop: str | None
    followup_pass: bool | None


def intact(row: Pair, text: str, finished: bool) -> bool:
    if not finished or not text.strip() or any(s not in text for s in row.required):
        return False
    if row.exact is not None and text.strip() != row.exact:
        return False
    try:
        return protected_blocks(text) == protected_blocks(row.original)
    except ValueError:
        return False


def write_ballots(out: Path, cases: list[tuple[Pair, dict[str, Answer]]], seed: int) -> None:
    rng = random.Random(seed)
    ballots = []
    key = {}
    for row, answers in cases:
        for arm in ("writer", "static", "plain"):
            sides = ["base", arm]
            rng.shuffle(sides)
            a, b = (answers[name] for name in sides)
            identity = json.dumps([row.task, row.audience, row.prompt, sides, a.text, b.text, seed])
            uid = hashlib.sha256(identity.encode()).hexdigest()[:20]
            ballots.append(
                dict(
                    id=uid,
                    prompt=row.prompt,
                    audience=row.audience,
                    a=a.text,
                    b=b.text,
                    correct_a=None,
                    correct_b=None,
                    better=None,
                )
            )
            key[uid] = dict(
                task=row.task,
                audience=row.audience,
                arm=arm,
                candidate="ab"[sides.index(arm)],
                intact_a=a.intact,
                intact_b=b.intact,
            )
    rng.shuffle(ballots)
    (out / "ballots.jsonl").write_text(
        "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in ballots)
    )
    (out / "key.json").write_text(json.dumps(key, indent=2))


def summarize(key: dict[str, Any], ratings: list[dict[str, Any]]) -> dict[str, Any]:
    if not key or len(ratings) != len(key) or {r["id"] for r in ratings} != set(key):
        raise ValueError("rate every ballot exactly once")
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    failures: dict[str, int] = defaultdict(int)
    base_failures: dict[str, int] = defaultdict(int)
    audience_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rating in ratings:
        item = key[rating["id"]]
        side = item["candidate"]
        if rating["better"] not in ("a", "b", "tie") or any(
            type(rating["correct_" + s]) is not bool for s in "ab"
        ):
            raise ValueError(f"{rating['id']}: fill both correctness flags and better (a/b/tie)")
        usable = {s: item["intact_" + s] and rating["correct_" + s] for s in "ab"}
        if not usable["b" if side == "a" else "a"]:
            base_failures[item["arm"]] += 1
        if not usable[side]:
            failures[item["arm"]] += 1
        if usable["a"] != usable["b"]:
            score = float(usable[side])
        elif not usable["a"] or rating["better"] == "tie":
            score = 0.5
        else:
            score = float(rating["better"] == side)
        grouped[item["arm"]][item["task"]].append(score)
        audience_scores[item["arm"]][item["audience"]].append(score)
    report = {}
    for arm, tasks in grouped.items():
        means = [mean(v) for v in tasks.values()]
        rng = random.Random(0)
        interval = None
        if len(means) > 1:
            samples = sorted(mean(rng.choices(means, k=len(means))) for _ in range(2000))
            interval = [samples[49], samples[1949]]
        report[arm] = dict(
            tasks=len(means),
            pairs=sum(map(len, tasks.values())),
            failures=failures[arm],
            base_failures=base_failures[arm],
            credit_vs_base=mean(means),
            by_audience={k: mean(v) for k, v in audience_scores[arm].items()},
            task_bootstrap_95=interval,
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Score completed, blinded audience comparisons")
    parser.add_argument("key", type=Path)
    parser.add_argument("ratings", type=Path)
    args = parser.parse_args()
    report = summarize(
        json.loads(args.key.read_text()),
        [json.loads(s) for s in args.ratings.read_text().splitlines()],
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
