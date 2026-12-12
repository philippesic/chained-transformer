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
    followup_calls: int = 0
    followup_active: int = 0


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
        texts = list(dict.fromkeys(a.text for a in answers.values()))
        rng.shuffle(texts)
        slots = {arm: texts.index(a.text) for arm, a in answers.items()}
        identity = json.dumps([row.task, row.audience, row.prompt, texts, slots, seed])
        uid = hashlib.sha256(identity.encode()).hexdigest()[:20]
        ballots.append(dict(id=uid, prompt=row.prompt, audience=row.audience, answers=texts))
        key[uid] = dict(
            task=row.task,
            audience=row.audience,
            slots=slots,
            intact={name: a.intact for name, a in answers.items()},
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
    failures_by_audience: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    base_by_audience: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rating in ratings:
        item = key[rating["id"]]
        audience = item["audience"]
        slots = item["slots"]
        ranks = rating.get("ranks")
        if (
            not isinstance(ranks, list)
            or len(ranks) != len(set(slots.values()))
            or any(
                x is not None and (type(x) is not int or not 1 <= x <= len(ranks)) for x in ranks
            )
        ):
            raise ValueError(f"{rating['id']}: supply a rank or null for every distinct answer")

        ranking = {
            name: (ranks[i] if item["intact"][name] and ranks[i] is not None else len(ranks) + 1)
            for name, i in slots.items()
        }
        base = ranking["base"]
        for arm in ("writer", "plain", "static"):
            candidate = ranking[arm]
            failures[arm] += int(candidate > len(ranks))
            base_failures[arm] += int(base > len(ranks))
            failures_by_audience[arm][audience] += int(candidate > len(ranks))
            base_by_audience[arm][audience] += int(base > len(ranks))
            score = 0.5 if candidate == base else float(candidate < base)
            grouped[arm][item["task"]].append(score)
            audience_scores[arm][audience].append(score)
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
            by_audience={
                k: dict(
                    credit_vs_base=mean(v),
                    pairs=len(v),
                    failures=failures_by_audience[arm][k],
                    base_failures=base_by_audience[arm][k],
                )
                for k, v in audience_scores[arm].items()
            },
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
