from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.segments import after_thinking
from evals.types import Loaded, Problem, Score

NAME = "gpqa_diamond"
DATASET = "Idavidrein/gpqa"
CONFIG = "gpqa_diamond"
REVISION = "83022cefff930aea54f654c0b282e74b9eeda5c6"
EXPECTED = 198
LETTERS = "ABCD"
SHUFFLE_SALT = "chained-transformer-gpqa-v1"
TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be "
    "of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. "
    "Think step by step before answering.\n\n{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)
ANSWER_LINE = re.compile(r"(?i)answer\s*[:：]\s*\**\s*\$?\s*\(?\s*([A-D])\b")
BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-D])\)?\s*\}?\s*\}")


def record_key(record_id: str) -> str:
    return hashlib.sha256(f"{SHUFFLE_SALT}:{record_id}".encode()).hexdigest()


def shuffled(record_id: str, correct: str, wrong: Sequence[str], slot: int) -> list[str]:
    others = list(wrong)
    random.Random(int(record_key(record_id)[:16], 16)).shuffle(others)
    return [*others[:slot], correct, *others[slot:]]


def rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from datasets import load_dataset

    data = load_dataset(DATASET, CONFIG, split="train", revision=REVISION)
    info = {
        "kind": "hf",
        "dataset": DATASET,
        "config": CONFIG,
        "revision": REVISION,
        "fingerprint": getattr(data, "_fingerprint", None),
        "shuffle_salt": SHUFFLE_SALT,
    }
    return [dict(r) for r in data], info


def problem_of(row: Mapping[str, Any], slot: int) -> Problem:
    wrong = [str(row[f"Incorrect Answer {i}"]).strip() for i in (1, 2, 3)]
    options = shuffled(str(row["Record ID"]), str(row["Correct Answer"]).strip(), wrong, slot)
    prompt = TEMPLATE.format(
        question=str(row["Question"]).strip(), **dict(zip(LETTERS, options, strict=True))
    )
    return Problem(
        benchmark=NAME,
        task_id=f"{NAME}/{row['Record ID']}",
        prompt=prompt,
        meta={"answer": LETTERS[slot], "domain": row.get("High-level domain")},
    )


def balanced(records: Sequence[Mapping[str, Any]]) -> list[Problem]:
    ranked = sorted(range(len(records)), key=lambda i: record_key(str(records[i]["Record ID"])))
    slot = {i: rank % len(LETTERS) for rank, i in enumerate(ranked)}
    return [problem_of(r, slot[i]) for i, r in enumerate(records)]


def extract(answer: str) -> str | None:
    lines = ANSWER_LINE.findall(answer)
    if lines:
        return str(lines[-1]).upper()
    boxed = BOXED.findall(answer)
    return str(boxed[-1]).upper() if boxed else None


class GPQADiamond:
    name = NAME

    def load(self, limit: int | None, source: str | None) -> Loaded:
        if source not in (None, "hf"):
            raise ValueError(f"{NAME} loads only from Hugging Face, not {source!r}")
        records, info = rows()
        if len(records) != EXPECTED:
            raise ValueError(f"expected {EXPECTED} {NAME} questions, got {len(records)}")
        problems = balanced(records)
        picked = problems if limit is None else problems[:limit]
        info.update(benchmark=NAME, count=len(problems), loaded=len(picked))
        return Loaded(problems=picked, source=info)

    def score(
        self,
        problems: Sequence[Problem],
        responses: Mapping[str, str],
        workdir: Path,
        workers: int,
    ) -> list[Score]:
        scores = []
        for p in problems:
            text = responses.get(p.task_id, "")
            closed = "</think>" in text
            picked = extract(after_thinking(text)) if closed else None
            detail = {
                "think_closed": closed,
                "picked": picked,
                "gold": p.meta["answer"],
                "missing_response": p.task_id not in responses,
            }
            scores.append(Score(p.task_id, picked == p.meta["answer"], detail))
        return scores

    def reference_response(self, problem: Problem) -> str | None:
        return f"<think>\n\n</think>\n\nAnswer: {problem.meta['answer']}"


BENCHMARK = GPQADiamond()


def qualify() -> dict[str, Any]:
    problems = BENCHMARK.load(None, None).problems
    gold = {p.task_id: str(p.meta["answer"]) for p in problems}

    def rate(responses: Mapping[str, str]) -> float:
        scores = BENCHMARK.score(problems, responses, Path("."), 1)
        return sum(s.passed for s in scores) / len(scores)

    shift = {t: LETTERS[(LETTERS.index(g) + 1) % 4] for t, g in gold.items()}
    think = "<think>\nLet me compare the options.\n</think>\n\n"
    return {
        "n": len(problems),
        "gold_letter_counts": {x: sum(g == x for g in gold.values()) for x in LETTERS},
        "reference": rate({p.task_id: BENCHMARK.reference_response(p) or "" for p in problems}),
        "reference_in_prose": rate(
            {
                t: f"{think}The best match is option ({g}).\n\nAnswer: **{g}**"
                for t, g in gold.items()
            }
        ),
        "reference_boxed": rate(
            {t: f"{think}So the answer is $\\boxed{{{g}}}$." for t, g in gold.items()}
        ),
        "wrong_letter": rate({t: f"{think}Answer: {s}" for t, s in shift.items()}),
        "right_letter_only_in_unclosed_thinking": rate(
            {t: f"<think>\nAnswer: {g}" for t, g in gold.items()}
        ),
        "empty": rate({t: "" for t in gold}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPQA Diamond scorer qualification")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = qualify()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
