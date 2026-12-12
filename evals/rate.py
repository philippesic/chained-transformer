from __future__ import annotations

import argparse
import json
from pathlib import Path


def ask(question: str, options: list[str]) -> str:
    while True:
        answer = input(f"{question} ({'/'.join(options)}) ").lower().strip()
        if answer in options:
            return answer


def rate(ballots: Path, ratings: Path) -> None:
    rows = [json.loads(line) for line in ballots.read_text().splitlines()]
    seen = set()
    if ratings.exists():
        seen = {json.loads(line)["id"] for line in ratings.read_text().splitlines()}
        if not seen.issubset({r["id"] for r in rows}) or ratings.samefile(ballots):
            raise ValueError("choose a separate ratings file for this set of ballots")
    with ratings.open("a") as stream:
        for number, row in enumerate(rows, 1):
            if row["id"] in seen:
                continue
            print(f"\n{number}/{len(rows)}  {row['audience']}")
            answers = row["answers"]
            for i, value in enumerate([row["prompt"], *answers]):
                text = "".join(c for c in value if c.isprintable() or c in "\n\t")
                print(f"\n{'Answer ' + str(i) if i else 'Prompt'}\n{text}")
            while True:
                valid = [
                    ask(f"Is answer {i + 1} accurate, complete and compliant?", ["y", "n"]) == "y"
                    for i in range(len(answers))
                ]
                choices = [str(j + 1) for j in range(sum(valid))]
                ranks = [
                    None
                    if not ok
                    else 1
                    if sum(valid) == 1
                    else int(
                        ask(f"Helpfulness rank for answer {i + 1}, 1 best, ties allowed", choices)
                    )
                    for i, ok in enumerate(valid)
                ]
                action = ask(f"Ranks {ranks}, None means failed", ["save", "redo", "skip"])
                if action == "save":
                    print(json.dumps(dict(id=row["id"], ranks=ranks)), file=stream, flush=True)
                if action != "redo":
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Review blind answers. Interrupt and resume anytime."
    )
    parser.add_argument("ballots", type=Path)
    parser.add_argument("ratings", type=Path)
    args = parser.parse_args()
    rate(args.ballots, args.ratings)
