from __future__ import annotations

import argparse
import json
from pathlib import Path


def choose(question: str, options: tuple[str, ...]) -> str:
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
            for key in ("prompt", "a", "b"):
                text = "".join(c for c in row[key] if c.isprintable() or c in "\n\t")
                print(f"\n{key.upper()}\n{text}")
            rating = {"id": row["id"]}
            for side in "ab":
                rating["correct_" + side] = (
                    choose(f"Is {side.upper()} accurate, complete and compliant?", ("y", "n"))
                    == "y"
                )
            rating["better"] = choose("Which helps this reader act?", ("a", "b", "tie"))
            print(json.dumps(rating), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Review blind answers. Interrupt and resume anytime."
    )
    parser.add_argument("ballots", type=Path)
    parser.add_argument("ratings", type=Path)
    args = parser.parse_args()
    rate(args.ballots, args.ratings)
