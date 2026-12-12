from __future__ import annotations

import argparse
import json
from pathlib import Path

from chained_transformer.data import user_turn
from chained_transformer.generate import Session
from chained_transformer.runtime import CONDITIONS, load, select
from evals.run import BENCHMARKS, SPLITS
from evals.types import Problem


def predict(run: Path, arm: str, problems: list[Problem], limit: int, out: Path) -> None:
    manifest = json.loads((run / "manifest.json").read_text())
    cfg = manifest["settings"]
    model, tok = load(
        manifest["model_snapshot"], cfg["rank"], cfg["targets"], cfg["seed"], cfg["device"]
    )
    route = select(model, run, arm)
    with out.open("x") as stream:
        for problem in problems:
            session = Session(model, tok, route)
            text, finished = session.complete(user_turn(problem.prompt), limit)
            record = dict(
                task_id=problem.task_id,
                arm=arm,
                run=str(run),
                limit=limit,
                response=text,
                finished=finished,
                processed=session.processed,
                active=session.active,
            )
            print(json.dumps(record), file=stream, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy regression check on a frozen dev split")
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=CONDITIONS)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    ids = json.loads(SPLITS.read_text())["benchmarks"][args.benchmark].get("dev")
    if not ids or args.limit < 1:
        parser.error("need a benchmark with dev IDs and a positive generation limit")
    loaded = BENCHMARKS[args.benchmark].load(None, None)
    index = {p.task_id: p for p in loaded.problems}
    predict(args.run, args.arm, [index[i] for i in ids], args.limit, args.out)


if __name__ == "__main__":
    main()
