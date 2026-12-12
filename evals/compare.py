from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from chained_transformer.data import Pair, Tokenizer, read_pairs, user_turn
from chained_transformer.generate import Session
from chained_transformer.model import Route, Writer
from chained_transformer.modes import THINK_CLOSE
from chained_transformer.runtime import CONDITIONS, inference_id, load, select
from evals import review
from evals.review import Answer, intact, write_ballots


def answer(
    model: Writer, tok: Tokenizer, row: Pair, route: Route, limit: int, handoff: bool
) -> Answer:
    session = Session(model, tok, route)
    before = model.routing.calls
    response, finished = session.complete(row.handoff if handoff else row.prefix, limit)
    if not handoff:
        _, closed, response = response.partition(THINK_CLOSE)
        finished = finished and bool(closed)
    calls = model.routing.calls - before
    if route == Route.BASE and (calls or session.active):
        raise RuntimeError("adapter ran in the base control")
    if handoff and route != Route.BASE and (not session.active or not calls):
        raise RuntimeError("adapter never ran at the handoff")
    stop = session.stop if finished or session.stop != "turn_end" else "missing_think_close"
    processed, active = session.processed, session.active
    followup = None
    followup_stop = None
    passed = None
    if row.followup and not handoff:
        passed = False
        followup_stop = "first_turn_incomplete"
        if finished:
            text, done = session.complete("\n" + user_turn(row.followup), limit)
            _, marker, followup = text.partition(THINK_CLOSE)
            followup_stop = session.stop if marker or not done else "missing_think_close"
            passed = done and bool(marker) and followup.strip() == row.followup_exact
    return Answer(
        response,
        finished,
        intact(row, response, finished),
        processed,
        active,
        calls,
        stop,
        None if row.exact is None else finished and response.strip() == row.exact,
        followup,
        followup_stop,
        passed,
        model.routing.calls - before - calls,
        session.active - active,
    )


def compare(
    model: Writer,
    tok: Tokenizer,
    dev: list[Pair],
    writer: Path,
    plain: Path,
    out: Path,
    limit: int,
    seed: int,
    ballot_mode: str = "handoff",
    cache: Path | None = None,
) -> None:
    groups: dict[tuple[str, bool], list[Answer]] = defaultdict(list)
    cases: list[tuple[Pair, dict[str, Answer]]] = [(r, {}) for r in dev]
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with (out / "answers.jsonl").open("x") as stream:
        for arm in CONDITIONS:
            root = plain if arm == "plain" else writer
            route = select(model, root, arm)
            if cache:
                manifest = json.loads((root / "manifest.json").read_text())
                settings = manifest["settings"]
                prefix = inference_id(
                    root,
                    arm,
                    [
                        manifest["model_snapshot"],
                        seed,
                        limit,
                        settings["rank"],
                        settings["targets"],
                        str(model.base.device),
                        manifest["data_sha256"],
                    ],
                    __file__,
                    review.__file__,
                )
            for row, answers in cases:
                for handoff in (True, False):
                    saved = None
                    if cache:
                        name = json.dumps([prefix, row.task, row.audience, handoff])
                        saved = cache / (hashlib.sha256(name.encode()).hexdigest() + ".json")
                    reused = bool(saved and saved.exists())
                    if saved and reused:
                        result = Answer(**json.loads(saved.read_text()))
                    else:
                        result = answer(model, tok, row, route, limit, handoff)
                        if saved:
                            temp = saved.with_suffix(".tmp")
                            temp.write_text(json.dumps(asdict(result)))
                            temp.replace(saved)
                    groups[arm, handoff].append(result)
                    if handoff == (ballot_mode == "handoff"):
                        answers[arm] = result
                    record = dict(
                        task=row.task,
                        audience=row.audience,
                        arm=arm,
                        handoff=handoff,
                        reused=reused,
                        **asdict(result),
                    )
                    print(json.dumps(record), file=stream)
    write_ballots(out, cases, seed)
    print(f"{out}: {len(dev)} dev. Greedy diagnostic only.")
    summary = {}
    for (arm, handoff), results in groups.items():
        label = arm + (" handoff" if handoff else " end-to-end")
        counts = dict(
            active=sum(a.active for a in results),
            calls=sum(a.calls for a in results),
            finished=sum(a.finished for a in results),
            intact=sum(a.intact for a in results),
            total=len(results),
            capped=sum(a.stop == "limit" for a in results),
            exact_pass=sum(a.exact is True for a in results),
            exact_total=sum(a.exact is not None for a in results),
            followup_pass=sum(a.followup_pass is True for a in results),
            followup_total=sum(a.followup_pass is not None for a in results),
        )
        summary[label] = counts
        print(label, counts)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare independently trained adapters")
    parser.add_argument("--writer", type=Path, required=True)
    parser.add_argument("--plain", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("examples/pairs.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--ballots", choices=["handoff", "end-to-end"], default="handoff")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    manifests = [
        json.loads((root / "manifest.json").read_text()) for root in (args.writer, args.plain)
    ]
    base = manifests[0]["model_snapshot"]
    cfg = manifests[0]["settings"]
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    for item in manifests:
        if (
            item["data_sha256"] != digest
            or item["model_snapshot"] != base
            or any(item["settings"][k] != cfg[k] for k in ("rank", "targets", "seed", "device"))
        ):
            parser.error(
                "match base, architecture, initialization seed, training device and input pairs"
            )
    if args.limit < 1:
        parser.error("choose a positive token limit")
    dev = [r for r in read_pairs(args.data) if r.split == "dev"]
    model, tok = load(base, cfg["rank"], cfg["targets"], cfg["seed"], args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "comparison.json").write_text(json.dumps(vars(args), default=str, indent=2))
    compare(
        model,
        tok,
        dev,
        args.writer,
        args.plain,
        args.out,
        args.limit,
        cfg["seed"],
        args.ballots,
        args.cache,
    )


if __name__ == "__main__":
    main()
