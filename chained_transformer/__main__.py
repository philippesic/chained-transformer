from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from chained_transformer.data import Pair, Tokenizer, read_pairs, user_turn
from chained_transformer.generate import Session
from chained_transformer.model import TARGETS, Route, Writer
from chained_transformer.modes import THINK_CLOSE
from chained_transformer.runtime import CONDITIONS, load, restore, save, select, snapshot
from chained_transformer.train import Recipe
from evals.review import Answer, intact, write_ballots


def fit(
    model: Writer,
    tok: Tokenizer,
    recipe: Recipe,
    route: Route,
    train: list[Pair],
    epochs: int,
    lr: float,
) -> list[float]:
    optimizer = torch.optim.AdamW(model.weights().values(), lr=lr)
    losses = []
    for _ in range(epochs):
        for row in train:
            optimizer.zero_grad(set_to_none=True)
            loss = recipe.loss(model, tok, row, route)
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite loss on {row.task}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.weights().values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
    optimizer.zero_grad(set_to_none=True)
    return losses


def answer(
    model: Writer, tok: Tokenizer, row: Pair, route: Route, limit: int, handoff: bool
) -> Answer:
    session = Session(model, tok, route)
    before = sum(a.calls for a in model.adapters)
    response, finished = session.complete(row.handoff if handoff else row.prefix, limit)
    if not handoff:
        _, closed, response = response.partition(THINK_CLOSE)
        finished = finished and bool(closed)
    calls = sum(a.calls for a in model.adapters) - before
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
    )


def run(args: argparse.Namespace) -> None:
    rows = read_pairs(args.data)
    train = [r for r in rows if r.split == "train"]
    dev = [r for r in rows if r.split == "dev"]
    if not train or not dev:
        raise ValueError("need separate train and dev tasks")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    recipe = Recipe(args.objective, replay=args.replay, kl=args.kl)
    base = snapshot(args.base)
    model, tok = load(base, args.rank, args.targets, args.seed, args.device)
    manifest = dict(
        settings=vars(args),
        recipe=asdict(recipe),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        model_snapshot=base,
        train=len(train),
        dev=len(dev),
        adapters=len(model.adapters),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    initial = out / "initial.safetensors"
    save(model, initial)
    losses = {}
    for arm, route in [("writer", Route.WRITER), ("plain", Route.ALWAYS)]:
        restore(model, initial)
        losses[arm] = fit(model, tok, recipe, route, train, args.epochs, args.lr)
        path = out / f"{arm}.safetensors"
        save(model, path)
        original = load_file(str(initial))
        if all(torch.equal(p.detach().cpu(), original[k]) for k, p in model.weights().items()):
            raise RuntimeError(f"{arm} weights unchanged")
    initial.unlink()
    (out / "losses.json").write_text(json.dumps(losses))
    groups: dict[tuple[str, bool], list[Answer]] = defaultdict(list)
    cases: list[tuple[Pair, dict[str, Answer]]] = [(r, {}) for r in dev]
    with (out / "answers.jsonl").open("w") as stream:
        for arm in CONDITIONS:
            route = select(model, out, arm)
            for row, answers in cases:
                for handoff in (True, False):
                    result = answer(model, tok, row, route, args.limit, handoff)
                    groups[arm, handoff].append(result)
                    if handoff:
                        answers[arm] = result
                    record = dict(
                        task=row.task,
                        audience=row.audience,
                        arm=arm,
                        handoff=handoff,
                        **asdict(result),
                    )
                    print(json.dumps(record), file=stream)
    write_ballots(out, cases, args.seed)
    print(f"{out}: {len(train)} train, {len(dev)} dev. Greedy diagnostic only.")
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
    parser = argparse.ArgumentParser(description="Train and compare Qwen3 Writers on paired edits")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("examples/pairs.jsonl"))
    parser.add_argument("--base", default="tiny")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--targets", choices=TARGETS, default="qo+mlp")
    parser.add_argument("--objective", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--replay", type=float, default=0.25)
    parser.add_argument("--kl", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (
        not all(math.isfinite(v) for v in (args.lr, args.kl, args.replay))
        or min(args.epochs, args.lr, args.limit, args.rank) <= 0
        or min(args.kl, args.replay) < 0
    ):
        parser.error("positive epochs, learning rate, limit and rank, nonnegative replay and KL")
    run(args)


if __name__ == "__main__":
    main()
