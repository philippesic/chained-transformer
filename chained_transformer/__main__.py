from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from chained_transformer.data import read_pairs
from chained_transformer.model import TARGETS, Route
from chained_transformer.runtime import load, restore, save, snapshot
from chained_transformer.train import Recipe, fit
from evals.compare import compare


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
        if args.arm not in ("both", arm):
            continue
        restore(model, initial)
        losses[arm] = fit(
            model, tok, recipe, route, train, dev, args.epochs, args.lr, args.accumulate, args.seed
        )
        path = out / f"{arm}.safetensors"
        save(model, path)
        original = load_file(str(initial))
        if all(torch.equal(p.detach().cpu(), original[k]) for k, p in model.weights().items()):
            raise RuntimeError(f"{arm} weights unchanged")
    initial.unlink()
    (out / "losses.json").write_text(json.dumps(losses))
    if args.arm == "both":
        compare(model, tok, dev, out, out, out, args.limit, args.seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare Qwen3 Writers on paired edits")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("examples/pairs.jsonl"))
    parser.add_argument("--base", default="tiny")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--targets", choices=TARGETS, default="qo+mlp")
    parser.add_argument("--objective", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--arm", choices=["writer", "plain", "both"], default="both")
    parser.add_argument("--accumulate", type=int, default=1)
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
        or min(args.accumulate, args.epochs, args.lr, args.limit, args.rank) <= 0
        or min(args.kl, args.replay) < 0
    ):
        parser.error(
            "positive batch, epochs, learning rate, limit and rank, nonnegative replay and KL"
        )
    run(args)


if __name__ == "__main__":
    main()
