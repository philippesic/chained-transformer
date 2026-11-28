from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from datasets import load_from_disk

from chained_transformer.attention import use_attention
from chained_transformer.checkpoint import load_checkpoint
from chained_transformer.modes import MODE_NAMES
from chained_transformer.train import IGNORE, make_batch, token_losses

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def row_key(input_ids: Iterable[int]) -> str:
    return hashlib.sha256(json.dumps(list(input_ids)).encode()).hexdigest()


def pick_rows(data: Any, limit: int | None, exclude: Any | None) -> list[int]:
    seen = {row_key(r) for r in exclude["input_ids"]} if exclude is not None else set()
    keep = [
        i
        for i, (ids, complete) in enumerate(zip(data["input_ids"], data["complete"], strict=True))
        if complete and row_key(ids) not in seen
    ]
    return keep[:limit] if limit else keep


@torch.no_grad()
def row_losses(
    built: Any, row: dict[str, Any], seq_len: int, device: torch.device
) -> dict[str, Any]:
    batch = make_batch(row, seq_len, device, None)
    if built.routing is not None:
        built.routing.set(batch.mode_ids)
    losses = token_losses(built.model, batch, 256).double().cpu()
    valid = (batch.targets.reshape(-1) != IGNORE).cpu()
    labels = batch.target_labels.reshape(-1).cpu()[valid]
    sums = torch.zeros(len(MODE_NAMES), dtype=torch.float64).index_add_(0, labels, losses[valid])
    counts = torch.bincount(labels, minlength=len(MODE_NAMES))
    return {
        "sum": {MODE_NAMES[i]: float(sums[i]) for i in range(len(MODE_NAMES))},
        "count": {MODE_NAMES[i]: int(counts[i]) for i in range(len(MODE_NAMES))},
    }


def summarize(records: list[dict[str, Any]], reference: str | None) -> dict[str, Any]:
    by_model: dict[str, dict[int, dict[str, Any]]] = {}
    for r in records:
        by_model.setdefault(r["model"], {})[r["row"]] = r
    out: dict[str, Any] = {"loss": "nats per token, token-weighted over rows", "models": {}}
    for name, rows in by_model.items():
        entry: dict[str, Any] = {"rows": len(rows)}
        for label in ["all", *MODE_NAMES]:
            labels = MODE_NAMES if label == "all" else [label]
            total = sum(r["sum"][x] for r in rows.values() for x in labels)
            count = sum(r["count"][x] for r in rows.values() for x in labels)
            entry[label] = {"loss": round(total / count, 5) if count else None, "tokens": count}
        out["models"][name] = entry
    if reference and reference in by_model:
        ref = by_model[reference]
        diffs: dict[str, Any] = {}
        for name, rows in by_model.items():
            if name == reference:
                continue
            shared = sorted(set(rows) & set(ref))
            diffs[name] = {"rows": len(shared)}
            for label in ["all", *MODE_NAMES]:
                labels = MODE_NAMES if label == "all" else [label]
                per_row = []
                for i in shared:
                    count = sum(rows[i]["count"][x] for x in labels)
                    if count:
                        mine = sum(rows[i]["sum"][x] for x in labels) / count
                        theirs = sum(ref[i]["sum"][x] for x in labels) / count
                        per_row.append(mine - theirs)
                if len(per_row) > 1:
                    diffs[name][label] = {
                        "rows": len(per_row),
                        "mean_row_diff": round(statistics.fmean(per_row), 5),
                        "se": round(statistics.stdev(per_row) / math.sqrt(len(per_row)), 5),
                    }
        out["minus_reference"] = {"reference": reference, "by_model": diffs}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Held-out loss by segment label for checkpoints")
    parser.add_argument("--models", nargs="+", required=True, help="NAME=CHECKPOINT")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, help="drop rows that also appear in this dataset")
    parser.add_argument("--rows", type=int, help="first N eligible rows")
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--reference", help="model the others are compared with, row by row")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=list(DTYPES), default="float32")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = load_from_disk(str(args.data))
    exclude = load_from_disk(str(args.exclude)) if args.exclude else None
    rows = pick_rows(data, args.rows, exclude)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "rows.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    done = {(r["model"], r["row"]) for r in records}
    device = torch.device(args.device)
    with path.open("a") as sink:
        for item in args.models:
            name, _, checkpoint = item.partition("=")
            todo = [i for i in rows if (name, i) not in done]
            if not todo:
                continue
            built = load_checkpoint(checkpoint, dtype=DTYPES[args.dtype], device=device)
            use_attention(built.model, "auto")
            built.model.config.use_cache = False
            built.model.eval()
            for i in todo:
                row = data[i]
                record = {"model": name, "row": i, "domain": row["domain"]}
                record |= row_losses(built, row, args.seq_len, device)
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                records.append(record)
            print(f"{name}: {len(todo)} rows", flush=True)
            del built
    summary = summarize(records, args.reference)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
