from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from chained_transformer.data import user_turn
from chained_transformer.generate import complete_batch
from chained_transformer.runtime import CONDITIONS, load, select
from evals.run import BENCHMARKS, SPLITS
from evals.types import Problem


def predict(
    run: Path,
    arm: str,
    problems: list[Problem],
    limit: int,
    out: Path,
    *,
    batch_size: int = 1,
    device: str | None = None,
    resume: bool = False,
) -> None:
    if batch_size < 1 or limit < 1 or not problems:
        raise ValueError("need problems, positive batch size and token limit")
    manifest = (run / "manifest.json").read_bytes()
    info = json.loads(manifest)
    cfg = info["settings"]
    device = device or cfg["device"]
    digest = hashlib.sha256(manifest)
    checkpoint, _ = CONDITIONS[arm]
    if checkpoint:
        with (run / f"{checkpoint}.safetensors").open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    digest.update(
        json.dumps(
            [arm, device, limit, batch_size, [(p.benchmark, p.task_id, p.prompt) for p in problems]]
        ).encode()
    )
    fingerprint = digest.hexdigest()
    start = 0
    if resume:
        with out.open("r+b") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    if not start and not line.startswith(b'{"task_id":'):
                        raise ValueError("unrecognized partial output, use a new path")
                    stream.truncate(stream.tell() - len(line))
                    break
                record = json.loads(line)
                if (
                    record["fingerprint"] != fingerprint
                    or start >= len(problems)
                    or record["task_id"] != problems[start].task_id
                ):
                    raise ValueError("cannot resume: changed model, settings or problems")
                start += 1
        if start == len(problems):
            return
    model, tok = load(info["model_snapshot"], cfg["rank"], cfg["targets"], cfg["seed"], device)
    route = select(model, run, arm)
    with out.open("a" if resume else "x") as stream:
        for i in range(start - start % batch_size, len(problems), batch_size):
            batch = problems[i : i + batch_size]
            results = complete_batch(model, tok, route, [user_turn(p.prompt) for p in batch], limit)
            for j, (p, result) in enumerate(zip(batch, results, strict=True)):
                if i + j < start:
                    continue
                record = dict(
                    task_id=p.task_id,
                    arm=arm,
                    run=str(run),
                    limit=limit,
                    device=device,
                    batch_size=batch_size,
                    fingerprint=fingerprint,
                    finished=result.stop == "turn_end",
                    **asdict(result),
                )
                print(json.dumps(record), file=stream, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy regression check on a frozen dev split")
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=CONDITIONS)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    ids = json.loads(SPLITS.read_text())["benchmarks"][args.benchmark].get("dev")
    if not ids or args.limit < 1 or args.batch_size < 1:
        parser.error("need dev IDs, a positive batch size and generation limit")
    loaded = BENCHMARKS[args.benchmark].load(None, None)
    index = {p.task_id: p for p in loaded.problems}
    predict(
        args.run,
        args.arm,
        [index[i] for i in ids],
        args.limit,
        args.out,
        batch_size=args.batch_size,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
