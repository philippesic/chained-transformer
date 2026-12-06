from __future__ import annotations

import argparse
import glob
import json
import random
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from datasets import Dataset, concatenate_datasets, load_from_disk

from chained_transformer import code_bank as cb
from chained_transformer.code_data import CODE_FEATURES, EMPTY_THINK, code_rows
from chained_transformer.data import SliceStats
from chained_transformer.model import BASE_MODEL

ROOT = Path("artifacts/b5")
OASST2 = str(
    Path.home() / ".cache/huggingface/hub/datasets--OpenAssistant--oasst2/snapshots/*/data/train-*"
)
SAMPLING = {
    True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
}


def problem_of(task_id: str) -> str:
    return task_id.split("|")[0]


def target(a: argparse.Namespace) -> None:
    ds = load_from_disk(a.source)
    order = list(range(len(ds)))
    random.Random(a.seed).shuffle(order)
    seen: set[str] = set()
    keep: list[int] = []
    for i in order:
        pid = problem_of(ds[i]["task_id"])
        if pid not in seen:
            seen.add(pid)
            keep.append(i)
        if len(keep) == a.rows:
            break
    if len(keep) < a.rows:
        raise SystemExit(f"only {len(keep)} distinct problems")
    out = ds.select(keep)
    out.save_to_disk(str(ROOT / "slice-target"))
    print("target", len(out), "assistant tokens", sum(out["assistant_tokens"]))
    print(Counter(out["domain"]))


def oasst2_prompts() -> list[dict[str, str]]:
    import pyarrow.parquet as pq

    cols = ["message_id", "parent_id", "role", "lang", "text", "deleted", "review_result"]
    rows = pq.read_table(glob.glob(OASST2)[0], columns=cols).to_pylist()
    _, grams = cb.eval_surface()
    seen: set[str] = set()
    out = []
    for r in rows:
        if r["parent_id"] is not None or r["role"] != "prompter" or r["lang"] != "en":
            continue
        if r["deleted"] or r["review_result"] is False:
            continue
        text = r["text"].strip()
        if text in seen or any(g in grams for g in cb.ngrams(text, 13)):
            continue
        seen.add(text)
        out.append({"id": f"oasst2-{r['message_id']}", "text": text})
    return out


def replay_jobs(a: argparse.Namespace) -> None:
    jobs = []
    for p in oasst2_prompts():
        for think in (True, False):
            jobs.append(
                {
                    "id": f"{p['id']}|{'think' if think else 'plain'}",
                    "messages": [{"role": "user", "content": p["text"]}],
                    "n": 1,
                    "max_tokens": a.max_tokens,
                    "think": think,
                    **SAMPLING[think],
                }
            )
    random.Random(a.seed).shuffle(jobs)
    n = cb.write_jsonl(ROOT / "jobs-replay.jsonl", jobs)
    print("replay jobs", n)


def replay_answer(r: dict[str, Any]) -> str | None:
    content = r["content"].strip()
    if r["finish"] != "stop" or not content:
        return None
    if r["id"].endswith("|think"):
        reasoning = r["reasoning"].strip()
        if not reasoning:
            return None
        return f"<think>\n{reasoning}\n</think>\n\n{content}"
    return EMPTY_THINK + content


def replay_slice(a: argparse.Namespace) -> None:
    prompts = {j["id"]: j["messages"][0]["content"] for j in cb.jsonl(ROOT / "jobs-replay.jsonl")}
    outs = cb.jsonl(ROOT / "replay-answers.jsonl")
    by_setting: dict[str, list[tuple[str, str]]] = {"think": [], "plain": []}
    finish = Counter((r["id"].split("|")[1], r["finish"]) for r in outs)
    for r in outs:
        answer = replay_answer(r)
        if answer is not None:
            by_setting[r["id"].split("|")[1]].append((r["id"], answer))
    half = a.rows // 2
    take = by_setting["think"][:half]
    take += by_setting["plain"][: a.rows - len(take)]
    if len(take) < a.rows:
        raise SystemExit(f"only {len(take)} usable replay answers; {dict(finish)}")

    def source() -> Iterator[dict[str, Any]]:
        for key, answer in take:
            yield {
                "conversations": [
                    {"from": "human", "value": prompts[key]},
                    {"from": "gpt", "value": answer},
                ],
                "domain": "replay-" + key.split("|")[1],
                "source": "qwen3-0.6b-self",
                "extra": {"task_id": key, "unit_tests": []},
            }

    with tempfile.TemporaryDirectory(dir=ROOT) as cache:
        ds = Dataset.from_generator(
            code_rows,
            gen_kwargs={
                "rows": 0,
                "num_shards": 1,
                "tokenizer_name": BASE_MODEL,
                "stats": SliceStats(),
                "source": source,
            },
            features=CODE_FEATURES,
            cache_dir=cache,
            keep_in_memory=False,
        )
        ds.save_to_disk(str(ROOT / "slice-replay"))
    tgt = load_from_disk(str(ROOT / "slice-target"))
    mixed = concatenate_datasets([tgt, ds])
    mixed.save_to_disk(str(ROOT / "slice-plain"))
    summary = {
        "finish": {f"{k[0]}:{k[1]}": v for k, v in finish.items()},
        "replay_rows": len(ds),
        "replay_by_setting": dict(Counter(ds["domain"])),
        "replay_assistant_tokens": sum(ds["assistant_tokens"]),
        "target_assistant_tokens": sum(tgt["assistant_tokens"]),
        "replay_over_seq_len": sum(len(x) > 4096 for x in ds["input_ids"]),
    }
    (ROOT / "slice-replay.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def per_problem(scores: Path, by: str = "problem") -> dict[str, float]:
    groups: dict[str, list[bool]] = {}
    for r in cb.jsonl(scores):
        key = r["task_id"] if by == "prompt" else r["task_id"].split("|")[0]
        groups.setdefault(key, []).append(bool(r["passed"]))
    return {k: sum(v) / len(v) for k, v in groups.items()}


def paired(base: dict[str, float], arm: dict[str, float]) -> dict[str, float]:
    keys = sorted(base.keys() & arm.keys())
    diffs = [arm[k] - base[k] for k in keys]
    n = len(diffs)
    mean = sum(diffs) / n
    sd = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5
    se = sd / n**0.5
    return {
        "n": n,
        "base": 100 * sum(base[k] for k in keys) / n,
        "arm": 100 * sum(arm[k] for k in keys) / n,
        "gain": 100 * mean,
        "lo": 100 * (mean - 1.96 * se),
        "hi": 100 * (mean + 1.96 * se),
    }


def compare(a: argparse.Namespace) -> None:
    base_dir = Path(a.base)
    for arm in a.arms:
        for bench in a.benchmarks:
            b, r = base_dir / bench / "scores.jsonl", Path(arm) / bench / "scores.jsonl"
            if not (b.exists() and r.exists()):
                continue
            res = paired(per_problem(b), per_problem(r))
            print(arm, bench, " ".join(f"{k}={v:.1f}" for k, v in res.items()))


def main() -> None:
    ap = argparse.ArgumentParser(prog="tools.b5")
    sub = ap.add_subparsers(required=True)
    t = sub.add_parser("target")
    t.add_argument("--source", default="artifacts/code-bank/slice-stage1-06b")
    t.add_argument("--rows", type=int, default=8192)
    t.add_argument("--seed", type=int, default=5)
    t.set_defaults(fn=target)
    j = sub.add_parser("replay-jobs")
    j.add_argument("--max-tokens", type=int, default=3500)
    j.add_argument("--seed", type=int, default=7)
    j.set_defaults(fn=replay_jobs)
    s = sub.add_parser("replay-slice")
    s.add_argument("--rows", type=int, default=8192)
    s.set_defaults(fn=replay_slice)
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--arms", nargs="+", required=True)
    c.add_argument("--benchmarks", nargs="+", default=["codebank"])
    c.set_defaults(fn=compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
