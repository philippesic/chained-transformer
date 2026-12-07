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


FORMS = ("stub", "assert_example", "docstring", "prose_named", "prose_unnamed", "bugfix")
RETENTION = (("math-plain", "math500"), ("math-think", "math500"), ("he-think", "humanevalplus"))


def retention_scores(run: Path) -> dict[str, float]:
    out = {}
    for sub, bench in RETENTION:
        for k, v in per_problem(run / "retention" / sub / bench / "scores.jsonl").items():
            out[f"{sub}:{k}"] = v
    return out


def lengths(run: Path) -> dict[str, dict[str, float]]:
    out = {}
    for sub, bench in RETENTION:
        rows = cb.jsonl(run / "retention" / sub / bench / "scores.jsonl")
        cap = 4096 if sub == "math-plain" else 8192
        out[sub] = {
            "mean_tokens": sum(r["new_tokens"] for r in rows) / len(rows),
            "cap_hits": sum(r["new_tokens"] >= cap for r in rows),
            "code_token_answers": sum(r["tokens_by_mode"]["code"] > 0 for r in rows),
        }
    return out


def summary(a: argparse.Namespace) -> None:
    runs = ROOT / "runs"
    base = runs / "base"
    out: dict[str, Any] = {"dev": {}, "arms": {}}
    base_dev = per_problem(base / "dev/codebank/scores.jsonl")
    out["dev"]["base"] = 100 * sum(base_dev.values()) / len(base_dev)
    for d in sorted(runs.glob("*-*")):
        out["dev"][d.name] = paired(base_dev, per_problem(d / "dev/codebank/scores.jsonl"))
    base_primary: dict[str, dict[str, float]] = {
        b: per_problem(ROOT / "base-s4" / b / "scores.jsonl") for b in ("humanevalplus", "mbppplus")
    }
    base_held = per_problem(base / "heldout/codebank/scores.jsonl", "prompt")
    base_ret = retention_scores(base)
    out["base_lengths"] = lengths(base)
    for arm in a.arms:
        run = runs / arm
        res: dict[str, Any] = {}
        pooled_b: dict[str, float] = {}
        pooled_r: dict[str, float] = {}
        for bench, b in base_primary.items():
            r = per_problem(run / "primary" / bench / "scores.jsonl")
            res[bench] = paired(b, r)
            pooled_b.update(b)
            pooled_r.update(r)
        res["primary"] = paired(pooled_b, pooled_r)
        held = per_problem(run / "heldout/codebank/scores.jsonl", "prompt")
        by_problem = per_problem(run / "heldout/codebank/scores.jsonl")
        res["heldout"] = paired(per_problem(base / "heldout/codebank/scores.jsonl"), by_problem)
        res["heldout_by_form"] = {
            f: paired(
                {k: v for k, v in base_held.items() if k.endswith("|" + f)},
                {k: v for k, v in held.items() if k.endswith("|" + f)},
            )
            for f in FORMS
        }
        ret = retention_scores(run)
        res["retention"] = {
            sub: paired(
                {k: v for k, v in base_ret.items() if k.startswith(sub)},
                {k: v for k, v in ret.items() if k.startswith(sub)},
            )
            for sub, _ in RETENTION
        }
        res["retention"]["pooled"] = paired(base_ret, ret)
        res["lengths"] = lengths(run)
        out["arms"][arm] = res
    r0, r1 = (per_problem(runs / x / "heldout/codebank/scores.jsonl") for x in a.arms)
    out["heldout_second_minus_first"] = paired(r0, r1)
    out["replay"] = json.loads((ROOT / "slice-replay.json").read_text())
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(
        json.dumps(out["arms"][a.arms[0]]["primary"]), json.dumps(out["arms"][a.arms[1]]["primary"])
    )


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
    m = sub.add_parser("summary")
    m.add_argument("--arms", nargs=2, default=["routed-3e-5", "plain-1e-5"])
    m.add_argument("--out", default="results/b5-pilot/summary.json")
    m.set_defaults(fn=summary)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
