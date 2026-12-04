from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from chained_transformer.modes import THINK_CLOSE, THINK_OPEN
from chained_transformer.surgery import Routing

KINDS = ("math", "code", "think", "chat", "prefixed")
MATH_DATASET = "openai/gsm8k"
MATH_LICENSE = "MIT"
CODE_SHARD = 48
EMPTY_THINKING = f"{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"
FENCE = "```"
STOCK_OPENERS = ("certainly", "sure", "of course", "great question", "absolutely", "great ")
HEADER = re.compile(r"^#{1,6} ", re.M)
BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s", re.M)
BOLD = re.compile(r"\*\*[^*\n]+\*\*")
CALLED = re.compile(r"assert\s+(?:not\s+)?\(?\s*([A-Za-z_]\w*)\(")


@dataclass(frozen=True)
class DevItem:
    kind: str
    task_id: str
    prompt: str
    answer: str | None = None
    tests: list[str] = field(default_factory=list)
    prefix: str = ""


@dataclass(frozen=True)
class DevSettings:
    answer_tokens: int = 1024
    think_tokens: int = 256
    think_min: int = 32
    batch_size: int = 0
    workers: int = 8
    test_timeout_s: float = 10.0
    decode: str = "auto"
    phrases: tuple[str, ...] = ()


def as_record(item: DevItem) -> dict[str, Any]:
    record = asdict(item)
    if not record["prefix"]:
        del record["prefix"]
    return record


def content_hash(items: Sequence[DevItem]) -> str:
    blob = json.dumps([as_record(i) for i in items], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def save(items: Sequence[DevItem], path: Path, source: dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with (path / "items.jsonl").open("w") as f:
        for item in items:
            f.write(json.dumps(as_record(item)) + "\n")
    report = {**source, "counts": {k: sum(i.kind == k for i in items) for k in KINDS}}
    report["content_sha256"] = content_hash(items)
    (path / "source.json").write_text(json.dumps(report, indent=2) + "\n")


def load(path: Path) -> list[DevItem]:
    with (path / "items.jsonl").open() as f:
        return [DevItem(**json.loads(line)) for line in f if line.strip()]


def gsm8k_answer(solution: str) -> str | None:
    _, sep, tail = solution.rpartition("####")
    answer = tail.strip().replace(",", "")
    return answer if sep and re.fullmatch(r"-?\d+(?:\.\d+)?", answer) else None


def math_items(n: int, think_n: int, seed: int, exclude: set[str]) -> list[DevItem]:
    from datasets import load_dataset

    from evals.math500 import make_prompt

    pool = []
    for i, row in enumerate(load_dataset(MATH_DATASET, "main", split="train")):
        gold = gsm8k_answer(row["answer"])
        if gold is None or row["question"].strip() in exclude:
            continue
        pool.append((f"gsm8k-train/{i}", row["question"], gold))
    rng = random.Random(seed)
    picked = rng.sample(pool, n + think_n)
    items = [DevItem("math", tid, make_prompt(p), gold) for tid, p, gold in picked[:n]]
    items += [DevItem("think", tid, make_prompt(p), gold) for tid, p, gold in picked[n:]]
    return items


def dataset_revision(name: str) -> str | None:
    from huggingface_hub import HfApi

    try:
        return HfApi().dataset_info(name).sha
    except Exception:
        return None


def usable_tests(raw: str, prompt: str) -> list[str] | None:
    tests = [t.strip() for t in json.loads(raw)]
    if not tests or any(not t.startswith("assert ") for t in tests):
        return None
    if all("== None" in t or " is None" in t for t in tests):
        return None
    called = {m.group(1) for t in tests if (m := CALLED.match(t))}
    if not called or any(name not in prompt for name in called):
        return None
    return tests


def code_items(n: int, seed: int, shard: int = CODE_SHARD) -> list[DevItem]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from chained_transformer.code_data import DATASET, shard_path

    path = hf_hub_download(DATASET, shard_path(shard), repo_type="dataset")
    columns = ["id", "input", "unit_tests", "average_test_score", "domain"]
    pool = []
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
        for row in batch.to_pylist():
            if float(row["average_test_score"]) < 1.0 or row["domain"] != "algorithmic":
                continue
            tests = usable_tests(row["unit_tests"], row["input"])
            if tests is not None and len(row["input"]) <= 3000:
                pool.append(DevItem("code", f"oci/{shard}/{row['id']}", row["input"], None, tests))
        if len(pool) >= 20 * n:
            break
    return random.Random(seed).sample(pool, n)


def benchmark_texts() -> set[str]:
    from datasets import load_dataset

    return {str(r["problem"]).strip() for r in load_dataset("HuggingFaceH4/MATH-500", split="test")}


def build(out: Path, math_n: int, code_n: int, think_n: int, seed: int) -> dict[str, Any]:
    exclude = benchmark_texts()
    items = math_items(math_n, think_n, seed, exclude) + code_items(code_n, seed)
    source = {
        "math": f"{MATH_DATASET} main train split ({MATH_LICENSE}), integer answers after ####",
        "math_revision": dataset_revision(MATH_DATASET),
        "code": f"nvidia/OpenCodeInstruct shard {CODE_SHARD}, algorithmic, all tests passing",
        "seed": seed,
    }
    save(items, out, source)
    return json.loads((out / "source.json").read_text())


def extend(base: Path, chat: Path, out: Path) -> dict[str, Any]:
    items = [i for i in load(base) if i.kind != "chat"]
    with chat.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    items += [DevItem("chat", r["task_id"], r["prompt"]) for r in rows]
    source = json.loads((base / "source.json").read_text())
    source["chat"] = str(chat)
    save(items, out, source)
    return json.loads((out / "source.json").read_text())


FENCE_LINE = re.compile(r"(?m)^[ \t]*```")


def cut_before_first_fence(text: str) -> str | None:
    match = FENCE_LINE.search(text)
    return text[: match.start()] if match else None


def think_answers(set_path: Path, model: str, out: Path, cap: int, seed: int) -> int:
    import torch

    from chained_transformer.train import configure_allocator
    from evals.generation import GenSettings, generate_all, load_runner
    from evals.types import Problem

    configure_allocator()
    runner = load_runner(model, None, model, torch.bfloat16, "cuda", "lean")
    items = [i for i in load(set_path) if i.kind == "code"]
    problems = [Problem("dev-code", i.task_id, i.prompt) for i in items]
    settings = GenSettings(
        max_new_tokens=cap, seed=seed, batch_size=0, stop_loops=True, decode="graph"
    )
    gens, _ = generate_all(runner, problems, settings)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for g in gens:
            f.write(
                json.dumps({"task_id": g.task_id, "text": g.text, "finished": g.finished}) + "\n"
            )
    return len(gens)


def with_prefixes(base: Path, answers: Path, out: Path) -> dict[str, Any]:
    items = load(base)
    code = {i.task_id: i for i in items if i.kind == "code"}
    added = []
    for line in answers.read_text().splitlines():
        row = json.loads(line)
        prefix = cut_before_first_fence(row["text"]) if row.get("finished") else None
        if prefix is None or THINK_CLOSE not in prefix or row["task_id"] not in code:
            continue
        item = code[row["task_id"]]
        added.append(DevItem("prefixed", item.task_id, item.prompt, None, item.tests, prefix))
    source = json.loads((base / "source.json").read_text())
    source["prefixed"] = (
        f"code items with base thinking cut before the first code fence, from {answers}"
    )
    save([i for i in items if i.kind != "prefixed"] + added, out, source)
    return json.loads((out / "source.json").read_text())


def rotation(items: Sequence[DevItem], parts: int, part: int) -> list[DevItem]:
    out: list[DevItem] = []
    for kind in KINDS:
        of_kind = [i for i in items if i.kind == kind]
        out += of_kind[part::parts]
    return out


def as_turn(text: str, thinking: bool) -> str:
    return text if thinking or THINK_CLOSE in text else EMPTY_THINKING + text


def solution_code(response: str, tests: Sequence[str]) -> str:
    from evals.humanevalplus import extract_code, fenced_blocks, is_python
    from evals.segments import after_thinking

    names = {m.group(1) for t in tests if (m := CALLED.match(t))}
    blocks = [b for info, b in fenced_blocks(after_thinking(response)) if is_python(info)]
    defining = [b for b in blocks if any(f"def {n}(" in b or f"class {n}" in b for n in names)]
    return defining[-1] if defining else extract_code(response).code


def code_job(response: str, tests: Sequence[str]) -> str:
    return solution_code(response, tests) + "\n\n" + "\n".join(tests) + "\n"


def score_code(
    items: Sequence[DevItem], responses: dict[str, str], settings: DevSettings
) -> list[bool]:
    from evals.sandbox import Job, run_many

    jobs = [
        Job(code_job(responses[i.task_id], i.tests), timeout_s=settings.test_timeout_s)
        for i in items
    ]
    return [r.ok for r in run_many(jobs, settings.workers)]


def score_math(
    items: Sequence[DevItem], responses: dict[str, str], workdir: Path, settings: DevSettings
) -> list[bool]:
    from evals.math500 import BENCHMARK
    from evals.types import Problem

    problems = [Problem("dev-math", i.task_id, i.prompt, {"answer": i.answer}) for i in items]
    scores = BENCHMARK.score(problems, responses, workdir, settings.workers)
    return [s.passed for s in scores]


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def writing_stats(texts: Sequence[str]) -> dict[str, Any]:
    words = sum(len(t.split()) for t in texts) or 1
    lines = [ln for t in texts for ln in t.splitlines() if ln.strip()]
    return {
        "mean_words": round(words / max(1, len(texts)), 1),
        "bold_per_1k_words": round(1000 * sum(len(BOLD.findall(t)) for t in texts) / words, 2),
        "em_dash_per_1k_words": round(1000 * sum(t.count("\u2014") for t in texts) / words, 2),
        "header_rate": _mean([float(bool(HEADER.search(t))) for t in texts]),
        "bullet_line_share": _mean([float(bool(BULLET.match(ln))) for ln in lines]),
        "stock_opener_rate": _mean(
            [float(t.strip().lower().startswith(STOCK_OPENERS)) for t in texts]
        ),
    }


@torch.no_grad()
def run(
    model: Qwen3ForCausalLM,
    routing: Routing | None,
    tokenizer: PreTrainedTokenizerBase,
    items: Sequence[DevItem],
    workdir: Path,
    settings: DevSettings | None = None,
) -> dict[str, Any]:
    from evals.generation import GenSettings, Runner, generate_all
    from evals.types import Problem

    cfg = settings or DevSettings()
    was_training = model.training
    model.eval()
    tokenizer.padding_side = "left"
    runner = Runner([model], routing, tokenizer)
    on_gpu = next(model.parameters()).device.type == "cuda"
    decode = cfg.decode if cfg.decode != "auto" else ("graph" if on_gpu else "hf")
    out: dict[str, Any] = {}
    try:
        for kind, thinking, cap in (
            ("math", False, cfg.answer_tokens),
            ("code", False, cfg.answer_tokens),
            ("think", True, cfg.think_tokens),
            ("chat", False, cfg.answer_tokens),
            ("prefixed", True, cfg.answer_tokens),
        ):
            chosen = [i for i in items if i.kind == kind]
            if not chosen:
                continue
            problems = [
                Problem(
                    f"dev-{kind}", i.task_id, i.prompt, {"prefix": i.prefix} if i.prefix else {}
                )
                for i in chosen
            ]
            gen = GenSettings(
                max_new_tokens=cap,
                do_sample=False,
                batch_size=cfg.batch_size,
                enable_thinking=thinking,
                decode=decode,
            )
            gens, perf = generate_all(runner, problems, gen)
            by_id = {g.task_id: g for g in gens}
            ordered = [by_id[i.task_id] for i in chosen]
            prefix = {i.task_id: i.prefix for i in chosen}
            responses = {g.task_id: as_turn(prefix[g.task_id] + g.text, thinking) for g in ordered}
            stats: dict[str, Any] = {
                "n": len(chosen),
                "mean_tokens": _mean([g.new_tokens for g in ordered]),
                "capped": sum(not g.finished for g in ordered),
                "seconds": perf["seconds"],
            }
            passed: list[bool] = []
            if kind == "math":
                passed = score_math(chosen, responses, workdir, cfg)
                stats["accuracy"] = _mean([float(p) for p in passed])
                stats["code_fence_rate"] = _mean([float(FENCE in g.text) for g in ordered])
            elif kind in ("code", "prefixed"):
                passed = score_code(chosen, responses, cfg)
                stats["pass_rate"] = _mean([float(p) for p in passed])
                if kind == "prefixed":
                    opens = [float(g.text.lstrip().startswith(FENCE)) for g in ordered]
                    stats["fence_entry"] = _mean(opens)
            elif kind == "chat":
                stats.update(writing_stats([g.text for g in ordered]))
                if cfg.phrases:
                    from tools.phrase_profile import phrase_rate

                    texts = [g.text for g in ordered]
                    stats["profile_phrases_per_1k_words"] = phrase_rate(texts, cfg.phrases)
            else:
                think = [g.tokens_by_mode.get("think", 0) for g in ordered]
                stats["think_rate"] = _mean([float(t >= cfg.think_min) for t in think])
                stats["median_think_tokens"] = statistics.median(think)
            out[kind] = stats
            workdir.mkdir(parents=True, exist_ok=True)
            with (workdir / f"{kind}.jsonl").open("w") as f:
                for i, g in enumerate(ordered):
                    row = {"task_id": g.task_id, "text": g.text, "tokens": g.new_tokens}
                    if passed:
                        row["passed"] = passed[i]
                    f.write(json.dumps(row) + "\n")
    finally:
        model.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the dev-check set used during training")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--math", type=int, default=50)
    b.add_argument("--code", type=int, default=50)
    b.add_argument("--think", type=int, default=16)
    b.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("extend", help="add chat prompts to an existing set")
    e.add_argument("--base", type=Path, required=True)
    e.add_argument("--chat", type=Path, required=True, help="jsonl with task_id and prompt")
    e.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("think-answers", help="the model's thinking answers to the code items")
    a.add_argument("--set", type=Path, required=True)
    a.add_argument("--model", default="Qwen/Qwen3-4B")
    a.add_argument("--cap", type=int, default=8192)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", type=Path, required=True)
    pf = sub.add_parser("prefix", help="add prefixed items: code after the model's own thinking")
    pf.add_argument("--base", type=Path, required=True)
    pf.add_argument("--answers", type=Path, required=True)
    pf.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        report = build(args.out, args.math, args.code, args.think, args.seed)
    elif args.cmd == "extend":
        report = extend(args.base, args.chat, args.out)
    elif args.cmd == "think-answers":
        report = {"answers": think_answers(args.set, args.model, args.out, args.cap, args.seed)}
    else:
        report = with_prefixes(args.base, args.answers, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
