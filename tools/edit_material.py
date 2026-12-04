from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

PHRASING = (
    "Here is a question someone asked an AI assistant:\n\n<question>\n{source}\n</question>\n\n"
    "Rewrite it twice, keeping exactly the same underlying task.\n"
    "1. As a newcomer would ask it: someone with little background in the topic, who may not "
    "know the right terms and may describe what they see instead of naming the cause.\n"
    "2. As an expert would ask it: someone who knows the field well, uses precise terms and "
    "states their constraints.\n"
    "Each version must read like something a real person would type: first person, natural, at "
    "most 80 words, and it must not say that the asker is a newcomer or an expert.\n"
    "Also state in one sentence what each asker needs from a good answer.\n"
    "Reply with only a JSON object with the keys newcomer, expert, newcomer_needs, expert_needs."
)
KEYS = ("newcomer", "expert", "newcomer_needs", "expert_needs")
SAMPLING = {True: (0.6, 0.95), False: (0.7, 0.8)}
AUDIT_SHARE = 0.3


def parse_phrasings(text: str) -> dict[str, str] | None:
    from evals.segments import after_thinking

    if "</think>" not in text:
        return None
    answer = after_thinking(text)
    for match in re.finditer(r"\{.*?\}", answer, re.S):
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and all(
            isinstance(data.get(k), str) and data[k].strip() for k in KEYS
        ):
            return {k: data[k].strip() for k in KEYS}
    return None


def visible(text: str, thinking: bool) -> str:
    from evals.segments import after_thinking

    if thinking and "</think>" not in text:
        return ""
    return after_thinking(text).strip() if thinking else text.strip()


def generate(
    tasks: list[dict[str, Any]], model: str, seed: int, device: str, caps: list[int]
) -> list[dict[str, Any]]:
    import torch

    from chained_transformer.train import configure_allocator
    from evals.generation import GenSettings, generate_all, load_runner
    from evals.types import Problem

    on_gpu = device.startswith("cuda")
    if on_gpu:
        configure_allocator()
    dtype = torch.bfloat16 if on_gpu else torch.float32
    runner = load_runner(model, None, model, dtype, device, "lean" if on_gpu else "auto")

    def run(problems: list[Problem], thinking: bool, cap: int, samples: int = 1) -> dict[str, Any]:
        temperature, top_p = SAMPLING[thinking]
        settings = GenSettings(
            max_new_tokens=cap,
            temperature=temperature,
            top_p=top_p,
            top_k=20,
            batch_size=0,
            seed=seed,
            enable_thinking=thinking,
            stop_loops=True,
            decode="graph" if on_gpu else "hf",
        )
        expanded = [
            Problem(p.benchmark, f"{p.task_id}#s{k}", p.prompt)
            for k in range(samples)
            for p in problems
        ]
        gens, perf = generate_all(runner, expanded, settings)
        print(json.dumps({"thinking": thinking, "n": len(gens), **perf}), flush=True)
        return {g.task_id: g for g in gens}

    asks = [Problem("edit", t["id"], PHRASING.format(source=t["prompt"])) for t in tasks]
    phrased = run(asks, True, caps[0], samples=3)
    kept = []
    for t in tasks:
        tries = [phrased[f"{t['id']}#s{k}"] for k in range(3)]
        parsed = next((p for g in tries if g.finished and (p := parse_phrasings(g.text))), None)
        if parsed is None:
            print("no usable phrasing", t["id"], flush=True)
            continue
        kept.append({**t, **parsed, "phrasing_raw": [g.text for g in tries]})
    for i, t in enumerate(kept):
        t["thinking"] = i % 2 == 0
    answers: dict[str, Any] = {}
    for thinking, cap in ((True, caps[1]), (False, caps[2])):
        problems = [
            Problem("edit", f"{t['id']}|{who}", t[who])
            for t in kept
            if t["thinking"] is thinking
            for who in ("newcomer", "expert")
        ]
        answers.update(run(problems, thinking, cap))
    for t in kept:
        for who in ("newcomer", "expert"):
            g = answers[f"{t['id']}|{who}#s0"]
            t[f"{who}_answer_full"] = g.text
            t[f"{who}_answer"] = visible(g.text, t["thinking"])
            t[f"{who}_finished"] = g.finished
            t[f"{who}_tokens"] = g.new_tokens
    return kept


PAGE_FIELDS = (
    "id",
    "kind",
    "repository",
    "license",
    "prompt",
    "thinking",
    "newcomer",
    "expert",
    "newcomer_needs",
    "expert_needs",
    "newcomer_answer",
    "expert_answer",
)
TEMPLATE = Path(__file__).with_name("edit_page.html")


def build_page(material: Path, out: Path) -> int:
    rows = [json.loads(line) for line in material.read_text().splitlines() if line.strip()]
    data = [{k: r[k] for k in PAGE_FIELDS} for r in rows]
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    out.write_text(TEMPLATE.read_text().replace("/*MATERIAL*/", blob))
    return len(data)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Newcomer and expert phrasings of licence-clean tasks, answered by base Qwen3"
    )
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--general", type=int, nargs="+", default=[])
    parser.add_argument("--coding", type=int, nargs="+", default=[])
    parser.add_argument(
        "--page", type=Path, help="only build the edit page from OUT/material.jsonl"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--caps", type=int, nargs=3, default=[4096, 8192, 4096])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.page:
        print("edit page tasks:", build_page(args.out / "material.jsonl", args.page))
        return
    rows = [json.loads(line) for line in args.candidates.read_text().splitlines()]
    general = [r for r in rows if not r["coding"]]
    coding = [r for r in rows if r["coding"]]
    tasks = [{**general[i], "kind": "general"} for i in args.general]
    tasks += [{**coding[i], "kind": "coding"} for i in args.coding]
    kept = generate(tasks, args.model, args.seed, args.device, args.caps)
    ids = sorted(t["id"] for t in kept)
    audit = set(random.Random(args.seed).sample(ids, round(AUDIT_SHARE * len(ids))))
    for t in kept:
        t["audit"] = t["id"] in audit
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "material.jsonl").open("w") as f:
        for t in kept:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"edit material complete: {len(kept)} tasks, {len(audit)} held for audit", flush=True)


if __name__ == "__main__":
    main()
