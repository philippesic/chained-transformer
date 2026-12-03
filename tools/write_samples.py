from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from chained_transformer.devcheck import writing_stats
from evals.generation import GenSettings, generate_all, load_runner
from evals.segments import after_thinking
from evals.types import Problem

NO_THINK = (0.7, 0.8, 20)
THINK = (0.6, 0.95, 20)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Sample answers to chat prompts with Qwen's recommended settings"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="jsonl with task_id, prompt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    problems = [Problem("chat", r["task_id"], r["prompt"]) for r in rows]
    runner = load_runner(args.model, None, None, getattr(torch, args.dtype), "cuda", "lean")
    temperature, top_p, top_k = THINK if args.thinking else NO_THINK
    settings = GenSettings(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        batch_size=args.batch_size,
        seed=args.seed,
        enable_thinking=args.thinking,
        decode="graph",
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    gens, perf = generate_all(runner, problems, settings)
    by_id = {g.task_id: g for g in gens}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    answers = []
    with args.out.open("w") as f:
        for p in problems:
            g = by_id[p.task_id]
            answer = after_thinking(g.text) if args.thinking else g.text
            answers.append(answer)
            row = {
                "task_id": p.task_id,
                "prompt": p.prompt,
                "answer": answer,
                "text": g.text,
                "finished": g.finished,
                "tokens": g.new_tokens,
                "tokens_by_mode": g.tokens_by_mode,
            }
            f.write(json.dumps(row) + "\n")
    summary = {
        "model": args.model,
        "thinking": args.thinking,
        "settings": {"temperature": temperature, "top_p": top_p, "top_k": top_k},
        "max_new_tokens": args.max_new_tokens,
        "finished": sum(g.finished for g in gens),
        "n": len(gens),
        "stats": writing_stats(answers),
        "seconds": perf["seconds"],
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
