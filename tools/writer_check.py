from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

BITDRAFT = Path("/home/philip/BitDraft")
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
CALL_ARGS = {"city": "Lyon"}


def cases() -> list[dict[str, Any]]:
    code = "Fix this:\n```python\ndef f(x):\n    return x +\n```\nIt raises SyntaxError. Why?"
    return [
        {"name": "user", "messages": [{"role": "user", "content": "What is a mutex?"}]},
        {
            "name": "system_user",
            "messages": [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "Explain recursion to a beginner."},
            ],
        },
        {"name": "code_unicode", "messages": [{"role": "user", "content": code + " — café ✓"}]},
        {
            "name": "follow_up",
            "messages": [
                {"role": "user", "content": "How do I reverse a list in Python?"},
                {"role": "assistant", "content": "Use `xs[::-1]` or `xs.reverse()`."},
                {"role": "user", "content": "Which one copies?"},
            ],
        },
        {
            "name": "follow_up_after_thinking",
            "messages": [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "<think>\nadd them\n</think>\n\n4"},
                {"role": "user", "content": "And times 3?"},
            ],
        },
        {
            "name": "tools",
            "tools": [TOOL],
            "messages": [{"role": "user", "content": "Weather in Lyon?"}],
        },
        {
            "name": "tool_result",
            "tools": [TOOL],
            "messages": [
                {"role": "user", "content": "Weather in Lyon?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": CALL_ARGS},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": '{"temp_c": 11}'},
            ],
        },
    ]


def as_oai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        m = dict(m)
        if "tool_calls" in m:
            m["tool_calls"] = [
                {
                    **c,
                    "function": {
                        **c["function"],
                        "arguments": json.dumps(c["function"]["arguments"]),
                    },
                }
                for c in m["tool_calls"]
            ]
        out.append(m)
    return out


def sorted_schemas(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **t,
            "function": {
                **t["function"],
                "parameters": json.loads(json.dumps(t["function"]["parameters"], sort_keys=True)),
            },
        }
        for t in tools
    ]


def first_difference(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def check_prompts(helper: Path, gguf: Path, hf_name: str, log: Path) -> dict[str, Any]:
    sys.path.insert(0, str(BITDRAFT))
    from bitdraft.numerical.prompting import Tokenizer
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(hf_name)
    native = Tokenizer(helper, gguf, log)
    rows = []
    try:
        for case in cases():
            for thinking in (True, False):
                tools: list[Any] = case.get("tools", [])
                text = native.render(as_oai(case["messages"]), tools, thinking=thinking)
                ids = list(native.tokenize(text))
                want_text = str(
                    hf.apply_chat_template(
                        case["messages"],
                        tools=tools or None,
                        add_generation_prompt=True,
                        enable_thinking=thinking,
                        tokenize=False,
                    )
                )
                want = list(hf(want_text, add_special_tokens=False).input_ids)
                sorted_text = str(
                    hf.apply_chat_template(
                        case["messages"],
                        tools=list(sorted_schemas(tools)) or None,
                        add_generation_prompt=True,
                        enable_thinking=thinking,
                        tokenize=False,
                    )
                )
                sorted_ids = list(hf(sorted_text, add_special_tokens=False).input_ids)
                at = first_difference(ids, want)
                rows.append(
                    {
                        "case": case["name"],
                        "thinking": thinking,
                        "text_equal": text == want_text,
                        "ids_equal": ids == want,
                        "ids_equal_with_sorted_schema": ids == sorted_ids,
                        "tokens": len(want),
                        "first_difference": at,
                        "native_near": text[max(0, len(text) - 60) :] if at is not None else None,
                        "hf_near": want_text[max(0, len(want_text) - 60) :]
                        if at is not None
                        else None,
                        "ends_with_empty_thinking": want_text.endswith("<think>\n\n</think>\n\n"),
                        "native_ends_with_empty_thinking": text.endswith("<think>\n\n</think>\n\n"),
                    }
                )
    finally:
        native.close()
    return {
        "helper": str(helper),
        "gguf": str(gguf),
        "hf_tokenizer": hf_name,
        "template_sha256": native.template_sha256,
        "all_ids_equal": all(r["ids_equal"] for r in rows),
        "all_ids_equal_with_sorted_schema": all(r["ids_equal_with_sorted_schema"] for r in rows),
        "note": "BitDraft's Tokenizer.render canonicalizes the request, sorting keys inside each "
        "tool's parameters schema; llama.cpp then renders tools in the standard order",
        "cases": rows,
    }


EOG = (151645, 151643)
SAMPLING = {True: (0.6, 0.95), False: (0.7, 0.8)}


def file_ref(path: Path) -> dict[str, Any]:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def build_bank(
    dev: Path,
    helper: Path,
    binary: Path,
    gguf: Path,
    out: Path,
    per_kind: int,
    caps: tuple[int, int],
) -> Path:
    sys.path.insert(0, str(BITDRAFT))
    from bitdraft.numerical.prompting import Tokenizer
    from bitdraft.records import identity

    items = [json.loads(line) for line in (dev / "items.jsonl").read_text().splitlines()]
    chosen = []
    for kind, thinking in (("code", True), ("math", True), ("chat", False), ("code", False)):
        chosen += [(i, thinking) for i in items if i["kind"] == kind][:per_kind]
    out.mkdir(parents=True, exist_ok=True)
    native = Tokenizer(helper, gguf, out / "bank-tokenizer.log")
    rows = []
    try:
        for n, (item, thinking) in enumerate(chosen):
            messages = [{"role": "user", "content": item["prompt"]}]
            tokens = native.tokenize(native.render(messages, [], thinking=thinking))
            temperature, top_p = SAMPLING[thinking]
            rows.append(
                {
                    "id": f"{item['task_id']}/{'think' if thinking else 'plain'}",
                    "role": "train",
                    "source": "dev-v2",
                    "group": item["task_id"],
                    "category": f"{item['kind']}-{'think' if thinking else 'plain'}",
                    "messages": messages,
                    "tools": [],
                    "thinking": thinking,
                    "token_sha256": identity({"tokens": list(tokens)}),
                    "template_sha256": native.template_sha256,
                    "input_tokens": len(tokens),
                    "output_cap": caps[0] if thinking else caps[1],
                    "sampling": {"temperature": temperature, "top_p": top_p, "seed": n},
                }
            )
    finally:
        native.close()
    bank = out / "bank.jsonl"
    bank.write_text("".join(json.dumps(r) + "\n" for r in rows))
    refs = {
        "binary": file_ref(binary),
        "tokenizer": file_ref(helper),
        "target": file_ref(gguf),
        "bank": file_ref(bank),
    }
    (out / "refs.json").write_text(json.dumps(refs, indent=1) + "\n")
    return bank


def write_spec(out: Path, concurrency: int, slot_context: int, server_context: int) -> Path:
    refs = json.loads((out / "refs.json").read_text())
    count = sum(1 for _ in (out / "bank.jsonl").open())
    spec = {
        "schema": "bank-writing-v1",
        **refs,
        "eog_ids": list(EOG),
        "role": "train",
        "first": 0,
        "count": count,
        "seed": 0,
        "concurrency": concurrency,
        "slot_context": slot_context,
        "shard_records": count,
        "decode_consistent": False,
        "unified_cache": True,
        "server_context": server_context,
    }
    path = out / f"spec-c{concurrency}.json"
    path.write_text(json.dumps(spec, indent=1) + "\n")
    return path


def analyze(run: Path, hf_name: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_name)
    result = json.loads((run / "result.json").read_text())
    rows = []
    for shard in sorted((run / "shards").glob("streams-*.json")):
        data = json.loads(shard.read_text())
        for r in data["records"]:
            stream = r["stream"]
            start = r["source_row"]["input_tokens"]
            answer = stream["tokens"][start:]
            text = str(tok.decode(answer))
            thinking = r["source_row"]["thinking"]
            rows.append(
                {
                    "id": r["id"],
                    "thinking": thinking,
                    "tokens": len(answer),
                    "stop": str(stream["origin"]["stop_type"]),
                    "eog_inside": any(t in EOG for t in answer),
                    "opens_think": text.lstrip().startswith("<think>"),
                    "has_think_tag": "<think>" in text or "</think>" in text,
                    "closes_think": "</think>" in text,
                }
            )
    by = {}
    for thinking in (True, False):
        part = [r for r in rows if r["thinking"] is thinking]
        if not part:
            continue
        by["thinking" if thinking else "plain"] = {
            "n": len(part),
            "eos_stops": sum(r["stop"] == "eos" for r in part),
            "cap_stops": sum(r["stop"] == "limit" for r in part),
            "eog_token_left_in_answer": sum(r["eog_inside"] for r in part),
            "opens_think": sum(r["opens_think"] for r in part),
            "any_think_tag": sum(r["has_think_tag"] for r in part),
            "closes_think": sum(r["closes_think"] for r in part),
            "mean_tokens": round(sum(r["tokens"] for r in part) / len(part), 1),
        }
    return {"run": str(run), "throughput": result["this_session"], "by_setting": by, "rows": rows}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Qualify BitDraft's llama.cpp answer writer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prompts", help="prompt token IDs against Hugging Face's template")
    pr.add_argument("--helper", type=Path, required=True)
    pr.add_argument("--gguf", type=Path, required=True)
    pr.add_argument("--hf", default="Qwen/Qwen3-4B")
    pr.add_argument("--out", type=Path, required=True)
    bk = sub.add_parser("bank", help="a small bank of dev prompts and writer specs")
    bk.add_argument("--dev", type=Path, required=True)
    bk.add_argument("--helper", type=Path, required=True)
    bk.add_argument("--binary", type=Path, required=True)
    bk.add_argument("--gguf", type=Path, required=True)
    bk.add_argument("--per-kind", type=int, default=16)
    bk.add_argument("--caps", type=int, nargs=2, default=[7168, 2048])
    bk.add_argument("--concurrency", type=int, nargs="+", default=[8, 16])
    bk.add_argument("--slot-context", type=int, default=8192)
    bk.add_argument("--server-context", type=int, default=40960)
    bk.add_argument("--out", type=Path, required=True)
    wr = sub.add_parser("write", help="run BitDraft's write_bank unchanged, then analyze")
    wr.add_argument("--spec", type=Path, required=True)
    wr.add_argument("--out", type=Path, required=True)
    wr.add_argument("--hf", default="Qwen/Qwen3-4B")
    args = parser.parse_args(argv)
    if args.cmd == "prompts":
        args.out.mkdir(parents=True, exist_ok=True)
        report = check_prompts(args.helper, args.gguf, args.hf, args.out / "tokenizer.log")
        text = json.dumps(report, indent=2, ensure_ascii=False)
        (args.out / "prompts.json").write_text(text + "\n")
        for r in report["cases"]:
            mode = "thinking" if r["thinking"] else "no-thinking"
            print(r["case"], mode, r["ids_equal"], r["ids_equal_with_sorted_schema"], r["tokens"])
        print("all_ids_equal", report["all_ids_equal"], report["all_ids_equal_with_sorted_schema"])
    elif args.cmd == "bank":
        build_bank(
            args.dev, args.helper, args.binary, args.gguf, args.out, args.per_kind, tuple(args.caps)
        )
        for c in args.concurrency:
            print(write_spec(args.out, c, args.slot_context, args.server_context))
    else:
        sys.path.insert(0, str(BITDRAFT))
        os.environ["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(BITDRAFT), os.environ.get("PYTHONPATH", "")) if p
        )
        from benchmarks.bank_writer import write_bank

        write_bank(args.spec, args.out)
        report = analyze(args.out, args.hf)
        (args.out / "analysis.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
        print("writer check complete")


if __name__ == "__main__":
    main()
