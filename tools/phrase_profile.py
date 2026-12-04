from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

WORD = re.compile(r"[a-z']+")


def words_of(text: str) -> list[str]:
    return WORD.findall(text.lower().replace("\u2019", "'"))


def phrases(text: str, sizes: Sequence[int]) -> Iterable[str]:
    words = words_of(text)
    for n in sizes:
        for i in range(len(words) - n + 1):
            yield " ".join(words[i : i + n])


def counts(texts: Iterable[str], sizes: Sequence[int]) -> tuple[Counter[str], int]:
    table: Counter[str] = Counter()
    total = 0
    for t in texts:
        total += len(words_of(t))
        table.update(phrases(t, sizes))
    return table, total


def doc_freq(texts: Iterable[str], sizes: Sequence[int]) -> Counter[str]:
    table: Counter[str] = Counter()
    for t in texts:
        table.update(set(phrases(t, sizes)))
    return table


def overused(
    model_texts: Sequence[str],
    human_texts: Sequence[str],
    sizes: Sequence[int] = (1, 2, 3),
    min_count: int = 8,
    min_ratio: float = 5.0,
    min_doc_share: float = 0.1,
    top: int = 200,
) -> list[dict[str, Any]]:
    model, model_words = counts(model_texts, sizes)
    human, human_words = counts(human_texts, sizes)
    docs = doc_freq(model_texts, sizes)
    min_docs = max(2, int(min_doc_share * len(model_texts)))
    rows: list[dict[str, Any]] = []
    for phrase, c in model.items():
        if c < min_count or docs[phrase] < min_docs:
            continue
        model_rate = c / model_words
        human_rate = (human[phrase] + 0.5) / human_words
        ratio = model_rate / human_rate
        if ratio >= min_ratio:
            rows.append(
                {
                    "phrase": phrase,
                    "model_per_1k": round(1000 * model_rate, 3),
                    "human_per_1k": round(1000 * human[phrase] / human_words, 4),
                    "ratio": round(ratio, 1),
                    "model_count": c,
                    "model_answers": docs[phrase],
                    "human_count": human[phrase],
                }
            )
    rows.sort(key=lambda r: (-r["ratio"], -r["model_count"]))
    kept: list[dict[str, Any]] = []
    for r in rows:
        if any(r["phrase"] in k["phrase"].split(" ") or r["phrase"] in k["phrase"] for k in kept):
            continue
        kept.append(r)
        if len(kept) == top:
            break
    return kept


def phrase_rate(texts: Sequence[str], profile: Sequence[str]) -> float:
    wanted = set(profile)
    sizes = sorted({len(p.split()) for p in wanted}) or [1]
    words = sum(len(words_of(t)) for t in texts) or 1
    hits = sum(1 for t in texts for p in phrases(t, sizes) if p in wanted)
    return round(1000 * hits / words, 2)


def read_answers(path: Path, field: str) -> list[str]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    out = []
    for r in rows:
        text = str(r.get(field) or "")
        if "<think>" in str(r.get("text", "")) and "</think>" not in str(r.get("text", "")):
            continue
        if text.strip():
            out.append(text)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phrases a model uses far more often than human writing does"
    )
    parser.add_argument("--model", type=Path, nargs="+", required=True, help="jsonl with answers")
    parser.add_argument("--model-field", default="answer")
    parser.add_argument("--human", type=Path, nargs="+", required=True, help="jsonl with answers")
    parser.add_argument("--human-field", default="answer")
    parser.add_argument("--min-count", type=int, default=8)
    parser.add_argument("--min-ratio", type=float, default=5.0)
    parser.add_argument("--min-doc-share", type=float, default=0.1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model_texts = [t for p in args.model for t in read_answers(p, args.model_field)]
    human_texts = [t for p in args.human for t in read_answers(p, args.human_field)]
    rows = overused(
        model_texts,
        human_texts,
        min_count=args.min_count,
        min_ratio=args.min_ratio,
        min_doc_share=args.min_doc_share,
    )
    report = {
        "model_files": [str(p) for p in args.model],
        "human_files": [str(p) for p in args.human],
        "model_answers": len(model_texts),
        "human_answers": len(human_texts),
        "min_count": args.min_count,
        "min_ratio": args.min_ratio,
        "min_doc_share": args.min_doc_share,
        "phrases": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for r in rows[:40]:
        print(
            f"{r['ratio']:>8} {r['model_count']:>5} {r['model_answers']:>4} "
            f"{r['human_count']:>5}  {r['phrase']}"
        )


if __name__ == "__main__":
    main()
