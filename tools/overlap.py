from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from datasets import load_from_disk

from chained_transformer.model import BASE_MODEL, load_tokenizer

WORD = re.compile(r"\w+")


def ngrams(text: str, n: int) -> Iterator[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    for i in range(len(words) - n + 1):
        yield tuple(words[i : i + n])


def benchmark_texts(names: Iterable[str]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for name in names:
        if name == "humanevalplus":
            from evalplus.data import get_human_eval_plus

            out[name] = {
                tid: p["prompt"] + "\n" + p["canonical_solution"]
                for tid, p in get_human_eval_plus().items()
            }
        elif name == "math500":
            from datasets import load_dataset

            rows = load_dataset("HuggingFaceH4/MATH-500", split="test")
            out[name] = {str(r["unique_id"]): r["problem"] + "\n" + r["solution"] for r in rows}
        else:
            raise ValueError(f"unknown benchmark {name}")
    return out


def index(texts: dict[str, str], n: int) -> dict[tuple[str, ...], set[str]]:
    table: dict[tuple[str, ...], set[str]] = {}
    for tid, text in texts.items():
        for gram in ngrams(text, n):
            table.setdefault(gram, set()).add(tid)
    return table


def scan(
    data: Path, benchmarks: dict[str, dict[str, str]], n: int, limit: int | None
) -> dict[str, Any]:
    rows = load_from_disk(str(data))
    tokenizer = load_tokenizer(BASE_MODEL)
    tables = {name: index(texts, n) for name, texts in benchmarks.items()}
    hits: dict[str, dict[str, list[int]]] = {name: {} for name in benchmarks}
    total = len(rows) if limit is None else min(limit, len(rows))
    for i in range(total):
        text = str(tokenizer.decode(rows[i]["input_ids"], skip_special_tokens=True))
        grams = set(ngrams(text, n))
        for name, table in tables.items():
            for gram in grams:
                for tid in table.get(gram, ()):
                    hits[name].setdefault(tid, []).append(i)
    report: dict[str, Any] = {"data": str(data), "rows_scanned": total, "ngram": n}
    for name, found in hits.items():
        rows_hit = sorted({r for rs in found.values() for r in rs})
        report[name] = {
            "problems": len(benchmarks[name]),
            "problems_with_overlap": len(found),
            "rows_with_overlap": len(rows_hit),
            "examples": {tid: sorted(set(rs))[:5] for tid, rs in list(found.items())[:20]},
        }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Count training rows sharing a word n-gram with benchmark problems"
    )
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["humanevalplus", "math500"])
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    texts = benchmark_texts(args.benchmarks)
    reports = [scan(d, texts, args.ngram, args.limit) for d in args.data]
    args.out.write_text(json.dumps(reports, indent=2) + "\n")
    for r in reports:
        print(
            r["data"],
            {
                b: (r[b]["problems_with_overlap"], r[b]["rows_with_overlap"])
                for b in args.benchmarks
            },
        )


if __name__ == "__main__":
    main()
