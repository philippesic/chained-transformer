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
    from evals.run import BENCHMARKS

    out: dict[str, dict[str, str]] = {}
    for name in names:
        bench = BENCHMARKS[name]
        texts = {}
        for p in bench.load(None, None).problems:
            reference = bench.reference_response(p) or ""
            texts[p.task_id] = f"{p.prompt}\n{reference}"
        out[name] = texts
    return out


def index(
    texts: dict[str, str], n: int, max_share: float = 0.01
) -> dict[tuple[str, ...], set[str]]:
    table: dict[tuple[str, ...], set[str]] = {}
    for tid, text in texts.items():
        for gram in ngrams(text, n):
            table.setdefault(gram, set()).add(tid)
    limit = max(2, int(max_share * len(texts)))
    return {gram: ids for gram, ids in table.items() if len(ids) <= limit}


def scan(
    data: Path, benchmarks: dict[str, dict[str, str]], n: int, limit: int | None
) -> dict[str, Any]:
    rows = load_from_disk(str(data))
    tokenizer = load_tokenizer(BASE_MODEL)
    tables = {name: index(texts, n) for name, texts in benchmarks.items()}
    sizes = {
        name: {tid: max(1, len(set(ngrams(text, n)))) for tid, text in texts.items()}
        for name, texts in benchmarks.items()
    }
    hits: dict[str, dict[str, list[int]]] = {name: {} for name in benchmarks}
    coverage: dict[str, dict[str, float]] = {name: {} for name in benchmarks}
    total = len(rows) if limit is None else min(limit, len(rows))
    for i in range(total):
        text = str(tokenizer.decode(rows[i]["input_ids"], skip_special_tokens=True))
        grams = set(ngrams(text, n))
        for name, table in tables.items():
            shared: dict[str, int] = {}
            for gram in grams:
                for tid in table.get(gram, ()):
                    shared[tid] = shared.get(tid, 0) + 1
            for tid, count in shared.items():
                hits[name].setdefault(tid, []).append(i)
                share = count / sizes[name][tid]
                if share > coverage[name].get(tid, 0.0):
                    coverage[name][tid] = share
    report: dict[str, Any] = {"data": str(data), "rows_scanned": total, "ngram": n}
    for name, found in hits.items():
        rows_hit = sorted({r for rs in found.values() for r in rs})
        cov = coverage[name]
        report[name] = {
            "problems": len(benchmarks[name]),
            "problems_with_overlap": len(found),
            "rows_with_overlap": len(rows_hit),
            "problems_over_half_covered": sorted(t for t, c in cov.items() if c >= 0.5),
            "max_coverage": round(max(cov.values(), default=0.0), 3),
            "top_coverage": {
                t: round(c, 3) for t, c in sorted(cov.items(), key=lambda x: -x[1])[:5]
            },
            "examples": {tid: sorted(set(rs))[:5] for tid, rs in list(found.items())[:20]},
        }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Count training rows sharing a word n-gram with benchmark problems"
    )
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=[
            "humanevalplus",
            "mbppplus",
            "math500",
            "aime2026",
            "hmmt_feb2026",
            "ifeval",
            "ifbench",
            "livecodebench",
            "code2bench",
        ],
    )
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
                b: (
                    r[b]["problems_with_overlap"],
                    r[b]["rows_with_overlap"],
                    len(r[b]["problems_over_half_covered"]),
                    r[b]["max_coverage"],
                )
                for b in args.benchmarks
            },
        )


if __name__ == "__main__":
    main()
