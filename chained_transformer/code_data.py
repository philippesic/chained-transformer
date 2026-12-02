from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import Dataset
from huggingface_hub import hf_hub_download

from chained_transformer.data import FEATURES, SliceStats, labelled_rows
from chained_transformer.model import BASE_MODEL

DATASET = "nvidia/OpenCodeInstruct"
SHARDS = 50
EMPTY_THINK = "<think>\n\n</think>\n\n"
COLUMNS = ["input", "output", "domain", "average_test_score"]


def shard_path(index: int) -> str:
    return f"data/train-{index:05d}-of-{SHARDS:05d}.parquet"


def as_conversation(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "conversations": [
            {"from": "human", "value": row["input"]},
            {"from": "gpt", "value": EMPTY_THINK + row["output"]},
        ],
        "domain": row["domain"],
        "source": "opencodeinstruct",
    }


def passing_rows(
    files: Sequence[Path], limit: int, min_score: float, skip: int = 0
) -> Iterator[dict[str, Any]]:
    seen = 0
    kept = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=COLUMNS, batch_size=4096):
            for row in batch.to_pylist():
                if float(row["average_test_score"]) < min_score:
                    continue
                seen += 1
                if seen <= skip:
                    continue
                yield as_conversation(row)
                kept += 1
                if kept >= limit:
                    return


def build(
    shards: Sequence[int],
    rows: int,
    out: Path,
    min_score: float = 1.0,
    skip: int = 0,
    tokenizer_name: str = BASE_MODEL,
) -> dict[str, Any]:
    files = [Path(hf_hub_download(DATASET, shard_path(i), repo_type="dataset")) for i in shards]
    stats = SliceStats()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as cache:
        ds = Dataset.from_generator(
            labelled_rows,
            gen_kwargs={
                "rows": 0,
                "num_shards": 1,
                "tokenizer_name": tokenizer_name,
                "stats": stats,
                "source": lambda: passing_rows(files, rows, min_score, skip),
            },
            features=FEATURES,
            cache_dir=cache,
            keep_in_memory=False,
        )
        ds.save_to_disk(str(out))
    report = {
        **stats.report(rows, len(shards), tokenizer_name),
        "dataset": DATASET,
        "shards": [shard_path(i) for i in shards],
        "min_score": min_score,
        "skip": skip,
    }
    (out / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a labelled OpenCodeInstruct slice")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, nargs="+", default=[0])
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--skip", type=int, default=0, help="passing rows to skip first")
    parser.add_argument("--min-score", type=float, default=1.0)
    parser.add_argument("--tokenizer", default=BASE_MODEL)
    args = parser.parse_args(argv)
    report = build(args.shards, args.rows, args.out, args.min_score, args.skip, args.tokenizer)
    print(json.dumps(report, indent=2)[:4000])


if __name__ == "__main__":
    main()
