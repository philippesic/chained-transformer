from __future__ import annotations

import argparse
import ast
import html
import json
import random
import re
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download

from chained_transformer.code_data import EMPTY_THINK
from chained_transformer.data import FEATURES, SliceStats, labelled_rows
from chained_transformer.model import BASE_MODEL

DATASET = "HuggingFaceH4/stack-exchange-preferences"
TECHNICAL = (
    "softwareengineering.stackexchange.com",
    "unix.stackexchange.com",
    "superuser.com",
    "codereview.stackexchange.com",
    "askubuntu.com",
    "serverfault.com",
    "security.stackexchange.com",
    "dba.stackexchange.com",
)
GENERAL = (
    "writers.stackexchange.com",
    "workplace.stackexchange.com",
    "interpersonal.stackexchange.com",
    "english.stackexchange.com",
    "academia.stackexchange.com",
    "cooking.stackexchange.com",
    "travel.stackexchange.com",
    "parenting.stackexchange.com",
)
BLOCKS = {"p", "pre", "ul", "ol", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "hr"}


class Markdown(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.lists: list[list[int]] = []
        self.pre = False
        self.quote = 0
        self.images = 0

    def _break(self) -> None:
        self.out.append("\n\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "pre":
            self._break()
            self.out.append("```\n")
            self.pre = True
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("ul", "ol"):
            self.lists.append([0 if tag == "ol" else -1])
            self._break()
        elif tag == "li":
            depth = len(self.lists) - 1
            marker = "-"
            if self.lists and self.lists[-1][0] >= 0:
                self.lists[-1][0] += 1
                marker = f"{self.lists[-1][0]}."
            self.out.append("\n" + "  " * max(depth, 0) + marker + " ")
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._break()
            self.out.append("## ")
        elif tag == "blockquote":
            self.quote += 1
            self._break()
        elif tag == "br":
            self.out.append("\n")
        elif tag == "hr":
            self._break()
        elif tag == "img":
            self.images += 1
        elif tag == "p":
            self._break()

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre":
            if self.out and not self.out[-1].endswith("\n"):
                self.out.append("\n")
            self.out.append("```")
            self.pre = False
            self._break()
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("ul", "ol"):
            if self.lists:
                self.lists.pop()
            self._break()
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag == "blockquote":
            self.quote = max(0, self.quote - 1)
            self._break()
        elif tag in BLOCKS:
            self._break()

    def handle_data(self, data: str) -> None:
        if self.pre:
            self.out.append(data)
            return
        text = re.sub(r"\s+", " ", data)
        at_break = not self.out or self.out[-1].endswith("\n")
        if at_break and not text.strip():
            return
        if self.quote and self.out and self.out[-1].endswith("\n\n"):
            text = "> " + text.lstrip()
        self.out.append(text)

    def text(self) -> str:
        raw = "".join(self.out)
        lines = [ln.rstrip() for ln in raw.split("\n")]
        joined = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", joined).strip()


def to_markdown(source: str) -> tuple[str, int]:
    parser = Markdown()
    parser.feed(source)
    return html.unescape(parser.text()), parser.images


def code_share(markdown: str) -> float:
    fenced = sum(len(m) for m in re.findall(r"```.*?```", markdown, flags=re.S))
    return fenced / max(1, len(markdown))


@dataclass(frozen=True)
class Pair:
    site: str
    group: str
    url: str
    score: int
    question: str
    answer: str


@dataclass
class Rules:
    min_chars: int = 300
    max_chars: int = 2500
    max_question_chars: int = 2000
    max_code_share: float = 0.4
    top_fraction: float = 0.15
    extra: dict[str, Any] = field(default_factory=dict)


def site_files(site: str) -> list[str]:
    files = HfApi().list_repo_files(DATASET, repo_type="dataset")
    return sorted(f for f in files if f.startswith(f"data/{site}/"))


def best_pairs(site: str, group: str, rules: Rules) -> list[Pair]:
    path = hf_hub_download(DATASET, site_files(site)[0], repo_type="dataset")
    table = pq.read_table(path, columns=["question", "answers", "metadata"]).to_pylist()
    pairs = []
    for row in table:
        answers = row["answers"]
        if isinstance(answers, str):
            answers = ast.literal_eval(answers)
        if not answers:
            continue
        best = max(answers, key=lambda a: a["pm_score"])
        question, q_images = to_markdown(row["question"])
        answer, a_images = to_markdown(best["text"])
        if q_images or a_images or len(question) > rules.max_question_chars:
            continue
        if not rules.min_chars <= len(answer) <= rules.max_chars:
            continue
        if code_share(answer) > rules.max_code_share:
            continue
        meta = row["metadata"]
        url = (ast.literal_eval(meta) if isinstance(meta, str) else meta)[0]
        pairs.append(Pair(site, group, str(url), int(best["pm_score"]), question, answer))
    scores = sorted((p.score for p in pairs), reverse=True)
    cut = scores[max(0, int(rules.top_fraction * len(scores)) - 1)] if scores else 0
    return [p for p in pairs if p.score >= cut]


def as_conversation(pair: Pair) -> dict[str, Any]:
    return {
        "conversations": [
            {"from": "human", "value": pair.question},
            {"from": "gpt", "value": EMPTY_THINK + pair.answer},
        ],
        "domain": pair.group,
        "source": pair.site,
    }


def split_pairs(
    sites: Sequence[tuple[str, str]], per_site: int, held_per_site: int, seed: int, rules: Rules
) -> tuple[list[Pair], list[Pair], dict[str, Any]]:
    rng = random.Random(seed)
    train: list[Pair] = []
    held: list[Pair] = []
    report: dict[str, Any] = {}
    for site, group in sites:
        pool = best_pairs(site, group, rules)
        rng.shuffle(pool)
        held += pool[:held_per_site]
        train += pool[held_per_site : held_per_site + per_site]
        report[site] = {"pool": len(pool), "train": len(pool[held_per_site:][:per_site])}
    rng.shuffle(train)
    return train, held, report


def build(
    out: Path,
    per_site: int,
    held_per_site: int,
    seed: int = 0,
    tokenizer_name: str = BASE_MODEL,
) -> dict[str, Any]:
    rules = Rules()
    sites = [(s, "technical") for s in TECHNICAL] + [(s, "general") for s in GENERAL]
    train, held, per_site_report = split_pairs(sites, per_site, held_per_site, seed, rules)
    stats = SliceStats()
    out.mkdir(parents=True, exist_ok=True)

    def source() -> Iterator[dict[str, Any]]:
        return (as_conversation(p) for p in train)

    with tempfile.TemporaryDirectory(dir=out.parent) as cache:
        ds = Dataset.from_generator(
            labelled_rows,
            gen_kwargs={
                "rows": 0,
                "num_shards": 1,
                "tokenizer_name": tokenizer_name,
                "stats": stats,
                "source": source,
            },
            features=FEATURES,
            cache_dir=cache,
            keep_in_memory=False,
        )
        ds.save_to_disk(str(out / "train"))
    with (out / "heldout.jsonl").open("w") as f:
        for i, p in enumerate(held):
            row = {"task_id": f"se/{p.site}/{i}", "prompt": p.question, **p.__dict__}
            f.write(json.dumps(row) + "\n")
    with (out / "train_sources.jsonl").open("w") as f:
        for p in train:
            f.write(json.dumps({"site": p.site, "url": p.url, "score": p.score}) + "\n")
    report = {
        **stats.report(len(train), 1, tokenizer_name),
        "dataset": DATASET,
        "license": "CC BY-SA (StackExchange); attribution in train_sources.jsonl",
        "rules": rules.__dict__,
        "sites": per_site_report,
        "seed": seed,
        "held_out": len(held),
    }
    (out / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the human-written answer slice")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-site", type=int, default=800)
    parser.add_argument("--held-per-site", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    report = build(args.out, args.per_site, args.held_per_site, args.seed)
    print(json.dumps({k: report[k] for k in ("sites", "held_out", "rows")}, indent=2))


if __name__ == "__main__":
    main()
