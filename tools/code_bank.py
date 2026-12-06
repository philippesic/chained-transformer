from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from chained_transformer import code_bank as cb
from evals.sandbox import parallel_map

ROOT = Path("artifacts/code-bank")
BANK = {"problems": "problems.jsonl"}
EXERCISM_POOL = Path("artifacts/data-audit/option2/pool.jsonl")
EXERCISM_HELDOUT = Path("artifacts/exercism-check/eval.jsonl")
SELF_OSS = ("bigcode/self-oss-instruct-sc2-exec-filter-50k", "data/train-00000-of-00001.parquet")
OCI = ("nvidia/OpenCodeInstruct", "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d")
CONTESTS = ("deepmind/code_contests", "802411c3010cb00d1b05bad57ca77365a3c699d6")
SPLITS = (("dev", 20), ("heldout", 87), ("confirm", 154))
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "think": False}


def split_of(fam: str) -> str:
    bucket = int(hashlib.sha256(fam.encode()).hexdigest(), 16) % 10000
    for name, upper in SPLITS:
        if bucket < upper:
            return name
    return "train"


def contest_files(count: int) -> list[Path]:
    from huggingface_hub import list_repo_files

    names = sorted(
        f
        for f in list_repo_files(CONTESTS[0], repo_type="dataset", revision=CONTESTS[1])
        if f.startswith("data/train-")
    )
    return [
        Path(hf_hub_download(CONTESTS[0], f, repo_type="dataset", revision=CONTESTS[1]))
        for f in names[:count]
    ]


def collect(a: argparse.Namespace) -> None:
    held = {cb.family(n) for r in cb.jsonl(EXERCISM_HELDOUT) for n in r["names"][:1]}
    oci = [
        Path(
            hf_hub_download(
                OCI[0], f"data/train-{i:05d}-of-00050.parquet", repo_type="dataset", revision=OCI[1]
            )
        )
        for i in a.oci_shards
    ]
    sources = [
        cb.exercism(EXERCISM_POOL),
        cb.self_oss(Path(hf_hub_download(SELF_OSS[0], SELF_OSS[1], repo_type="dataset"))),
        cb.oci_generic(oci),
        cb.contests(contest_files(a.contest_shards)),
    ]
    entry, grams = cb.eval_surface()
    raw = [p for src in sources for p in src]
    kept, why = cb.clean(raw, entry, grams, held)
    capped = cb.cap_families(kept, a.family_share, a.seed)
    for p in capped:
        p["split"] = split_of(p["family"])
    capped.sort(key=lambda p: p["id"])
    cb.write_jsonl(ROOT / f"{a.name}.jsonl", capped)
    fam = Counter(p["family"] for p in capped)
    summary = {
        "raw": dict(Counter(p["source"] for p in raw)),
        "removed": dict(why),
        "after_clean": len(kept),
        "after_family_cap": len(capped),
        "by_source": dict(Counter(p["source"] for p in capped)),
        "by_split": dict(Counter(p["split"] for p in capped)),
        "families": len(fam),
        "largest_families": fam.most_common(8),
        "classes": sum(p.get("is_class", False) for p in capped),
        "with_imports": dict(
            Counter(i for p in capped for i in p.get("imports", [])).most_common(25)
        ),
    }
    (ROOT / f"collect-{a.name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def problems() -> dict[str, cb.Problem]:
    return {p["id"]: p for p in cb.jsonl(ROOT / BANK["problems"])}


def select(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    allp = problems()
    pool = [p for p in allp.values() if p["split"] == a.split]
    rng.shuffle(pool)
    want = {k: int(v) for k, v in (x.split("=") for x in a.per_source.split(","))}
    chosen: list[str] = []
    for base in a.include:
        chosen += (ROOT / "selections" / f"{base}.txt").read_text().split()
    have = Counter(allp[i]["source"] for i in chosen)
    taken = set(chosen)
    for base in a.exclude:
        taken |= set((ROOT / "selections" / f"{base}.txt").read_text().split())
    for p in pool:
        if p["id"] not in taken and have[p["source"]] < want.get(p["source"], 0):
            chosen.append(p["id"])
            taken.add(p["id"])
            have[p["source"]] += 1
    path = ROOT / "selections" / f"{a.name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chosen) + "\n")
    print(a.name, dict(have))


def selection(name: str) -> list[cb.Problem]:
    allp = problems()
    return [allp[i] for i in (ROOT / "selections" / f"{name}.txt").read_text().split()]


def tests_done() -> dict[str, str]:
    out = {}
    for path in sorted(ROOT.glob("tests-*.jsonl")):
        for r in cb.jsonl(path):
            out[r["id"]] = r["content"]
    return out


def tests_jobs(a: argparse.Namespace) -> None:
    done = tests_done()
    jobs = [
        cb.tests_job(p) for p in selection(a.sel) if p["kind"] == "function" and p["id"] not in done
    ]
    n = cb.write_jsonl(ROOT / f"jobs-tests-{a.sel}.jsonl", jobs)
    print("tests jobs", n)


def runtime() -> Path:
    from evals.code2bench import runtime_python

    return runtime_python()


def validate_one(p: cb.Problem, content: str | None, python: Path, seed: int) -> cb.Problem:
    if p["kind"] == "stdio":
        return dict(p, usable=True)
    tests = cb.parse_tests(content or "")
    ok = cb.run_function_tests(p["reference"], tests, p["names"], python=python)
    kept = [t for t, good in zip(tests, ok, strict=True) if good]
    out = dict(p, written=len(tests), validated=len(kept), usable=len(kept) >= 4)
    if not out["usable"]:
        return out
    simple = [t for t in kept if cb.doctest_example(t)]
    example = (simple or kept)[0]
    rest = [t for t in kept if t != example]
    out["example"] = example
    out["accept"] = rest[0::2]
    out["verify"] = rest[1::2]
    for mutant in cb.mutants(p["reference"], p["names"], seed):
        res = cb.run_function_tests(mutant, rest, p["names"], python=python)
        failing = [t for t, good in zip(rest, res, strict=True) if not good]
        if failing and len(failing) < len(rest):
            out["mutant"] = mutant
            out["mutant_fail"] = failing[0]
            break
    return out


def validate(a: argparse.Namespace) -> None:
    done = tests_done()
    python = runtime()
    sel = selection(a.sel)
    rows = parallel_map(
        lambda p: validate_one(p, done.get(p["id"]), python, a.seed), sel, a.workers
    )
    cb.write_jsonl(ROOT / f"validated-{a.sel}.jsonl", rows)
    fn = [r for r in rows if r["kind"] == "function"]
    by: dict[str, list[cb.Problem]] = defaultdict(list)
    for r in fn:
        by[r["source"]].append(r)
    summary = {
        src: {
            "problems": len(rs),
            "usable_rate": sum(r["usable"] for r in rs) / len(rs),
            "mean_validated": sum(r["validated"] for r in rs) / len(rs),
            "with_mutant": sum("mutant" in r for r in rs),
        }
        for src, rs in by.items()
    }
    (ROOT / f"validated-{a.sel}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def validated(sel: str) -> dict[str, cb.Problem]:
    return {r["id"]: r for r in cb.jsonl(ROOT / f"validated-{sel}.jsonl") if r["usable"]}


FORM_WEIGHTS = {
    "stub": 2.0,
    "assert_example": 2.0,
    "docstring": 2.0,
    "prose_named": 2.0,
    "prose_unnamed": 1.0,
    "bugfix": 1.0,
}


def weighted_sample(rng: random.Random, forms: list[str], k: int) -> list[str]:
    pool = list(forms)
    out: list[str] = []
    while pool and len(out) < k:
        pick = rng.choices(pool, weights=[FORM_WEIGHTS.get(f, 1.0) for f in pool])[0]
        out.append(pick)
        pool.remove(pick)
    return out


def eval_set(a: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    for p in validated(a.sel).values():
        if p["kind"] != "function" or p["split"] != a.split:
            continue
        forms = [*cb.FUNCTION_FORMS, "bugfix"]
        for form in forms:
            text = cb.render(p, form, random.Random(f"{p['id']}|{form}"))
            if text is None:
                continue
            meta = {k: p[k] for k in ("source", "names", "accept", "verify", "reference")}
            task_id = f"{p['id']}|{form}"
            rows.append({"task_id": task_id, "prompt": text, "meta": {**meta, "form": form}})
    rows.sort(key=lambda r: r["task_id"])
    n = cb.write_jsonl(ROOT / f"evalset-{a.split}.jsonl", rows)
    print("eval set", n, Counter(r["meta"]["form"] for r in rows))


def render_jobs(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    jobs = []
    for p in validated(a.sel).values():
        if p["kind"] == "stdio":
            if a.skip_stdio:
                continue
            forms = list(cb.STDIO_FORMS) if a.cpp else ["stdio_python"]
        else:
            forms = [f for f in cb.FUNCTION_FORMS if cb.render(p, f, random.Random(0))]
            if "mutant" in p:
                forms.append("bugfix")
            forms = weighted_sample(rng, forms, a.forms_per_problem)
        for form in forms:
            text = cb.render(p, form, rng)
            if text is None:
                continue
            jobs.append(
                {
                    "id": f"{p['id']}|{form}",
                    "messages": [{"role": "user", "content": text}],
                    "n": a.samples,
                    "max_tokens": a.max_tokens,
                    **SAMPLING,
                }
            )
    rng.shuffle(jobs)
    n = cb.write_jsonl(ROOT / f"jobs-{a.out}.jsonl", jobs)
    print("sample jobs", n, Counter(j["id"].split("|")[1] for j in jobs))


def score_one(p: cb.Problem, form: str, content: str, python: Path) -> dict[str, bool]:
    if p["kind"] == "stdio":
        lang = "cpp" if form == "stdio_cpp" else "python"
        found = cb.blocks(content, cb.CPP_TAGS if lang == "cpp" else cb.PY_TAGS)
        code = found[-1] if found else None
        acc = cb.run_stdio_tests(code, lang, p["accept"])
        ver = cb.run_stdio_tests(code, lang, p["verify"])
    else:
        code = cb.pick_code(content, p["names"][0])
        tests = p["accept"] + p["verify"]
        res = cb.run_function_tests(
            code, tests, p["names"], alias=form == "prose_unnamed", python=python
        )
        acc, ver = res[: len(p["accept"])], res[len(p["accept"]) :]
    return {"accept": all(acc), "verify": all(ver)}


def score(a: argparse.Namespace) -> None:
    probs = validated(a.sel)
    python = runtime()
    samples = cb.jsonl(Path(a.samples))
    work = [s for s in samples if s["id"].split("|")[0] in probs]

    def one(s: dict[str, Any]) -> dict[str, Any]:
        pid, form = s["id"].split("|")
        ok = s["finish"] == "stop"
        res = (
            score_one(probs[pid], form, s["content"], python)
            if ok
            else {"accept": False, "verify": False}
        )
        return {"id": s["id"], "k": s["k"], "tokens": s["tokens"], "finish": s["finish"], **res}

    rows = parallel_map(one, work, a.workers)
    cb.write_jsonl(ROOT / f"scored-{a.tag}.jsonl", rows)
    summary = summarize(rows, probs)
    (ROOT / f"scored-{a.tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def summarize(rows: list[dict[str, Any]], probs: dict[str, cb.Problem]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)

    def stats(keys: list[str]) -> dict[str, Any]:
        if not keys:
            return {}
        per = [groups[k] for k in keys]
        passes = [sum(x["accept"] for x in g) for g in per]
        n = [len(g) for g in per]
        acc = [x for g in per for x in g if x["accept"]]
        return {
            "prompts": len(keys),
            "pass@1": sum(p / m for p, m in zip(passes, n, strict=True)) / len(keys),
            "solved": sum(p > 0 for p in passes) / len(keys),
            "band_never_some_always": [
                sum(p == 0 for p in passes) / len(keys),
                sum(0 < p < m for p, m in zip(passes, n, strict=True)) / len(keys),
                sum(p == m for p, m in zip(passes, n, strict=True)) / len(keys),
            ],
            "verify_agreement": sum(x["verify"] for x in acc) / len(acc) if acc else None,
            "mean_tokens": sum(x["tokens"] for g in per for x in g) / sum(n),
            "length_cut": sum(x["finish"] == "length" for g in per for x in g) / sum(n),
        }

    keys = list(groups)
    out: dict[str, Any] = {"all": stats(keys)}
    out["by_form"] = {
        f: stats([k for k in keys if k.split("|")[1] == f])
        for f in sorted({k.split("|")[1] for k in keys})
    }
    out["by_source"] = {
        s: stats([k for k in keys if probs[k.split("|")[0]]["source"] == s])
        for s in sorted({probs[k.split("|")[0]]["source"] for k in keys})
    }
    out["classes"] = stats([k for k in keys if probs[k.split("|")[0]].get("is_class")])
    out["library"] = stats(
        [
            k
            for k in keys
            if set(probs[k.split("|")[0]].get("imports", []))
            & {"numpy", "pandas", "scipy", "sklearn", "dateutil", "regex"}
        ]
    )
    return out


def training_rows(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    prompts = {
        j["id"]: j["messages"][0]["content"] for j in cb.jsonl(ROOT / f"jobs-{a.jobs}.jsonl")
    }
    texts = {(s["id"], s["k"]): s["content"] for s in cb.jsonl(Path(a.samples))}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cb.jsonl(ROOT / f"scored-{a.tag}.jsonl"):
        groups[r["id"]].append(r)
    always: list[list[dict[str, Any]]] = []
    other: list[list[dict[str, Any]]] = []
    for key, g in groups.items():
        good = [r for r in g if r["accept"] and r["verify"]]
        if not good:
            continue
        seen: set[str] = set()
        picks: list[dict[str, Any]] = []
        for r in sorted(good, key=lambda r: r["k"]):
            text = texts[(r["id"], r["k"])].strip()
            if text not in seen:
                seen.add(text)
                picks.append({"id": key, "rank": len(picks), "user": prompts[key], "answer": text})
            if len(picks) >= a.per_problem:
                break
        (always if len(good) == len(g) else other).append(picks)
    rng.shuffle(always)
    keep_always = int(a.always_cap / (1 - a.always_cap) * len(other))
    chosen = other + always[:keep_always]
    rows = [p[0] for p in chosen] + [x for p in chosen for x in p[1:]]
    n = cb.write_jsonl(ROOT / f"rows-{a.out}.jsonl", rows)
    forms = Counter(r["id"].split("|")[1] for r in rows)
    print(
        "rows",
        n,
        "problems",
        len(chosen),
        "always kept",
        keep_always,
        "of",
        len(always),
        dict(forms),
    )


def build_slice(a: argparse.Namespace) -> None:
    import tempfile

    from datasets import Dataset

    from chained_transformer.code_data import CODE_FEATURES, EMPTY_THINK, code_rows
    from chained_transformer.data import SliceStats
    from chained_transformer.model import BASE_MODEL

    rows = cb.jsonl(ROOT / f"rows-{a.rows}.jsonl")[: a.n]
    random.Random(a.seed).shuffle(rows)

    def source() -> Any:
        for r in rows:
            yield {
                "conversations": [
                    {"from": "human", "value": r["user"]},
                    {"from": "gpt", "value": EMPTY_THINK + r["answer"]},
                ],
                "domain": r["id"].split("|")[1],
                "source": "code-bank-self",
                "extra": {"task_id": f"{r['id']}#{r['rank']}", "unit_tests": []},
            }

    out = ROOT / f"slice-{a.rows}"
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
        ds.save_to_disk(str(out))
    print("slice", out, len(ds), "assistant tokens", sum(ds["assistant_tokens"]))


def cli() -> None:
    ap = argparse.ArgumentParser(prog="tools.code_bank")
    ap.add_argument("--problems", default="problems.jsonl", help="bank file under the root")
    sub = ap.add_subparsers(required=True)
    c = sub.add_parser("collect")
    c.add_argument("--oci-shards", type=int, nargs="+", default=[0, 1, 2, 3, 48, 49])
    c.add_argument("--contest-shards", type=int, default=2)
    c.add_argument("--family-share", type=float, default=0.01)
    c.add_argument("--seed", type=int, default=20261206)
    c.add_argument("--name", default="problems")
    c.set_defaults(fn=collect)
    s = sub.add_parser("select")
    s.add_argument("--name", required=True)
    s.add_argument("--per-source", required=True)
    s.add_argument("--split", default="train")
    s.add_argument("--include", nargs="*", default=[])
    s.add_argument("--exclude", nargs="*", default=[])
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(fn=select)
    t = sub.add_parser("tests-jobs")
    t.add_argument("--sel", required=True)
    t.set_defaults(fn=tests_jobs)
    v = sub.add_parser("validate")
    v.add_argument("--sel", required=True)
    v.add_argument("--workers", type=int, default=14)
    v.add_argument("--seed", type=int, default=0)
    v.set_defaults(fn=validate)
    e = sub.add_parser("eval-set")
    e.add_argument("--sel", required=True)
    e.add_argument("--split", required=True)
    e.set_defaults(fn=eval_set)
    r = sub.add_parser("render")
    r.add_argument("--sel", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--forms-per-problem", type=int, default=2)
    r.add_argument("--samples", type=int, default=4)
    r.add_argument("--max-tokens", type=int, default=3000)
    r.add_argument("--cpp", action="store_true")
    r.add_argument("--skip-stdio", action="store_true")
    r.add_argument("--seed", type=int, default=2)
    r.set_defaults(fn=render_jobs)
    sc = sub.add_parser("score")
    sc.add_argument("--sel", required=True)
    sc.add_argument("--samples", required=True)
    sc.add_argument("--tag", required=True)
    sc.add_argument("--workers", type=int, default=14)
    sc.set_defaults(fn=score)
    tr = sub.add_parser("rows")
    tr.add_argument("--jobs", required=True)
    tr.add_argument("--samples", required=True)
    tr.add_argument("--tag", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--per-problem", type=int, default=2)
    tr.add_argument("--always-cap", type=float, default=0.25)
    tr.add_argument("--seed", type=int, default=3)
    tr.set_defaults(fn=training_rows)
    sl = sub.add_parser("slice")
    sl.add_argument("--rows", required=True)
    sl.add_argument("--n", type=int, default=None)
    sl.add_argument("--seed", type=int, default=5)
    sl.set_defaults(fn=build_slice)
    a = ap.parse_args()
    BANK["problems"] = a.problems
    a.fn(a)


if __name__ == "__main__":
    cli()
