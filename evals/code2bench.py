from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.humanevalplus import extract_code
from evals.sandbox import MIB, parallel_map, run_python
from evals.types import Loaded, Problem, Score

NAME = "code2bench"
REPO = "https://github.com/Code2Bench/Code2Bench.git"
COMMIT = "92fbd3da2eec702184170268fe7cb92fbaab28ec"
SUITES = {"sc": "Python", "wsc": "weakly"}
EXPECTED = {"sc": 217, "wsc": 194}
CACHE = Path.home() / ".cache" / "chained-transformer" / "code2bench"
MANIFEST = Path(__file__).resolve().parent / "data" / "code2bench-2509-manifest.json"
RUNTIME = (
    "hypothesis==6.170.28",
    "numpy==2.4.6",
    "scipy==1.17.1",
    "pandas==3.1.2",
    "scikit-learn==1.9.1",
    "python-dateutil==4.0.0",
    "regex==2026.12.2",
    "pytest==9.2.0",
)
INSTRUCTION = (
    "Write the complete function, with any imports it needs, in a Python markdown code block."
)
SUMMARY_RE = re.compile(r"---DIAGNOSTIC_SUMMARY_START---\n(.*)\n---DIAGNOSTIC_SUMMARY_END---", re.S)
TESTED_RE = re.compile(r"^from tested import (\w+) as func\d", re.M)
FREEZE_TIMEOUT_S = 600.0


def source_root(cache: Path = CACHE) -> Path:
    root = cache / COMMIT
    if not (root / "code2bench-2509").is_dir():
        tmp = cache / f"{COMMIT}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", REPO, str(tmp)], check=True)
        subprocess.run(["git", "-C", str(tmp), "checkout", "-q", COMMIT], check=True)
        tmp.rename(root)
    return root / "code2bench-2509"


def runtime_python(cache: Path = CACHE) -> Path:
    key = hashlib.sha256("\n".join(RUNTIME).encode()).hexdigest()[:12]
    venv = cache / f"venv-{key}"
    python = venv / "bin" / "python"
    if not python.exists():
        subprocess.run(["uv", "venv", "-q", "--python", "3.11", str(venv)], check=True)
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", str(python), *RUNTIME], check=True
        )
    return python


def task_dirs(root: Path) -> dict[str, Path]:
    out = {}
    for suite, folder in SUITES.items():
        dirs = sorted(
            (d for d in (root / folder).iterdir() if d.name.isdigit()), key=lambda d: int(d.name)
        )
        if len(dirs) != EXPECTED[suite]:
            raise ValueError(f"expected {EXPECTED[suite]} {suite} tasks, found {len(dirs)}")
        out.update({f"{suite}/{d.name}": d for d in dirs})
    return out


def frozen_path(task_id: str, cache: Path = CACHE) -> Path:
    return cache / "frozen" / COMMIT / task_id / "test_cases.json"


def case_count(data: bytes) -> int | None:
    try:
        cases = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return None
    return len(cases) if isinstance(cases, list) else None


def freeze_one(job: tuple[str, Path, Path]) -> dict[str, Any]:
    task_id, task_dir, python = job
    out = frozen_path(task_id)
    if out.exists():
        data = out.read_bytes()
        count = case_count(data)
        if count is not None:
            return {
                "task_id": task_id,
                "status": "frozen",
                "cases": count,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    with tempfile.TemporaryDirectory(prefix="c2b-freeze-") as tmp:
        work = Path(tmp)
        shutil.copy(task_dir / "testcase_generator.py", work / "testcase_generator.py")
        cmd = [
            str(python),
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--hypothesis-seed=0",
            "testcase_generator.py",
        ]
        try:
            proc = subprocess.run(
                cmd, cwd=work, capture_output=True, text=True, timeout=FREEZE_TIMEOUT_S
            )
            status = f"exit {proc.returncode}"
        except subprocess.TimeoutExpired:
            status = "timeout"
        cases_file = work / "test_cases" / "test_cases.json"
        data = cases_file.read_bytes() if cases_file.exists() else b""
        count = case_count(data) if data else None
        if count is None:
            return {
                "task_id": task_id,
                "status": f"{status}, no readable cases",
                "cases": 0,
                "sha256": None,
            }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return {
        "task_id": task_id,
        "status": status,
        "cases": count,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def freeze(workers: int) -> dict[str, Any]:
    root = source_root()
    python = runtime_python()
    jobs = [(tid, d, python) for tid, d in task_dirs(root).items()]
    rows = parallel_map(freeze_one, jobs, workers)
    return {"commit": COMMIT, "runtime": list(RUNTIME), "tasks": {r["task_id"]: r for r in rows}}


def manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text())


def frozen_cases(task_id: str, expected_sha: str) -> bytes:
    data = frozen_path(task_id).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"frozen test cases for {task_id} do not match the manifest")
    return data


def import_lines(code: str) -> str:
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    nodes = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)]
    return "\n".join(ast.unparse(n) for n in nodes)


def harness(files: Mapping[str, str], entry_point: str, stored_outputs: bool) -> str:
    return "\n".join(
        [
            "import functools, json, os, sys, runpy",
            "sys.path.insert(0, os.getcwd())",
            "os.makedirs('test_cases', exist_ok=True)",
            f"files = {dict(files)!r}",
            "for name, text in files.items():",
            "    with open(name, 'w', encoding='utf-8') as f:",
            "        f.write(text)",
            "def as_stored(value):",
            "    try:",
            "        return json.loads(json.dumps(value))",
            "    except (TypeError, ValueError):",
            "        return value",
            f"if {stored_outputs!r}:",
            "  try:",
            "    import tested",
            f"    original = getattr(tested, {entry_point!r})",
            "    @functools.wraps(original)",
            "    def stored(*args, **kwargs):",
            "        return as_stored(original(*args, **kwargs))",
            f"    setattr(tested, {entry_point!r}, stored)",
            "  except Exception:",
            "    pass",
            "runpy.run_path('runner.py', run_name='__main__')",
        ]
    )


def run_task(job: tuple[Problem, str, Path, float]) -> dict[str, Any]:
    problem, code, python, timeout_s = job
    task_dir = Path(problem.meta["dir"])
    cases = frozen_cases(problem.task_id, problem.meta["cases_sha256"]).decode("utf-8")
    suite = str(problem.meta["suite"])
    runner = (task_dir / "runner.py").read_text()
    if suite == "wsc":
        runner = import_lines((task_dir / "groundtruth.py").read_text()) + "\n" + runner
    files = {
        "tested.py": code,
        "helper.py": (task_dir / "helper.py").read_text(),
        "runner.py": runner,
        "test_cases/test_cases.json": cases,
    }
    result = run_python(
        harness(files, str(problem.meta["entry_point"]), suite == "sc"),
        timeout_s=timeout_s,
        memory_mb=4096,
        python=python,
        output_limit=64 * MIB,
    )
    match = SUMMARY_RE.search(result.stdout)
    summary = json.loads(match.group(1)) if match else None
    passed = (
        summary is not None
        and summary["total"] > 0
        and summary["failed"] == 0
        and summary["passed"] == summary["total"]
        and summary.get("execution_error") is None
    )
    return {
        "passed": passed,
        "status": result.status,
        "cases_passed": summary["passed"] if summary else None,
        "cases_total": summary["total"] if summary else None,
        "execution_error": (summary or {}).get("execution_error"),
        "stderr_tail": result.stderr[-500:] if not passed else "",
    }


class Code2Bench:
    name: str = NAME
    timeout_s: float = 60.0

    def load(self, limit: int | None, source: str | None) -> Loaded:
        if source is not None:
            raise ValueError(f"{NAME} has one source, not {source!r}")
        root = source_root()
        frozen = manifest()
        if frozen["commit"] != COMMIT:
            raise ValueError("the manifest was frozen from another Code2Bench commit")
        tasks = task_dirs(root)
        usable = [tid for tid in tasks if frozen["tasks"].get(tid, {}).get("usable")]
        picked = usable if limit is None else usable[:limit]
        problems = []
        for tid in picked:
            d = tasks[tid]
            match = TESTED_RE.search((d / "runner.py").read_text())
            if match is None:
                raise ValueError(f"{tid} runner does not import a tested function")
            instruction = (d / "instruction.txt").read_text().strip()
            problems.append(
                Problem(
                    benchmark=NAME,
                    task_id=tid,
                    prompt=f"{instruction}\n\n{INSTRUCTION}",
                    meta={
                        "dir": str(d),
                        "entry_point": match.group(1),
                        "suite": tid.split("/")[0],
                        "cases_sha256": frozen["tasks"][tid]["sha256"],
                    },
                )
            )
        info = {
            "benchmark": NAME,
            "repo": REPO,
            "commit": COMMIT,
            "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            "count": len(tasks),
            "usable": len(usable),
            "loaded": len(picked),
        }
        return Loaded(problems=problems, source=info)

    def score(
        self,
        problems: Sequence[Problem],
        responses: Mapping[str, str],
        workdir: Path,
        workers: int,
    ) -> list[Score]:
        python = runtime_python()
        extracted = [
            extract_code(responses.get(p.task_id, ""), str(p.meta["entry_point"])) for p in problems
        ]
        jobs = [
            (p, e.code, python, self.timeout_s) for p, e in zip(problems, extracted, strict=True)
        ]
        results = parallel_map(run_task, jobs, workers)
        return [
            Score(
                task_id=p.task_id,
                passed=bool(r["passed"]),
                detail={
                    **r,
                    "suite": p.meta["suite"],
                    "block_found": e.block_found,
                    "think_closed": e.think_closed,
                    "missing_response": p.task_id not in responses,
                },
            )
            for p, e, r in zip(problems, extracted, results, strict=True)
        ]

    def reference_response(self, problem: Problem) -> str | None:
        code = (Path(problem.meta["dir"]) / "groundtruth.py").read_text().strip()
        return f"<think>\n</think>\n\n```python\n{code}\n```"


BENCHMARK = Code2Bench()


def stub_response(problem: Problem) -> str:
    code = f"def {problem.meta['entry_point']}(*args, **kwargs):\n    return None"
    return f"<think>\n</think>\n\n```python\n{code}\n```"


def qualify(report: dict[str, Any], workers: int) -> dict[str, Any]:
    root = source_root()
    tasks = task_dirs(root)
    candidates = {tid for tid, r in report["tasks"].items() if r["cases"] > 0}
    rows: dict[str, dict[str, Any]] = {
        tid: {**r, "usable": tid in candidates} for tid, r in report["tasks"].items()
    }
    probe: dict[str, Any] = {"commit": COMMIT, "tasks": rows}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(probe, indent=1) + "\n")
    problems = BENCHMARK.load(None, None).problems
    reference = {p.task_id: str(BENCHMARK.reference_response(p)) for p in problems}
    stubs = {p.task_id: stub_response(p) for p in problems}
    ref = {s.task_id: s for s in BENCHMARK.score(problems, reference, Path("."), workers)}
    stub = {s.task_id: s for s in BENCHMARK.score(problems, stubs, Path("."), workers)}
    for tid, row in rows.items():
        if tid in ref:
            row["reference_passed"] = ref[tid].passed
            row["stub_passed"] = stub[tid].passed
            row["usable"] = ref[tid].passed and not stub[tid].passed
    probe["runtime"] = report["runtime"]
    probe["usable"] = {
        suite: sum(r["usable"] for t, r in rows.items() if t.startswith(suite + "/"))
        for suite in SUITES
    }
    probe["task_count"] = len(tasks)
    MANIFEST.write_text(json.dumps(probe, indent=1) + "\n")
    return probe


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze Code2Bench-2509 test cases and keep tasks whose reference passes"
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    report = qualify(freeze(args.workers), args.workers)
    print(json.dumps({"usable": report["usable"], "task_count": report["task_count"]}))


if __name__ == "__main__":
    main()
