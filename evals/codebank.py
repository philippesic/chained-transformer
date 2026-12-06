from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chained_transformer import code_bank as cb
from evals.sandbox import parallel_map
from evals.segments import after_thinking
from evals.types import Loaded, Problem, Score


class CodeBank:
    name = "codebank"

    def load(self, limit: int | None, source: str | None) -> Loaded:
        if source is None:
            raise SystemExit("codebank needs --source codebank=PATH (tools.code_bank eval-set)")
        path = Path(source)
        raw = path.read_bytes()
        problems = [
            Problem(self.name, r["task_id"], r["prompt"], r["meta"])
            for r in map(json.loads, raw.decode().splitlines())
        ]
        if limit is not None:
            problems = problems[:limit]
        return Loaded(problems, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})

    def score(
        self,
        problems: Sequence[Problem],
        responses: Mapping[str, str],
        workdir: Path,
        workers: int,
    ) -> list[Score]:
        from evals.code2bench import runtime_python

        python = runtime_python()

        def one(problem: Problem) -> Score:
            return score_one(problem, responses.get(problem.task_id), python)

        return parallel_map(one, problems, workers)

    def reference_response(self, problem: Problem) -> str | None:
        return f"```python\n{problem.meta['reference']}\n```"


def score_one(problem: Problem, response: str | None, python: Path | None) -> Score:
    meta = problem.meta
    detail: dict[str, Any] = {"form": meta["form"], "source": meta["source"]}
    if response is None:
        return Score(problem.task_id, False, {**detail, "error": "missing response"})
    code = cb.pick_code(after_thinking(response), meta["names"][0])
    detail["code_found"] = code is not None
    if code is None:
        return Score(problem.task_id, False, detail)
    tests = meta["accept"] + meta["verify"]
    res = cb.run_function_tests(
        code, tests, meta["names"], alias=meta["form"] == "prose_unnamed", python=python
    )
    accept = all(res[: len(meta["accept"])])
    detail["accept"] = accept
    detail["verify"] = all(res[len(meta["accept"]) :])
    return Score(problem.task_id, accept and detail["verify"], detail)


BENCHMARK = CodeBank()
