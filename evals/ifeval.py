from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.segments import after_thinking, split
from evals.types import Loaded, Problem, Score

IFEVAL_DATASET = "google/IFEval"
IFBENCH_COMMIT = "36e538d6c7fd293a810c662db36f2e359f87855d"
GOOGLE_COMMIT = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
GOOGLE_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    f"{GOOGLE_COMMIT}/instruction_following_eval/"
)
GOOGLE_FILES = {
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
}
CACHE_ROOT = Path.home() / ".cache" / "chained-transformer" / "ifeval" / GOOGLE_COMMIT


def google_registry(cache_root: Path = CACHE_ROOT) -> dict[str, Any]:
    import sys
    import urllib.request

    package = cache_root / "instruction_following_eval"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").touch()
    for name, digest in GOOGLE_FILES.items():
        path = package / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            with urllib.request.urlopen(GOOGLE_URL + name, timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{name} at {GOOGLE_COMMIT} does not match its pinned sha256")
            path.write_bytes(data)
    if str(cache_root) not in sys.path:
        sys.path.insert(0, str(cache_root))
    from instruction_following_eval import instructions_registry

    return dict(instructions_registry.INSTRUCTION_DICT)


def registry(name: str) -> dict[str, Any]:
    if name == "ifeval":
        return google_registry()
    from ifbench import instructions_registry

    return dict(instructions_registry.INSTRUCTION_DICT)


def clean_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if v is not None}


def variants(response: str) -> list[str]:
    lines = response.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    plain = [response, first, last, both]
    return plain + [r.replace("*", "") for r in plain]


def check(
    instructions: Mapping[str, Any],
    prompt: str,
    instruction_ids: Sequence[str],
    kwargs: Sequence[Mapping[str, Any]],
    response: str,
) -> dict[str, list[bool]]:
    strict: list[bool] = []
    loose: list[bool] = []
    candidates = variants(response)
    for instruction_id, raw in zip(instruction_ids, kwargs, strict=True):
        checker = instructions[instruction_id](instruction_id)
        checker.build_description(**clean_kwargs(raw))
        args = checker.get_instruction_args()
        if args and "prompt" in args:
            checker.build_description(prompt=prompt)
        strict.append(bool(response.strip()) and bool(checker.check_following(response)))
        loose.append(any(c.strip() and checker.check_following(c) for c in candidates))
    return {"strict": strict, "loose": loose}


def rows_for(name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if name == "ifeval":
        from datasets import load_dataset

        rows = load_dataset(IFEVAL_DATASET, split="train")
        info = {
            "kind": "hf",
            "dataset": IFEVAL_DATASET,
            "verifier": f"google-research {GOOGLE_COMMIT}",
            "fingerprint": getattr(rows, "_fingerprint", None),
        }
        return [dict(r) for r in rows], info
    import ifbench

    path = Path(ifbench.data_path())
    info = {
        "kind": "ifbench",
        "commit": IFBENCH_COMMIT,
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()], info


class InstructionFollowing:
    item_timeout_s: float = 30.0

    def __init__(self, name: str, expected: int) -> None:
        self.name = name
        self.expected = expected

    def load(self, limit: int | None, source: str | None) -> Loaded:
        if source is not None:
            raise ValueError(f"{self.name} has one source, not {source!r}")
        rows, info = rows_for(self.name)
        if len(rows) != self.expected:
            raise ValueError(f"expected {self.expected} {self.name} prompts, got {len(rows)}")
        picked = rows if limit is None else rows[:limit]
        info.update(benchmark=self.name, count=len(rows), loaded=len(picked))
        problems = [
            Problem(
                benchmark=self.name,
                task_id=f"{self.name}/{r['key']}",
                prompt=str(r["prompt"]),
                meta={
                    "instruction_id_list": list(r["instruction_id_list"]),
                    "kwargs": [clean_kwargs(k) for k in r["kwargs"]],
                },
            )
            for r in picked
        ]
        return Loaded(problems=problems, source=info)

    def score(
        self,
        problems: Sequence[Problem],
        responses: Mapping[str, str],
        workdir: Path,
        workers: int,
    ) -> list[Score]:
        instructions = registry(self.name)
        scores = []
        for p in problems:
            text = responses.get(p.task_id, "")
            closed = split(text).think_closed
            answer = after_thinking(text).lstrip() if closed else ""
            result = check(
                instructions, p.prompt, p.meta["instruction_id_list"], p.meta["kwargs"], answer
            )
            detail = {
                "think_closed": closed,
                "instructions": p.meta["instruction_id_list"],
                "strict": result["strict"],
                "loose": result["loose"],
                "lenient_passed": all(result["loose"]),
                "missing_response": p.task_id not in responses,
            }
            scores.append(Score(task_id=p.task_id, passed=all(result["strict"]), detail=detail))
        return scores

    def reference_response(self, problem: Problem) -> str | None:
        return None


IFEVAL = InstructionFollowing("ifeval", 541)
IFBENCH = InstructionFollowing("ifbench", 300)
BENCHMARKS = {"ifeval": IFEVAL, "ifbench": IFBENCH}


def published_check(bench: InstructionFollowing, responses_path: Path) -> dict[str, Any]:
    by_prompt = {}
    for line in responses_path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            by_prompt[row["prompt"]] = row["response"]
    problems = bench.load(None, None).problems
    responses = {
        p.task_id: "<think>\n</think>\n\n" + by_prompt[p.prompt]
        for p in problems
        if p.prompt in by_prompt
    }
    scores = bench.score(problems, responses, Path("."), 1)
    scored = [s for s in scores if not s.detail["missing_response"]]
    n = len(scored)
    strict_inst = [x for s in scored for x in s.detail["strict"]]
    loose_inst = [x for s in scored for x in s.detail["loose"]]
    return {
        "benchmark": bench.name,
        "responses": str(responses_path),
        "matched": n,
        "prompt_strict": round(sum(s.passed for s in scored) / n, 4),
        "prompt_loose": round(sum(s.detail["lenient_passed"] for s in scored) / n, 4),
        "instruction_strict": round(sum(strict_inst) / len(strict_inst), 4),
        "instruction_loose": round(sum(loose_inst) / len(loose_inst), 4),
        "empty_response_passes": sum(s.passed for s in bench.score(problems, {}, Path("."), 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score published responses to check the instruction-following graders"
    )
    parser.add_argument("--benchmark", choices=list(BENCHMARKS), required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = published_check(BENCHMARKS[args.benchmark], args.responses)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
