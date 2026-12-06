from __future__ import annotations

import ast
import copy
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

Problem = dict[str, Any]

FENCE = re.compile(r"```([\w+-]*)[ \t]*\n(.*?)```", re.S)
PY_TAGS = {"", "python", "py", "python3", "py3"}
CPP_TAGS = {"cpp", "c++", "cc", "cxx"}
WORD = re.compile(r"\w+")
SELF_OSS_TESTS = re.compile(
    r"\n*Your code should pass the following (?:assertions?|test cases?):.*\Z", re.S
)
EXERCISM_TAIL = re.compile(r"\n*Complete `([\w./-]+)`:\s*```python\n(.*?)```\s*\Z", re.S)

TESTS_PROMPT = (
    "Below is a programming task with starter code. "
    "Write 8 unit tests for a correct solution.\n\n"
    "Rules:\n"
    "- Output one ```python code block with exactly 8 lines. Each line is one self-contained "
    "test: either a single `assert ...`, or setup statements joined by semicolons ending in "
    "`; assert ...`.\n"
    "- Use only the functions and classes named in the starter code, called as their signatures "
    "allow. Do not import anything except the standard library, and do not define helpers.\n"
    "- Choose small inputs whose expected results you can work out with certainty. Cover "
    "ordinary cases and the edge cases the task mentions.\n"
    "- Do not write the solution.\n\n"
    "Task:\n\n"
)

KEEP_DECORATORS = {"staticmethod", "classmethod", "property", "dataclass"}
FUNCTION_FORMS = ("stub", "assert_example", "docstring", "prose_named", "prose_unnamed")
STDIO_FORMS = ("stdio_python", "stdio_cpp")


def blocks(text: str, tags: set[str] = PY_TAGS) -> list[str]:
    text = text.split("</think>")[-1]
    return [body for tag, body in FENCE.findall(text) if tag.lower() in tags]


def top_names(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)]


def pick_code(text: str, name: str) -> str | None:
    found = blocks(text)
    for body in reversed(found):
        if re.search(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b", body, re.M):
            return body
    defining = [body for body in found if top_names(body)]
    return (defining or found)[-1] if found else None


def _hollow(node: ast.FunctionDef | ast.ClassDef) -> ast.stmt:
    node = copy.deepcopy(node)
    node.decorator_list = [
        d for d in node.decorator_list if isinstance(d, ast.Name) and d.id in KEEP_DECORATORS
    ]
    if isinstance(node, ast.FunctionDef):
        node.body = [ast.Pass()]
        return node
    body: list[ast.stmt] = []
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            body.append(_hollow(item))
        elif isinstance(item, ast.AnnAssign | ast.Assign):
            body.append(item)
    node.body = body or [ast.Pass()]
    return node


def stub_of(code: str, names: list[str]) -> str | None:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    keep = [
        _hollow(n)
        for n in tree.body
        if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names
    ]
    if not keep:
        return None
    return "\n\n\n".join(ast.unparse(ast.fix_missing_locations(n)) for n in keep) + "\n"


def signature(stub: str) -> str:
    return stub.strip().splitlines()[0].removeprefix("def ").rstrip(":")


def family(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def problem_id(source: str, key: str) -> str:
    return f"{source}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def function_problem(
    source: str, key: str, description: str, reference: str, names: list[str], licence: str
) -> Problem | None:
    if not names or names[0].startswith("_") or names[0] == "main":
        return None
    stub = stub_of(reference, names)
    if stub is None or "input(" in reference or "sys.stdin" in reference:
        return None
    imports = sorted(
        {
            (n.module or "").split(".")[0]
            if isinstance(n, ast.ImportFrom)
            else n.names[0].name.split(".")[0]
            for n in ast.walk(ast.parse(reference))
            if isinstance(n, ast.Import | ast.ImportFrom)
        }
    )
    return {
        "id": problem_id(source, key),
        "kind": "function",
        "source": source,
        "licence": licence,
        "family": family(names[0]),
        "description": description.strip(),
        "names": names,
        "stub": stub,
        "is_class": stub.lstrip().startswith("class "),
        "imports": [i for i in imports if i],
        "reference": reference,
    }


def exercism(pool: Path) -> Iterator[Problem]:
    for line in pool.open():
        row = json.loads(line)
        if row["source"] != "nemotron-cp2-exercism":
            continue
        m = EXERCISM_TAIL.search(row["user"])
        if not m:
            continue
        names = top_names(m.group(2))
        reference = pick_code(row["assistant"], names[0]) if names else None
        if reference is None:
            continue
        p = function_problem(
            "exercism",
            row["user"],
            row["user"][: m.start()],
            reference,
            names,
            "CC-BY-4.0 (nvidia/Nemotron-Competitive-Programming-v2); exercises MIT",
        )
        if p:
            p["module"] = m.group(1).removesuffix(".py")
            yield p


def self_oss(path: Path) -> Iterator[Problem]:
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["id", "instruction", "response"], batch_size=4096
    ):
        for row in batch.to_pylist():
            code_blocks = blocks(row["response"])
            if not code_blocks:
                continue
            reference = "\n\n".join(code_blocks)
            names = [n for n in top_names(reference) if f"`{n}" in row["instruction"]]
            names = names or top_names(reference)[-1:]
            description = SELF_OSS_TESTS.sub("", row["instruction"])
            p = function_problem(
                "self-oss",
                str(row["id"]),
                description,
                reference,
                names,
                "ODC-By (bigcode/self-oss-instruct-sc2-exec-filter-50k)",
            )
            if p:
                yield p


def oci_generic(paths: Iterable[Path]) -> Iterator[Problem]:
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["id", "input", "output", "domain", "average_test_score"], batch_size=4096
        ):
            for row in batch.to_pylist():
                if row["domain"] != "generic" or float(row["average_test_score"]) < 1.0:
                    continue
                code_blocks = blocks(row["output"])
                if not code_blocks:
                    continue
                reference = code_blocks[0]
                names = [n for n in top_names(reference) if f"`{n}" in row["input"]]
                names = names or top_names(reference)[:1]
                p = function_problem(
                    "oci-generic",
                    str(row["id"]),
                    row["input"],
                    reference,
                    names,
                    "CC-BY-4.0 (nvidia/OpenCodeInstruct)",
                )
                if p:
                    yield p


def contests(paths: Iterable[Path], max_tests: int = 12) -> Iterator[Problem]:
    cols = [
        "name",
        "description",
        "public_tests",
        "private_tests",
        "generated_tests",
        "difficulty",
        "time_limit",
        "input_file",
        "output_file",
    ]
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=cols, batch_size=256):
            for row in batch.to_pylist():
                if row["input_file"] or row["output_file"]:
                    continue
                hidden = [
                    {"input": i, "output": o}
                    for t in (row["private_tests"], row["generated_tests"])
                    for i, o in zip(t["input"], t["output"], strict=True)
                ]
                public = [
                    {"input": i, "output": o}
                    for i, o in zip(
                        row["public_tests"]["input"], row["public_tests"]["output"], strict=True
                    )
                ]
                hidden = [t for t in hidden if len(t["input"]) + len(t["output"]) < 20000]
                if len(hidden) < 3 or not public:
                    continue
                yield {
                    "id": problem_id("codecontests", row["name"]),
                    "kind": "stdio",
                    "source": "codecontests",
                    "licence": "CC-BY-4.0 (deepmind/code_contests)",
                    "family": family(row["name"]),
                    "description": row["description"].strip(),
                    "difficulty": int(row["difficulty"]),
                    "accept": hidden[:max_tests],
                    "verify": public[:max_tests],
                }


def eval_surface() -> tuple[set[str], set[tuple[str, ...]]]:
    from evals.run import BENCHMARKS

    names: set[str] = set()
    texts: list[str] = []
    for bench_name in ("humanevalplus", "mbppplus", "code2bench", "livecodebench"):
        bench = BENCHMARKS[bench_name]
        for p in bench.load(None, None).problems:
            entry = p.meta.get("entry_point")
            if entry:
                names.add(str(entry))
            texts.append(f"{p.prompt}\n{bench.reference_response(p) or ''}")
    grams: set[tuple[str, ...]] = set()
    for text in texts:
        grams.update(ngrams(text, 13))
    return names, grams


def ngrams(text: str, n: int) -> Iterator[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    for i in range(len(words) - n + 1):
        yield tuple(words[i : i + n])


def normalized(text: str) -> str:
    return " ".join(WORD.findall(text.lower()))


def clean(
    problems: Iterable[Problem],
    entry_names: set[str],
    grams: set[tuple[str, ...]],
    blocked_families: set[str],
) -> tuple[list[Problem], Counter[str]]:
    why: Counter[str] = Counter()
    seen: set[str] = set()
    out = []
    for p in problems:
        key = normalized(p["description"])
        if key in seen:
            why["duplicate description"] += 1
            continue
        seen.add(key)
        if p["kind"] == "function" and set(p["names"]) & entry_names:
            why["benchmark entry-point name"] += 1
            continue
        if p["family"] in blocked_families:
            why["held-out family"] += 1
            continue
        text = p["description"] + "\n" + p.get("reference", "")
        if any(g in grams for g in ngrams(text, 13)):
            why["13-gram overlap with an eval set"] += 1
            continue
        out.append(p)
    return out, why


def cap_families(problems: list[Problem], share: float, seed: int) -> list[Problem]:
    rng = random.Random(seed)
    rng.shuffle(problems)
    limit = max(1, int(share * len(problems)))
    counts: Counter[str] = Counter()
    out = []
    for p in problems:
        if counts[p["family"]] < limit:
            counts[p["family"]] += 1
            out.append(p)
    return out


def tests_job(p: Problem) -> dict[str, Any]:
    task = f"{p['description']}\n\n```python\n{p['stub']}```"
    return {
        "id": p["id"],
        "messages": [{"role": "user", "content": TESTS_PROMPT + task}],
        "n": 1,
        "max_tokens": 1500,
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": 20,
        "think": False,
    }


def parse_tests(text: str) -> list[str]:
    found = blocks(text)
    if not found:
        return []
    out = []
    for line in found[0].splitlines():
        line = line.strip()
        if not line or "assert" not in line or "random" in line:
            continue
        try:
            ast.parse(line)
        except SyntaxError:
            continue
        out.append(line)
    return out[:8]


DRIVER = r"""
import json, signal, sys, types
def _alarm(*_):
    raise TimeoutError
signal.signal(signal.SIGALRM, _alarm)
SOURCE, TESTS, NAMES, ALIAS = json.loads(sys.stdin.read())
module = types.ModuleType("solution")
sys.modules["solution"] = module
results = []
try:
    signal.alarm(10)
    exec(compile(SOURCE, "solution.py", "exec"), module.__dict__)
    signal.alarm(0)
    space = dict(module.__dict__)
    if ALIAS and not all(n in space for n in NAMES):
        public = [k for k, v in space.items() if callable(v) and not k.startswith("_")
                  and getattr(v, "__module__", None) == "solution"]
        if len(public) == 1:
            space[NAMES[0]] = space[public[0]]
    for test in TESTS:
        env = dict(space)
        try:
            signal.alarm(5)
            exec(test, env)
            signal.alarm(0)
            results.append(True)
        except BaseException:
            signal.alarm(0)
            results.append(False)
except BaseException:
    results = [False] * len(TESTS)
print("\n__RESULTS__" + json.dumps(results))
"""


def run_function_tests(
    code: str | None,
    tests: list[str],
    names: list[str],
    alias: bool = False,
    python: Path | None = None,
) -> list[bool]:
    from evals.sandbox import run_python

    if code is None or not tests:
        return [False] * len(tests)
    payload = json.dumps([code, tests, names, alias])
    res = run_python(DRIVER, payload, timeout_s=15 + 5 * len(tests), memory_mb=1024, python=python)
    marker = res.stdout.rfind("__RESULTS__")
    if marker < 0:
        return [False] * len(tests)
    try:
        got = json.loads(res.stdout[marker + len("__RESULTS__") :].strip())
    except json.JSONDecodeError:
        return [False] * len(tests)
    return [bool(x) for x in got] if len(got) == len(tests) else [False] * len(tests)


STDIO_DRIVER = r"""
import json, os, resource, subprocess, sys
SOURCE, LANG, TESTS, LIMIT = json.loads(sys.stdin.read())
def same(a, b):
    return a.split() == b.split()
if LANG == "cpp":
    open("main.cpp", "w").write(SOURCE)
    c = subprocess.run(["g++", "-O2", "-std=c++17", "-o", "main", "main.cpp"], capture_output=True)
    cmd = ["./main"] if c.returncode == 0 else None
else:
    open("prog.py", "w").write(SOURCE)
    cmd = [sys.executable, "-I", "prog.py"]
out = []
for t in TESTS:
    if cmd is None:
        out.append(False)
        continue
    try:
        r = subprocess.run(cmd, input=t["input"].encode(), capture_output=True, timeout=LIMIT)
        out.append(r.returncode == 0 and same(r.stdout.decode(errors="replace"), t["output"]))
    except subprocess.TimeoutExpired:
        out.append(False)
print("\n__RESULTS__" + json.dumps(out))
"""


def run_stdio_tests(
    code: str | None, lang: str, tests: list[dict[str, str]], limit_s: float = 4.0
) -> list[bool]:
    from evals.sandbox import run_python

    if code is None or not tests:
        return [False] * len(tests)
    payload = json.dumps([code, lang, tests, limit_s])
    res = run_python(
        STDIO_DRIVER,
        payload,
        timeout_s=60 + limit_s * len(tests),
        memory_mb=2048,
        output_limit=1 << 20,
    )
    marker = res.stdout.rfind("__RESULTS__")
    if marker < 0:
        return [False] * len(tests)
    got = json.loads(res.stdout[marker + len("__RESULTS__") :].strip())
    return [bool(x) for x in got]


class _Mutate(ast.NodeTransformer):
    SWAP: dict[type, type] = {
        ast.Lt: ast.LtE,
        ast.LtE: ast.Lt,
        ast.Gt: ast.GtE,
        ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
        ast.Add: ast.Sub,
        ast.Sub: ast.Add,
        ast.And: ast.Or,
        ast.Or: ast.And,
    }

    def __init__(self, target: int) -> None:
        self.target = target
        self.seen = 0

    def _hit(self) -> bool:
        self.seen += 1
        return self.seen - 1 == self.target

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if type(node.ops[0]) in self.SWAP and self._hit():
            node.ops[0] = self.SWAP[type(node.ops[0])]()
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in self.SWAP and self._hit():
            node.op = self.SWAP[type(node.op)]()
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in self.SWAP and self._hit():
            node.op = self.SWAP[type(node.op)]()
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if type(node.value) is int and node.value in (0, 1, 2) and self._hit():
            return ast.Constant(node.value + 1)
        return node


def mutants(code: str, names: list[str], seed: int, limit: int = 12) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    counter = _Mutate(-1)
    counter.visit(copy.deepcopy(tree))
    targets = list(range(counter.seen))
    random.Random(seed).shuffle(targets)
    out = []
    for target in targets[:limit]:
        mutated = _Mutate(target).visit(copy.deepcopy(tree))
        text = ast.unparse(ast.fix_missing_locations(mutated))
        if text != ast.unparse(tree) and all(n in top_names(text) for n in names[:1]):
            out.append(text)
    return out


def doctest_example(test: str) -> tuple[str, str] | None:
    try:
        node = ast.parse(test).body
    except SyntaxError:
        return None
    if len(node) != 1 or not isinstance(node[0], ast.Assert):
        return None
    cond = node[0].test
    if (
        isinstance(cond, ast.Compare)
        and len(cond.ops) == 1
        and isinstance(cond.ops[0], ast.Eq)
        and isinstance(cond.left, ast.Call)
    ):
        return ast.unparse(cond.left), ast.unparse(cond.comparators[0])
    return None


def unnamed(description: str, names: list[str]) -> str | None:
    text = description
    for name in names:
        text = re.sub(
            rf"(?:(?:a|the)\s+(?:Python\s+)?function\s+)?`{re.escape(name)}(\([^`]*\))?`",
            "a function",
            text,
        )
        text = re.sub(rf"\b{re.escape(name)}\b", "the function", text)
    return None if any(n in text for n in names) else text


def render(p: Problem, form: str, rng: random.Random) -> str | None:
    d = p.get("description", "")
    if form == "stdio_python":
        return rng.choice(
            [
                f"{d}\n\nWrite a Python 3 program that reads the input from standard input and "
                "prints the answer to standard output.",
                f"Solve this problem in Python. Read from stdin and write to stdout.\n\n{d}",
                f"{d}\n\nGive a complete Python solution.",
            ]
        )
    if form == "stdio_cpp":
        return rng.choice(
            [
                f"{d}\n\nWrite a C++17 program that reads the input from standard input and "
                "prints the answer to standard output.",
                f"Solve this problem in C++. Read from stdin and write to stdout.\n\n{d}",
            ]
        )
    stub, names = p["stub"], p["names"]
    example = p.get("example")
    if form == "bugfix":
        if "mutant" not in p:
            return None
        code, fail = p["mutant"], p["mutant_fail"]
        return rng.choice(
            [
                f"This code has a bug: this test fails.\n\n```python\n{fail}\n```\n\n"
                f"```python\n{code}\n```\n\nFix it. The task was:\n\n{d}",
                f"{d}\n\nMy attempt is below, but `{fail}` fails. What is wrong? Give the "
                f"corrected code.\n\n```python\n{code}\n```",
                f"Find and fix the bug.\n\n```python\n{code}\n```",
            ]
        )
    if form == "stub":
        module = p.get("module") or names[0].lower()
        return rng.choice(
            [
                f"{d}\n\nComplete `{module}.py`:\n\n```python\n{stub}```",
                f"{d}\n\nStarter code:\n\n```python\n{stub}```",
                f"```python\n{stub}```\n\nFill in the code above. {d}",
            ]
        )
    if form == "assert_example":
        if example is None:
            return None
        plain = unnamed(d, names) or d
        return rng.choice(
            [
                f"{plain}\n\nYour code should pass this test:\n\n```python\n{example}\n```",
                f'"""\n{plain}\n{example}\n"""',
                f"{plain}\nFor example:\n{example}",
            ]
        )
    if form == "docstring":
        if p["is_class"]:
            return None
        sig = stub.strip().splitlines()[0]
        doc = re.sub(r"```\w*\n?", "", d).replace('"""', "'''").strip()
        pair = doctest_example(example) if example else None
        if pair:
            doc += f"\n>>> {pair[0]}\n{pair[1]}"
        body = "\n".join("    " + line if line else "" for line in doc.splitlines())
        code = f'{sig}\n    """\n{body}\n    """\n'
        return rng.choice(
            [
                "Please provide a self-contained Python script that solves the following "
                f"problem in a markdown code block:\n```python\n{code}```",
                f"Complete this function:\n\n```python\n{code}```",
                f"```python\n{code}```",
            ]
        )
    if form == "prose_named":
        if any(f"`{n}" in d for n in names):
            return d
        what = "class" if p["is_class"] else "function"
        return rng.choice(
            [
                f"{d}\n\nWrite it as a Python {what} named `{names[0]}`.",
                f"{d}\n\nUse the signature `{signature(stub)}`.",
            ]
        )
    if form == "prose_unnamed":
        if p["is_class"] or not any(n in d for n in names):
            return None
        return unnamed(d, names)
    raise ValueError(form)


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            n += 1
    return n
