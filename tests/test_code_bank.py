import random
import shutil

import pytest

from chained_transformer import code_bank as cb

REFERENCE = '''import re

def count_words(text, minimum=1):
    """Count words."""
    return len([w for w in re.findall(r"\\w+", text) if len(w) >= minimum])


class Counter2:
    start: int = 0

    def __init__(self, start):
        self.value = start

    @property
    def doubled(self):
        return self.value * 2
'''


def problem() -> cb.Problem:
    p = cb.function_problem(
        "self-oss",
        "k",
        "Write a Python function `count_words(text, minimum)` that counts words.",
        REFERENCE,
        ["count_words"],
        "test",
    )
    assert p is not None
    p.update(
        example="assert count_words('a bb', 2) == 1",
        accept=["assert count_words('a b') == 2"],
        verify=["assert count_words('') == 0"],
    )
    return p


def test_stub_keeps_signatures_and_drops_bodies() -> None:
    stub = cb.stub_of(REFERENCE, ["count_words", "Counter2"])
    assert stub is not None
    assert "def count_words(text, minimum=1):\n    pass" in stub
    assert "@property" in stub and "self.value" not in stub
    assert (
        cb.signature(cb.stub_of(REFERENCE, ["count_words"]) or "") == "count_words(text, minimum=1)"
    )


def test_problem_records_imports_and_family() -> None:
    p = problem()
    assert p["imports"] == ["re"] and p["family"] == "countwords" and not p["is_class"]


def test_parse_tests_keeps_assert_lines_only() -> None:
    lines = ["assert f(1) == 2", "print(3)", "x = 1; assert f(x) == 2", "assert random.random()"]
    text = "```python\n" + "\n".join(lines) + "\n```"
    assert cb.parse_tests(text) == ["assert f(1) == 2", "x = 1; assert f(x) == 2"]


def test_unnamed_removes_every_mention() -> None:
    text = cb.unnamed(
        "Write a Python function `count_words(text)`. count_words returns", ["count_words"]
    )
    assert text == "Write a function. the function returns"


def test_doctest_example_needs_call_equals_value() -> None:
    assert cb.doctest_example("assert f(1, 2) == [3]") == ("f(1, 2)", "[3]")
    assert cb.doctest_example("assert f(1)") is None


def test_every_function_form_renders() -> None:
    p = problem()
    p["mutant"], p["mutant_fail"] = (
        "def count_words(t):\n    return 0",
        "assert count_words('a') == 1",
    )
    for form in (*cb.FUNCTION_FORMS, "bugfix"):
        text = cb.render(p, form, random.Random(0))
        assert text, form
    assert "count_words" not in (cb.render(p, "prose_unnamed", random.Random(0)) or "x")
    assert "count_words('a bb', 2)" in (cb.render(p, "assert_example", random.Random(0)) or "")


def test_mutants_change_behaviour_but_keep_names() -> None:
    out = cb.mutants(REFERENCE, ["count_words"], seed=0)
    assert out and all("def count_words" in m for m in out)


def test_function_tests_run_isolated_and_alias_unnamed() -> None:
    p = problem()
    tests = p["accept"] + p["verify"] + ["assert count_words('x') == 5"]
    assert cb.run_function_tests(REFERENCE, tests, p["names"]) == [True, True, False]
    renamed = "def tally(text, minimum=1):\n    return len(text.split())"
    assert cb.run_function_tests(renamed, p["accept"], p["names"]) == [False]
    assert cb.run_function_tests(renamed, p["accept"], p["names"], alias=True) == [True]
    assert cb.run_function_tests("while True: pass", p["accept"], p["names"]) == [False]


def test_stdio_tests_compare_tokens() -> None:
    tests = [{"input": "1 2\n", "output": "3\n"}, {"input": "2 2\n", "output": "5"}]
    code = "a, b = map(int, input().split())\nprint(a + b)"
    assert cb.run_stdio_tests(code, "python", tests) == [True, False]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_stdio_tests_compile_cpp() -> None:
    code = "#include <iostream>\nint main(){long a,b;std::cin>>a>>b;std::cout<<a+b;}"
    assert cb.run_stdio_tests(code, "cpp", [{"input": "4 5", "output": "9"}]) == [True]


def test_codebank_benchmark_grades_all_tests() -> None:
    from evals.codebank import score_one
    from evals.types import Problem

    p = problem()
    meta = {k: p[k] for k in ("source", "names", "accept", "verify", "reference")}
    item = Problem("codebank", "x|stub", "", {**meta, "form": "stub"})
    good = score_one(item, f"<think>\n\n</think>\n\n```python\n{REFERENCE}```", None)
    bad = score_one(item, "```python\ndef count_words(text, minimum=1):\n    return 0\n```", None)
    assert good.passed and not bad.passed and bad.detail["accept"] is False
