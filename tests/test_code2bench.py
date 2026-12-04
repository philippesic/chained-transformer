from __future__ import annotations

from evals.code2bench import TESTED_RE, harness, import_lines
from evals.sandbox import run_python


def test_import_lines_keep_only_top_level_imports() -> None:
    code = "import math\nfrom itertools import product as p\n\ndef f():\n    import os\n"
    assert import_lines(code) == "import math\nfrom itertools import product as p"
    assert import_lines("def broken(:\n") == ""


def test_tested_function_alias_is_found_for_any_func_number() -> None:
    match = TESTED_RE.search("import json\nfrom tested import _parse_url as func0\n")
    assert match is not None and match.group(1) == "_parse_url"


RUNNER = """
import json
from tested import pair as func1
cases = json.load(open('test_cases/test_cases.json'))
ok = all(func1(**c['Inputs']) == c['Expected'] for c in cases)
print('PASS' if ok else 'FAIL')
"""


def test_stored_outputs_compare_tuples_as_their_json_lists() -> None:
    files = {
        "tested.py": "def pair(a):\n    return (a, a)\n",
        "helper.py": "",
        "runner.py": RUNNER,
        "test_cases/test_cases.json": '[{"Inputs": {"a": 1}, "Expected": [1, 1]}]',
    }
    assert run_python(harness(files, "pair", True)).stdout.strip() == "PASS"
    assert run_python(harness(files, "pair", False)).stdout.strip() == "FAIL"
