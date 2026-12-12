# Working on the Writer

## Setup and feedback

Use the [root setup](../README.md#try-the-workflow). The lockfile targets Linux x86-64.
Install the pinned interpreter with `uv python install 3.11.15` if necessary. Change
direct pins in [pyproject.toml](../pyproject.toml), refresh with `uv lock`, then
`uv sync --locked`. The hook runs the same CPU gate as the manual command.

| Check | Command |
|---|---|
| Boundary rules | `uv run --locked pytest -q tests/test_modes.py` |
| Adapter, cache and control invariants | `OMP_NUM_THREADS=1 uv run --locked pytest -q tests/test_writer.py` |
| Lint, format, types and offline CPU tests | `uv run --locked python -m tools.check` |
| External grader integrations | `OMP_NUM_THREADS=1 uv run --locked pytest -q -m network` |

The last command can download datasets, verifier code and language resources.
EvalPlus executes code. Use an isolated environment for untrusted generated programs.
No test here qualifies GPU memory use, throughput or model quality.

## Run a comparison

Use `uv run --locked python -m chained_transformer --help` for the complete options.
For a small CPU check with the original thinking-enabled Qwen3-0.6B already cached, run the following command.

```sh
OMP_NUM_THREADS=4 uv run --locked python -m chained_transformer \
  --base Qwen/Qwen3-0.6B --limit 48 --out artifacts/writer-check
```

This limit deliberately tests incomplete answers. For an uncached model, first fetch
a specific revision with `uv run hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca`
and pass the returned local directory as `--base`. Local paths must stay available
for checkpoint reuse. Use `--objective dpo` to exercise preference training.
The tiny default never needs model downloads.

### Bring a reviewed pair

Use [the examples](../examples/pairs.jsonl) as a schema for `--data PATH`.
Each line is a JSON object. Keep all phrasings of one task in one split.

| Field | Meaning |
|---|---|
| `task`, `audience`, `split` | Stable underlying ID, `newcomer` or `expert`, and `train`, `dev` or `audit`. Audit rows are excluded from training and the demo. |
| `source` | Provenance reference. For real data, link to a reviewed source manifest with rights, revision and hashes. |
| `prompt`, `thinking` | User text and the verified inner reasoning. Omit the surrounding tags and the single framing newline on each side. |
| `original`, `revision` | Base answer and its reviewed edit. Keep code and tool blocks unchanged. |
| `required` | Literal strings both answers must preserve. Use an empty list if none. |
| `exact` | Optional complete answer after trimming whitespace, for strict format requests. |
| `followup`, `followup_exact` | Optional second request and expected visible answer. Supply together. |

### Inspect outputs

The run directory contains the settings and source identity in `manifest.json`,
losses, two adapter files, answers and a summary. A clean Git revision and immutable
model snapshot are needed to reproduce a run. Use a new directory after an interruption.
There is no optimizer resume. A missing summary means the comparison did not finish.

`active` counts positions where the adapter was applied. `calls` counts actual linear
layer calls through the adapter. Zero is expected for base and when a Writer run
never finishes thinking. `intact` checks completion, literals, protected blocks and
any exact constraint. Read failed rows and stop reasons in `answers.jsonl`. Follow-up
totals include failed first turns. No second turn is attempted in that case.

### Blind review

Work only from the ballots until the ratings are saved. The first command resumes
from the last completed pair. Use one ratings file per person and run.

```sh
run=artifacts/writer-check
uv run --locked python -m evals.rate "$run/ballots.jsonl" "$run/my-ratings.jsonl"
uv run --locked python -m evals.review "$run/key.json" "$run/my-ratings.jsonl"
```

Each candidate is compared with base after the same reasoning. The report groups
the two phrasings by task and resamples tasks for a descriptive 95% interval.
One task cannot give an interval. The demo ballots illustrate the format only.

### Technical checks

`evals.predict` loads an existing run, produces greedy answers for a development split
and preserves failed rows. `evals.run` checks the exact set of IDs before grading.
For a small plumbing test using the tiny model from the README, use a one-token cap.

```sh
OMP_NUM_THREADS=2 uv run --locked python -m evals.predict artifacts/demo writer math500 artifacts/demo/math.jsonl --limit 1
uv run --locked python -m evals.run math500 artifacts/demo/math.jsonl artifacts/demo/math-grades
```

Expect zero passes. Supported development sets are MATH500, HumanEval+ and IFEval.
IFBench has only final IDs. For externally generated answers use one JSON object per
line with `task_id`, `response` including the reasoning terminator, and boolean
`finished`. A cap hit is a failure. Do not inspect final rows during development.

## Machines and preservation

The public remote is `git@github.com:philippesic/chained-transformer.git`. Work from
`main` after checking for local changes and active jobs. Push checked commits to
`origin`, then fast-forward another clean checkout only when needed. Verify its
branch first. The other checkout may still point at historical code.
The Tailscale aliases are `pstack-5080` and `pstack-2080`.

Check `nvidia-smi` and `pueue status` before GPU use. The 5080 is the target.
On the 2080 Ti use only the `ct` group. Never disturb ShaderLOD's `gpu` group.
Use jobwatch for jobs longer than a few minutes and preflight before about one
GPU-hour or overnight. A GPU pilot needs a separate go and measurements at real
sequence lengths. The CPU rehearsal does not establish 4B feasibility.

Record large local files in the active task with purpose and disposal conditions.
After a formal experiment, use close-results to verify the evidence, record failures
and artifact disposition in a result, and update [FINDINGS](../FINDINGS.md).
