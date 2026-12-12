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
Each line is a JSON object. Include both audiences in the same split for every task.
Check the schema, preserved content and split boundaries without loading weights
with `uv run --locked python -m chained_transformer.data examples/pairs.jsonl`.

| Field | Meaning |
|---|---|
| `task`, `audience`, `split` | Stable underlying ID, `newcomer` or `expert`, and `train`, `dev` or `audit`. Audit rows are excluded from training and the demo. |
| `source` | Provenance reference. For real data, link to a reviewed source manifest with rights, revision and hashes. |
| `prompt`, `thinking` | User text and the verified inner reasoning. Omit the surrounding tags and the single framing newline on each side. |
| `original`, `revision` | Base answer and its reviewed edit. Keep code and tool blocks unchanged. |
| `required` | Literal strings both answers must preserve. Use an empty list if none. |
| `exact` | Optional complete answer after trimming whitespace, for strict format requests. |
| `followup`, `followup_exact` | Optional second request and expected visible answer. Supply together. |

### Tune the adapters independently

The default command trains both with the same settings and compares them. To vary
one method at a time, use separate runs. This example uses the tiny model.

```sh
export OMP_NUM_THREADS=2
uv run --locked python -m chained_transformer --arm writer --accumulate 2 --out artifacts/writer
uv run --locked python -m chained_transformer --arm plain --accumulate 2 --lr 0.0001 --out artifacts/plain
uv run --locked python -m evals.compare --writer artifacts/writer --plain artifacts/plain \
  --limit 16 --cache artifacts/dev-cache --out artifacts/comparison
```

Supply the same `--data` to all three commands for your own pairs. Match the model
snapshot, training device, seed, rank and target layers. Each arm can have its own
learning rate, epochs, replay and KL weights. Give them the same tuning budget.
Comparison defaults to CPU. Use `--device cuda` on the 5080.

Each training directory contains `manifest.json`, adapter weights and `losses.json`
with per-epoch training loss and dev prose negative log likelihood. Keep a clean
Git revision and an immutable model snapshot for reproducibility. Restart interrupted
training in a new directory. There is no optimizer resume.

### Inspect outputs

A comparison generates both fixed-reasoning and end-to-end answers. For end-to-end
ballots add `--ballots end-to-end`. Use a fresh `--out` and the same `--cache` to
recover an interrupted comparison or reuse unchanged answers. The cache keys include
the data, model path, applicable adapter weights, device, decoding settings and
source code. Keep it private and discard it after the development comparison.
Check `reused` in `answers.jsonl`. A missing `summary.json` means the run is incomplete.

`active` counts positions where the adapter was applied. `calls` counts actual linear
layer calls through the adapter. Zero is expected for base and when a Writer run
never finishes thinking. `intact` checks completion, literals, protected blocks and
any exact constraint. Read failed rows and stop reasons in `answers.jsonl`. Follow-up
totals include failed first turns. No second turn is attempted in that case.
The second turn has separate activity counters and retains the first turn's
reasoning in the cache. Treat it as a cache continuity check.

### Blind review

Work only from the ballots until the ratings are saved. The first command resumes
at the first unrated prompt. Use one ratings file per person and ballot set.
Older two-answer ballots need to be regenerated.

```sh
run=artifacts/writer-check
uv run --locked python -m evals.rate "$run/ballots.jsonl" "$run/my-ratings.jsonl"
uv run --locked python -m evals.review "$run/key.json" "$run/my-ratings.jsonl"
```

Mark each distinct answer usable or failed. Rank usable answers with 1 best.
Ties are allowed. Choose `redo` before saving to correct a mistake or `skip`
to defer a prompt. Run the first command again to finish skipped prompts.
The report compares each method with base after applying automatic checks,
breaks out failures by audience and resamples whole tasks for a descriptive
95% interval. A single task cannot give an interval.

### Technical checks

`evals.predict` loads an existing run, produces greedy answers for a development split
and preserves failed rows. `evals.run` checks the exact set of IDs before grading.
For a small plumbing test using the tiny model from the README, use a one-token cap.

```sh
OMP_NUM_THREADS=2 uv run --locked python -m evals.predict artifacts/demo writer math500 artifacts/demo/math.jsonl --limit 1 --batch-size 4 --device cpu
uv run --locked python -m evals.run math500 artifacts/demo/math.jsonl artifacts/demo/math-grades --workers 2
```

Expect zero passes. To continue interrupted generation, repeat the prediction
command with `--resume`. Keep the checkpoint, prompts, order, device, batch size,
token limit and decoder unchanged. Recovery checks completed rows and repeats
the last partial batch. Each row records its stop reason, thinking length and
adapter use. The grader can parallelize math and code checks with `--workers`.

Supported development sets are MATH500, HumanEval+ and IFEval.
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

### Short 5080 feasibility check

After checking GPU and queue availability, use the locally cached Qwen3-4B
snapshot. Run each command in its own process to measure a single supervised
optimizer step with synthetic reasoning, replay and KL.

```sh
uv run --locked python -m tools.feasibility --device cuda --tokens 4096 --arm writer
uv run --locked python -m tools.feasibility --device cuda --tokens 4096 --arm plain
```

Record peak allocated and reserved bytes, time, gradient norm and forward and
backward adapter calls. Check headroom before trying 8,192 tokens. A single
step cannot establish sustained throughput or the cost of preference training.

## Record keeping

Record large local files in the active task with purpose and disposal conditions.
After a formal experiment, use close-results to verify the evidence, record failures
and artifact disposition in a result, and update [FINDINGS](../FINDINGS.md).
