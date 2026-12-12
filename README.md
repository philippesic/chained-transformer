# Chained Transformer

**Can Qwen explain the same correct result better to different readers without losing technical accuracy?**

Suppose someone sold 3 of 12 tickets. A newcomer asking how to calculate the percentage
needs a method they can reuse. An analyst asking for the percentage alone needs `25%`.
The calculation is identical. A good explanation depends on what the reader is trying to do.

We let Qwen3 work out the answer with its original weights. Once it finishes thinking,
a small trainable addition called the **Writer** takes over the prose. Fenced code and
tool calls switch back to the original model. Both read the same conversation history.

The risk is easy to miss. The Writer can see correct reasoning and still give the wrong
answer. In an [earlier trial](results/lora-4b-screening/result.md), a writing adapter
removed unwanted formatting and damaged task performance. We judge the finished answer.

## Where things stand

The next step is to review paired answers with Philip. Training, comparison and blind
rating work on CPU. We still need to measure Qwen3-4B memory on the 5080 and test
whether people prefer the results. [Current task](tasks/writer.md) · [Experiment and decision rules](docs/experiment.md)
· [Prior findings](FINDINGS.md)

## Try the workflow

Run these commands from the repository root on Linux with uv and Python 3.11.15 installed.

```sh
uv sync --locked
git config core.hooksPath .githooks
uv run --locked python -m tools.check
OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --out artifacts/demo
```

This trains two small adapters on [four synthetic examples](examples/pairs.jsonl)
(two training rows and two evaluation rows) using a randomly initialized miniature Qwen3.
Expect meaningless text and failed answers. The rehearsal checks that the paths work.
Use a fresh output directory each time.

Read `summary.json` for completion, preserved content and adapter use. For blind review,
look only at `ballots.jsonl` until rating is done. [Development](docs/development.md)
covers independent training, rating, benchmark checks and recovery.
[Design](docs/design.md) explains exactly where the switch happens.
