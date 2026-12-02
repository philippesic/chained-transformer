# Retraining only the code MLPs upgrades code without touching anything else

**Conclusion.** On Qwen3-0.6B, a `full` mode model whose `code` MLPs alone were retrained on
OpenCodeInstruct got the same in-domain gain as a plain fine-tune of the whole model on the same
rows: held-out code loss 0.128 against 0.129, from 0.381, and HumanEval+ without thinking 36.0%
against 34.8%, from 26.2%. Everything outside code stayed exactly as it was: on the 224 held-out
reasoning traces with no code its loss equals the base model's bit for bit, and on MATH500 it
answers like the base model (51.6% against 52.8%, inside the 18-problem spread of two base runs).
The plain fine-tune, trained on the same code-only rows, broke the model: it answers math with
Python (MATH500 without thinking 7.8%, with thinking 5.0%) and stops thinking even when asked to
(3 thinking tokens per answer). Held-out loss showed none of this; it even improved slightly.
The upgrade's code gain does not carry into thinking-mode answers (HumanEval+ with thinking
43.3% against base 42.1%), where code is about 100 tokens after 3,400 of thinking.

REPLAY

| Model | Held-out code loss (OpenCodeInstruct) | HumanEval+, no thinking | MATH500, no thinking | HumanEval+, thinking | MATH500 (100), thinking | Thinking tokens per HumanEval+ answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.381 | 26.2% | 52.8% (53.6% rerun) | 42.1% | 59.0% | 3,400 |
| `plain` | 0.129 | 34.8% (+8.5, SE 3.7) | 7.8% (-45.0) | 34.8% (-7.3, SE 4.1) | 5.0% | 3 |
| `upgrade` | 0.128 | 36.0% (+9.8, SE 4.0) | 51.6% (-1.2) | 43.3% (+1.2, SE 2.3) | 59.0% (identical answers) | 3,415 |
REPLAY_ROW

SE is the paired standard error against base. Held-out loss by segment on `ot3-heldout-8k`
(247 thinking traces), change against base in nats per token: `plain` think -0.017, answer
-0.088, code +0.125 (SE 0.080, 2,725 tokens); `upgrade` think +0.00001, answer -0.0004, code
+0.360 (SE 0.107). Both got worse on code written inside reasoning traces, a different style
from OpenCodeInstruct's; the upgrade more so.

**What it means for the idea.** The single-mode upgrade works at real scale, and the routing,
not regularisation, does it: the `answer` MLPs decide whether to open a code fence and they are
frozen, so a code upgrade cannot take over math answers. A naive fine-tune on the same data can
and did. This is the project's first result in favour of mode MLPs; the head-to-head at equal
tokens ([first experiment](../../tasks/first-experiment.md)) had none.

**Conditions.** RTX 5080, bf16, seed 0, one pass over 90,000 OpenCodeInstruct rows that pass all
their unit tests (shards 1 to 3, rendered with empty thinking, 96% of loss tokens code;
`python -m chained_transformer.code_data`), 64 rows per step, 1,406 steps, warmup 20, cosine.
`plain`: `sft`, every parameter, lr 1e-5, 97 min. `upgrade`: `full --only-mode code`, 264M
trainable (the code MLPs), loss on all tokens, lr 1e-4, 122 min. Checkpoints via
`python -m tools.train_save`. Held-out: `tools.heldout_loss` on 1,000 rows of shard 49 and on
`ot3-heldout-8k`. Benchmarks: `evals.run`, greedy, fp16 graph decode; no thinking with a
4,096-token cap, thinking with 8,192 (a third of thinking answers hit it).

**Limitations.** One seed. Learning rates were set by convention, not tuned. Greedy fp16
decoding in refill batches is not bit-reproducible: two base runs differ on 122 of 500 MATH500
texts. The no-thinking code gain is partly style the benchmark rewards in short answers;
thinking-mode code did not improve.

**Disposition.** Evidence: [summary.json](summary.json) (held-out summaries and per-model eval
reports). Raw outputs stay on the 5080 in `artifacts/upgrade/` (checkpoints about 5.6 GB) until
the next upgrade experiment reuses `base-full` and `upgrade`, then are deleted.
