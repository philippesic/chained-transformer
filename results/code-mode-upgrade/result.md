# The code upgrade preserved math but failed to improve HumanEval+

**Correction (2026-12-04): the HumanEval+ gains were a grading artifact.** The scorer graded the
last Python block of each answer; base Qwen3-0.6B ends 61 of its 164 no-thinking answers with an
"example usage" block after the solution, and all 61 were graded on that block and failed. No
trained model adds one. Graded on the last block that defines the entry point (now the scorer's
rule), the saved answers give: without thinking, base 40.2%, `upgrade` 36.0% (-4.3, SE 3.7),
`plain` 34.8% (-5.5, SE 3.8), `replay` 39.6% (-0.6, SE 4.3); with thinking unchanged (base
42.1%, `upgrade` 43.3%). The code-mode upgrade therefore did not improve HumanEval+; its gain is
in held-out OpenCodeInstruct loss only. The retention findings (math and thinking unchanged
under the upgrade, collapsed under `plain`) stand. Rescored copies:
`artifacts/rescore-defblock/upgrade/`.

## Original analysis before the scorer correction

The corrected scores above supersede the original HumanEval+ figures below.

On Qwen3-0.6B, a `full` mode model whose `code` MLPs alone were retrained on
OpenCodeInstruct got the same in-domain gain as a plain fine-tune of the whole model on the same
rows: held-out code loss 0.128 against 0.129, from 0.381, and HumanEval+ without thinking 36.0%
against 34.8%, from 26.2%. Everything outside code stayed as it was: on the 224 held-out
reasoning traces with no code its loss equals the base model's bit for bit, all 100 of its
thinking-mode MATH500 answers are identical to the base model's, and without thinking it scores
51.6% against 52.8%, inside the spread of two base runs. The plain fine-tune broke the model: it
answers math with Python (MATH500 7.8% without thinking, 5.0% with) and stops thinking even when
asked to (3 thinking tokens per answer). Held-out loss showed none of this; it even improved
slightly. Mixing reasoning data back in (`replay`) gave the best code score but still cost 13.6
points of MATH500 without thinking and still stopped thinking on code prompts. The upgrade's code
gain does not carry into thinking-mode answers (HumanEval+ with thinking 43.3% against 42.1%),
where code is about 100 tokens after 3,400 of thinking.

| Model | Held-out code loss | HumanEval+, no thinking | MATH500, no thinking | HumanEval+, thinking | MATH500 (100), thinking | Thinking tokens per HumanEval+ answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.381 | 26.2% | 52.8% (rerun 53.6%) | 42.1% | 59.0% | 3,400 |
| `plain` | 0.129 | 34.8% (+8.5, SE 3.7) | 7.8% (-45.0, SE 2.3) | 34.8% (-7.3, SE 4.1) | 5.0% (-54) | 3 |
| `replay` | 0.129 | 39.6% (+13.4, SE 4.2) | 39.2% (-13.6, SE 2.3) | 39.6% (-2.4, SE 4.2) | 37.0% (-22) | 3 |
| `upgrade` | 0.128 | 36.0% (+9.8, SE 4.0) | 51.6% (-1.2, SE 0.6) | 43.3% (+1.2, SE 2.3) | 59.0% (identical) | 3,415 |

Held-out code loss is on 1,000 unseen OpenCodeInstruct rows. SE is the paired standard error
against base. Two base runs at batch 16 and 12 flip 18 MATH500 problems (11 and 7) and match on
378 of 500 texts, so the upgrade's 10 flips and 445 matching texts are decoding noise: it writes
no code on MATH500, and its other MLPs are the base model's.

Held-out loss by segment on `ot3-heldout-8k` (247 thinking traces), change against base in nats
per token: `plain` think -0.017, answer -0.088, code +0.125 (SE 0.080, 2,725 tokens); `upgrade`
think +0.00001, answer -0.0004, code +0.360 (SE 0.107); `replay` think -0.150, answer -0.222,
code +0.014 (SE 0.044). Both code-only trainings got worse on code written inside reasoning
traces, a different style from OpenCodeInstruct's; the upgrade more so.

`replay`'s thinking-mode MATH500 mixes two causes: it writes code in some math answers (103 code
tokens per no-thinking answer), and its replay rows taught longer thinking (6,100 tokens per
answer, 62 of 100 hit the 8,192 cap against 30 for base). The no-thinking column is the cleaner
measure of code interference.

**What it means for the idea.** The single-mode upgrade works at real scale, and routing does
it: the `answer` MLPs decide whether to open a code fence, and they are frozen, so a code
upgrade cannot take over math answers. A naive fine-tune on the same data did, and adding
reasoning replay only softened it. This is the project's first result in favour of mode MLPs;
the equal-token head-to-head (first experiment, seed 0) had none. The limit is that the upgrade
improves code only in contexts like its training rows (short answers without thinking).
Upgrading code for thinking-mode use needs code rows that follow real thinking.

**Conditions.** RTX 5080, bf16, seed 0, code at 0ad85c6. Data: 90,000 OpenCodeInstruct rows
that pass all their unit tests (shards 1 to 3), rendered with empty thinking, 96% of loss tokens
code (`python -m chained_transformer.code_data`). 64 rows per step, one pass (1,406 steps),
warmup 20, cosine, 8-bit AdamW. `plain`: `sft`, every parameter, lr 1e-5, 97 min. `upgrade`:
`full --only-mode code`, 264M trainable (the code MLPs), loss on all tokens, lr 1e-4, 122 min.
`replay`: `sft`, lr 1e-5, the same rows plus the 2,246 `ot3-natural-8k` rows (25% of tokens),
seq-len 8,192, 1,442 steps, 119 min. Checkpoints via `python -m tools.train_save`. Held-out:
`tools.heldout_loss` on 1,000 rows of shard 49 and on `ot3-heldout-8k`. Benchmarks: `evals.run`,
greedy, fp16 graph decode, all 164 HumanEval+ problems, all 500 MATH500 problems without
thinking (4,096-token cap) and a fixed 100 with thinking (8,192-token cap).

**Limitations.** One seed; the main effects (-45 against -1 points) are far beyond seed noise,
but the +1 to +4 point code differences between models are not resolved. Learning rates were set
by convention, not tuned; a gentler plain fine-tune might trade less code gain for less damage.
The replay baseline used reasoning traces, not the base model's own no-thinking answers; a
self-distilled replay set is the stronger baseline and was not tried. Greedy fp16 decoding in
refill batches is not bit-reproducible across batch sizes.

**Decision.** Retain: single-mode upgrades are the idea's demonstrated strength; build the next
experiment around them (code rows with real thinking, a self-distilled replay baseline, a second
seed).

**Disposition.** Evidence: [summary.json](summary.json) (held-out summaries, per-problem pass
results, token counts, generation settings and training summaries for every model). Raw outputs
stay on the 5080 in `artifacts/upgrade/`: checkpoints `base-full`, `plain`, `upgrade` and
`replay` (about 7 GB) and responses, kept for the follow-up experiment above and deleted when it
closes. Data slices `artifacts/data/oci-train`, `oci-heldout` and `oci-replay` there are
rebuildable with the recipe above.
