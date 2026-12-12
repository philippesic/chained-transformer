# The 4B code adapter preserved math and lost code accuracy. The writing adapter broke tasks.

**Correction (2026-12-04): the HumanEval+ gains were a grading artifact.** The HumanEval+ scorer
graded the last Python block of each answer. Base Qwen3-4B often ends with an "example usage"
block after its solution; that block was graded instead of the solution and failed (24 of 164
answers without thinking, 4 of 80 with thinking). The trained models never add one. Graded on
the last block that defines the entry point (the fix, now in `evals/humanevalplus.py`), the same
saved answers score:

| Model | HumanEval+ without thinking | With thinking (80) |
| --- | ---: | ---: |
| base Qwen3-4B | 75.0 | 86.2 |
| code-mode LoRA | 66.5 (-8.5, SE 3.2) | 83.8 (-2.5, SE 3.1) |
| same LoRA merged | 64.0 (-11.0, SE 3.4) | |
| plain single LoRA | 68.3 (-6.7, SE 3.4) | |
| writing LoRA | 21.3 (-53.7, SE 4.2) | 55.0 (-31.2, SE 6.1) |

So OpenCodeInstruct training lowered HumanEval+ at 4B; the code-mode LoRA did not raise it. A
sampled rerun (4 answers per problem, temperature 0.7, top-p 0.8, top-k 20) confirms it: base
75.5%, code-mode LoRA 67.7% (-7.8, SE 2.4), plain LoRA merged 68.4% (-7.0, SE 2.4). The
MATH500 findings (the mode LoRA keeps math, the plain LoRA collapses it, merging costs 8 points)
do not depend on this scorer and stand. Rescored copies: `artifacts/rescore-defblock/r4b/`.

## Original analysis before the scorer correction

The corrected scores above supersede the original HumanEval+ figures below.

On Qwen3-4B, one LoRA trained only on the `code` mode's tokens raised HumanEval+
without thinking from 62.2% to 66.5% (+4.3, paired SE 3.6) and left MATH500 where it was
(79.6% to 81.2%, +1.6, SE 1.7, fixed 250-problem sample). The same LoRA trained as a plain
fine-tune, applied to every token on the same rows, gained about as much code (68.3%, +6.1,
SE 3.9) and collapsed MATH500 to 4.8% (-74.8, SE 2.8): 99.6% of its math answers open a code
fence. Folding the code-mode LoRA into the weights so it runs on every token, with no switching,
cost 8.4 points of MATH500 (71.2%, SE 2.7) without writing any code. The code-mode upgrade
therefore needs mid-answer switching to stay harmless, which is the idea's claim; it holds on
one seed with LoRA at 4B as it did with full MLPs at 0.6B.

A first writing LoRA on the `answer` mode, trained on 12,213 top-voted StackExchange answers,
removed the model's formatting habits completely but took on a forum persona and broke tasks
the `answer` mode carries: without thinking, HumanEval+ fell to 21.3% (-40.9) and MATH500 to
51.6% (-28.0). With thinking, the untouched thinking stayed correct, but the answer LoRA, trained
only after empty thinking, ignored or garbled it: HumanEval+ with thinking fell from 81.2% to
52.5% (-28.7) and MATH500 with thinking from 71% to 62% (-9), while thinking length did not
change (3,620 tokens per math answer for both). With thinking, the code-mode LoRA scored 83.8%
on HumanEval+ (+2.5, SE 4.0) with the same thinking length as base.

| Model | HumanEval+ (164) | MATH500 (250) | Math answers with a code fence |
| --- | ---: | ---: | ---: |
| base Qwen3-4B | 62.2 | 79.6 | 0.4% |
| code-mode LoRA | 66.5 (+4.3, SE 3.6) | 81.2 (+1.6, SE 1.7) | 0.4% |
| same LoRA merged (every token) | 64.0 (+1.8, SE 3.9) | 71.2 (-8.4, SE 2.7) | 0% |
| plain single LoRA | 68.3 (+6.1, SE 3.9) | 4.8 (-74.8, SE 2.8) | 99.6% |
| writing LoRA (answer mode) | 21.3 (-40.9, SE 4.4) | 51.6 (-28.0, SE 3.2) | 0% |

No thinking, greedy, 2,048-token cap with loop stopping. SE is the paired standard error against
base. HumanEval+ and MATH500 were not trained on; a 13-word overlap scan found 8 HumanEval+
problems sharing a common code idiom with 60 of 90,000 code rows and no overlap with the writing
rows.

| With thinking | HumanEval+ (80) | MATH500 (100) | Thinking tokens per answer (code / math) |
| --- | ---: | ---: | ---: |
| base Qwen3-4B | 81.2 | 71.0 | 2,573 / 3,617 |
| code-mode LoRA | 83.8 (+2.5, SE 4.0) | not run | 2,609 / - |
| writing LoRA (answer mode) | 52.5 (-28.7, SE 6.5) | 62.0 (-9.0, SE 3.2) | 2,567 / 3,621 |

Qwen's thinking sampling (temperature 0.6, top-p 0.95, top-k 20), one sample per problem, seed 0,
6,144-token cap with loop stopping, batch 4, fixed samples of each benchmark. The cap cuts
answers short: 9 to 13% of HumanEval+ answers and 29 to 30% of MATH500 answers are unfinished
for every model, so these are lower bounds and comparable only to each other. The code-mode LoRA's
thinking-mode MATH500 was not run: its LoRA cannot act before the first code token, and it
writes no code on MATH500 without thinking.

**Writing.** On 48 held-out StackExchange questions with Qwen's sampling settings, the writing
LoRA's answers ran 193 words against the base's 639 without thinking (292 against 724 with),
with bold text falling from 60 to 0.4 per 1,000 words, headers from 100% of answers to 0%, and
stock openers ("Certainly", "Sure") from 17% to 0%. Read side by side, the voice is plainer and
more human, but the answers often comment on the request instead of doing it ("The function
signature is wrong"), invent personal experience ("I've been through two PhDs"), state wrong
facts (an "1998 IBM T61"; garbled git commands), and repeat themselves under greedy decoding.
With thinking, the thinking trace reaches the right content (for example the reduction of virus
detection to the halting problem) and the answer drops or mangles it. Blind pairs for rating:
https://claude.ai/artifact/GFD6i2yBYPv5sRoANTpEZ2.

**What it means for the idea.** Code: the mode upgrade is the only version that gained code and
kept math; the merged result shows the switching itself does work, not only the training data.
Writing: the mechanism can move style a long way, but `answer` is not a pure style mode. Without
thinking it carries the whole task, and with thinking it must turn the reasoning into the reply.
A writing upgrade needs training rows where the answer follows real thinking and still completes
the task, and human data whose register fits an assistant, not a forum.

**Conditions.** RTX 5080, bf16, seed 0, code at the commits of 2026-12-03 on `cloud/moe-fix`.
LoRA rank 64 on the MLPs, alpha 128, lr 2e-4, warmup 20, cosine, 8-bit AdamW. Code runs: 469
steps x 64 rows (30,016 OpenCodeInstruct rows with empty thinking, a third of the 0.6B run's
data), 12.9 s per step for the mode LoRA and 9.1 for the plain LoRA, 10.6 GB peak. Writing run:
381 steps x 32 rows, one pass. Plain LoRA: `--route-all code` (every token through one LoRA),
evaluated after merging. Evals: `evals.run`, graph decode, HumanEval+ all 164, MATH500 the fixed
250-problem sample, batch 10 (mode LoRA's MATH500 at 8 and writing at 8, for memory). Thinking
evals at commits f1223bc and 2be99be (same eval code), 09:19 to 13:31.

**Limitations.** One seed and an untuned learning rate. The code gains (+1.8 to +6.1) are within
two standard errors of each other and of zero; only the math effects are resolved. The 2,048
cap leaves 9 to 13% of no-thinking MATH500 answers unfinished for every model. Greedy batches of
different sizes are not bit-identical, which moves a few problems. The dev checks of the plain
LoRA run measured it with mode routing (a bug, fixed): its final evals are unaffected. The writing
data and voice were not chosen by Philip; this was a sanity check.

**Decision.** Pending Philip: continue with LoRA modes at 4B for code; rebuild the writing data
(answers after real thinking, task-completing, assistant register) before another writing run.

**Disposition.** Evidence: [summary.json](summary.json) (per-problem pass results, dev-check
histories, training summaries, settings and writing statistics). Raw outputs on the 5080 in
`artifacts/r4b/`: the three LoRA checkpoints (`modelora`, `plainlora`, `writing`, 8 GB each, as
full models), eval responses and writing samples, kept until Philip decides the next runs. The
two merged models were deleted (rebuild in about two minutes with
`python -m tools.merge_lora --checkpoint artifacts/r4b/<run>/checkpoint --out <dir> --modes code=1`).
