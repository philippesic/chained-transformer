# First experiment: five arms on Qwen3-0.6B

## Goal

Find out whether hard-routed full MLP modes (`full`) beat a plain fine-tune (`sft`) and a
same-size per-token MoE (`moe`) at equal training tokens, and whether one mode can be retrained
alone without hurting the others. Arms, metrics and decision rules are in the
[README](../README.md#first-experiment).

## Authorized

- 2026-11-25 (setup brief): repo setup, surgery, generation hook, data, eval stubs, smoke tests.
  Do not touch BitDraft's checkout or runs. Sub-agents must not use fast mode.
- Kill rule (2026-11-25): drop the idea if `full` does not beat `sft` and `moe` by about
  2 points across two seeds. If `lora` ties `full`, continue with LoRA modes.
- 2026-11-26: the pilot `pilot-0p6b-8k` on the 2080 Ti (pueue group `ct`), kill rule
  `seed-mean`, seeds 0 and 1, the verdict eval set, `--seq-len 8192`, data `ot3-natural-8k`.
- 2026-11-28 about 01:15: the overnight go ("do this as well as general research and
  experimentation"), the 2080 Ti once the ShaderLOD promo thread finished (it did at 01:31).

## Done when

- The open decisions below are settled with Philip and recorded with dates.
- Four verdict arms are trained on the same tokens with two seeds, evaluated, and the result is
  written up with close-results.

## State

Owner: the thread "Progress Recap and Overnight Options" (2026-11-28). Code: `cloud/moe-fix`
(main checkout, `overnight/fp16` merged in); every pilot job imports from it, so do not switch
branches there while jobs run.

### Upgrade test (2026-12-02, 5080, running)

Question: can retraining only the `code` MLPs give a plain fine-tune's code gain without its
side effects? Same rows, order and seed for both arms, bf16, 64 rows per step, seq-len 2048:
`plain` (`sft`, all parameters, lr 1e-5) and `upgrade` (`full --only-mode code`, about 264M
trainable, loss on all tokens, lr 1e-4). Data on the 5080: `artifacts/data/oci-train` (90,000
OpenCodeInstruct rows that pass all their tests, shards 1 to 3, empty thinking; 17.4M code of
about 18.2M loss tokens) and `oci-heldout` (1,000 rows of shard 49); built with
`chained_transformer.code_data`. Checkpoints via `tools.train_save`.

- Code gain: held-out code-token loss on `oci-heldout` (primary); HumanEval+ without thinking,
  greedy (164 problems, paired SE about 3 points, so only gaps of about 6 points show).
- Side effects: held-out loss by segment on `ot3-heldout-8k` (thinking traces); MATH500
  without thinking. For `upgrade`, rows without a fence are unchanged by construction.
- For the idea: `upgrade` reaches at least 70% of `plain`'s held-out code-loss reduction and
  `plain` shows a side effect `upgrade` does not (think or answer held-out loss up at least
  0.01 nats, or MATH500 down at least 3 points). Against: under 30%, or `plain` shows no side
  effect (nothing to protect at this scale).
- Gate: `plain` runs first; it must lower held-out code loss by at least 0.02 nats, or stop.
  Kill: non-finite loss, step time over twice the pilot's.
- Ceiling: about 11k tokens/s (0.6B, recomputed activations, about 56 dense bf16 TFLOPS).
- 5080 changes: pueue group `ct` created; `default` parallelism was 1, set back to 1.
- Pilot (20 steps each): `plain` 4.1 s per step, 5,860 tokens/s, peak 4.4 GiB; `upgrade` 5.2 s,
  4,600 tokens/s, 3.7 GiB, 264,241,152 trainable. Eval smoke (no thinking, 3 problems) works.
- Queue on the 5080 (jobwatch, group `ct`, chained): `ct-plain` (1,406 steps, one pass),
  `ct-heldout-plain` (the gate), `ct-upgrade`, `ct-heldout-upgrade`, `ct-evals` (base, plain,
  upgrade; HumanEval+ and MATH500 without thinking). Outputs in `artifacts/upgrade/` there.
- `plain` done 02:22 (97 min, final training loss 0.11). Gate passed. Held-out, `plain` minus
  base (SE): `oci-heldout` code -0.272 (0.004), from 0.381 to 0.129. `ot3-heldout-8k` think
  -0.017 (0.001), answer -0.088 (0.021), code +0.125 (0.080, 2,725 tokens): no loss side effect;
  it improved. Teacher-forced loss cannot show a behaviour change such as skipping thinking
  after training on empty thinking, so `ct-evals-think` (after `ct-evals`) adds HumanEval+ and
  100 MATH500 problems with thinking, 8,192-token cap, for all three models.
- `upgrade` done 04:30 (2 h 2 min, final training loss 0.22). Held-out, `upgrade` minus base:
  `oci-heldout` code -0.272 (0.004), to 0.128 against `plain`'s 0.129: 100% of `plain`'s
  reduction. `ot3-heldout-8k` think +0.00001, answer -0.0004 (0.0002), code +0.360 (0.107)
  against `plain`'s +0.125 (0.080): both worsen on code written inside reasoning traces, the
  upgrade more. Witness: on the 224 `ot3-heldout-8k` rows without code, `upgrade`'s loss
  equals base's exactly (largest change 0.0).
- No thinking, greedy (05:18): HumanEval+ base 26.2%, `plain` 34.8% (+8.5, SE 3.7), `upgrade`
  36.0% (+9.8, SE 4.0). MATH500 base 52.8%, `plain` 7.8% (-45.0: it answers math with Python,
  478 code tokens per answer on average), `upgrade` 51.6% (-1.2, SE 0.6; 8 lost, 2 gained).
  `upgrade` writes no code on MATH500, so its answers should match base's; 445 of 500 texts are
  identical and the rest diverge mid-answer, which points to batched fp16 decoding. A second
  base run at batch 12 (`ct-base-rerun`) measures that noise. Held-out loss missed `plain`'s
  collapse entirely. Decode noise: base rerun at batch 12 matches base's text on 378 of 500
  and flips 18 problems (11 gained, 7 lost), so `upgrade`'s 55 changed texts and 10 flips are
  within it. `ct-evals-think` failed at start (batch 16 over the KV budget while that rerun held
  memory); batch 12 failed on MATH500 too; re-queued with `--batch-size auto` as
  `ct-evals-think3` (05:46). `plain` with thinking on HumanEval+: 34.8%, 3 thinking tokens per
  answer: it no longer thinks when asked to.
- With thinking (07:34): HumanEval+ base 42.1%, `plain` 34.8% (-7.3, SE 4.1, no thinking),
  `upgrade` 43.3% (+1.2, SE 2.3; 3,415 thinking tokens per answer, as base). MATH500 (100):
  `plain` 5.0% (writes code), `upgrade` 59.0%, base 59.0% (all 100 answers identical). The upgrade's no-thinking
  code gain (+9.8) does not carry over to thinking-mode answers, where code is about 100 tokens
  after 3,400 of thinking; it does no harm there. A third of thinking answers hit the 8,192 cap.
- Replay baseline (preflight, 05:55): does a plain fine-tune that mixes reasoning data back in
  avoid the collapse? `artifacts/data/oci-replay` = `oci-train` plus the 2,246
  `ot3-natural-8k` rows (25% of tokens), `sft`, lr 1e-5, 1,442 steps, seq-len 8192. If it keeps
  MATH500 (no thinking) within 3 points of base and HumanEval+ within 3 of `upgrade`, the
  modes' edge is only "no replay data needed" plus exactness; if MATH500 still drops by more
  than 10, the edge is large. Caveat: the replay rows all think, while the collapse is in
  no-thinking answers. Queued: `ct-replay`, `ct-heldout-replay`, `ct-evals-replay` (both
  eval modes). Training started 07:40 at about 4.3 s per step (ends about 09:30).
- `replay` done 09:39 (119 min). Held-out: `oci-heldout` code 0.129 (as the others);
  `ot3-heldout-8k` think -0.150, answer -0.222 (it trained on those reasoning rows). No
  thinking: HumanEval+ 39.6% (+13.4, SE 4.2), MATH500 39.2% (-13.6, SE 2.3; 103 code tokens
  per answer). Past the preflight's 10-point line: replay softens the collapse but does not
  stop it. Thinking-mode evals running.
- Draft write-up: `results/code-mode-upgrade/result.md` (replay row pending).

### Pilots

`pilot-0p6b-8k-fp16` (the pilot since 2026-11-28, `artifacts/pilot/pilot-0p6b-8k-fp16`): the
original plan with `--train-extra="--compute-dtype float16"` and `--eval-extra="--attention lean
--dtype float16 --decode graph"`; nothing else differs (diffed).

- `sft-s0` trained 02:27 to 06:37: over 1,000 steps on the same rows its loss differs from the
  bf16 run's by -0.0005 on average (SD 0.0006, largest 0.0059), 3.29 times the throughput.
- `sft-s0` eval: MATH500 42.6% (383), HumanEval+ 39.0% (164); only about half of the MATH500
  answers finish inside the 8,192-token cap. LiveCodeBench failed at 10:03 in the batch check,
  which counted memory the process had cached from earlier benchmarks as used (fixed, 2221b27);
  resumed after `full-s0` trained and
  finished 17:52: LiveCodeBench 8.5% (341). `full-s0` trained 10:52 to 15:14 (15.9 s per step);
  its eval started 17:52: MATH500 43.6% against `sft-s0`'s 42.6%. Per problem, 119 both right,
  44 only `sft-s0`, 48 only `full-s0`: discordance 0.24, not the 0.10 the power plan assumed. At
  0.24 on every benchmark, a true 2-point gap continues under `seed-mean` 32% of the time with 2
  seeds (47% with 3, 60% with 4, 79% with 6); about 40 GPU-hours per extra seed of four arms.
  Philip's call once LiveCodeBench gives its discordance. HumanEval+: `full-s0` 35.4% against
  39.0% (20 only `sft-s0`, 14 only `full-s0`, discordance 0.21). `full-s0`'s LiveCodeBench failed
  the batch check once more (the estimate counted full prompt-squared prefill scores; fixed to
  per-chunk, eb45522) and resumed 21:59 as `ct-cand-eval-full-s0-r2`; the rest of seed 0 is
  queued behind it as `-r2` jobs. LiveCodeBench: both 8.5% (6 only `sft-s0`, 6 only `full-s0`,
  discordance 0.035). Seed-0 mean margin over the three benchmarks: `full` minus `sft` about -0.9
  points. After this eval the pilot grew MATH500 to all 500 (by design); `full-s0` answers the
  extra 117 now, and `ct-cand-eval-sft-s0-grow` does the same for `sft-s0`. Adds about 2 h.
- `moe-s0` (eval resumed as `ct-cand-eval-moe-s0-r2`): MATH500 47.4% on all 500 against
  `full-s0`'s 42.6% (2026-11-29 11:20); HumanEval+ 40.9% against `sft-s0` 39.0% and `full-s0`
  35.4% (12:39). Stopped there for ShaderLOD (killed at the boundary, LiveCodeBench not started);
  the queued `-r2` jobs depend on the killed one, so re-queue rather than resume. 2026-11-30
  15:27 the held jobs reappeared in ShaderLOD's `gpu` group without dependencies (not from this
  thread); removed at 15:30, so `ct` holds no queued work. On restart, queue the whole chain anew. Projected (2026-11-29 12:20): `moe-s0` eval done about 16:45, `sft-s0` grow about
  18:15, `lora-s0` trained about 22:45 and evaluated about 05:00 2026-11-30; seed 1 (queued)
  about 40 h after that.
- Queue (jobwatch, group `ct`, each step after the previous): `ct-cand-train-full-s0-r2`
  (started 10:52), `ct-cand-eval-sft-s0-r2`, `ct-cand-eval-full-s0`, `ct-cand-train-moe-s0`,
  `ct-cand-eval-moe-s0`, `ct-cand-train-lora-s0`, `ct-cand-eval-lora-s0`; held-out loss for
  `full-s0` and `moe-s0` on CPU (group `default`) after their training. `moe` runs before
  `lora` so the kill rule's comparison comes first; order only. Seed 1 is not queued yet.
- A failed step makes every later step fail without running; re-queue from the failed one.

`pilot-0p6b-8k` (bf16, superseded): `sft-s0` trained, 5 eval answers. Kept until the report,
then deleted.

### Speed findings, 2026-11-28 (2080 Ti, measured)

- The 2080 Ti (Turing) has no bf16 tensor cores: 8192x1024x3072 matmuls run at 4.2 TFLOPS in
  bf16, 7.2 in fp32 and 27.5 in fp16 with fp32 accumulation (measured beside a running eval).
  Fused attention has no bf16 kernel on sm_75, hence the existing fp32 copies.
- Qwen3 activations fit fp16: on three 8k rows the largest value at any linear layer or in the
  residual stream of `sft-s0` is about 8,100 (layer 2's massive activation), against fp16's
  65,504.
- Training in fp16 (autocast, bf16 weights and 8-bit AdamW unchanged, dynamic loss scaling):
  `sft` at 8k, 8 rows per step, 15.0 s per step against 49.8 in bf16 (3.3x), loss 1.3315 vs
  1.3319 at step 0 and 1.2055 vs 1.2059 at step 3 on the same rows. `full` 13.1 s and `moe`
  15.4 s per step, peaks 8.1 and 8.4 GiB (bf16 `full`: 8.0). Projected training for the 8 runs:
  about 33 h instead of about 111 h.
- Eval decode in bf16 is GPU-bound in emulated bf16 matmuls (62% of a 39.5 ms step at batch 5,
  2k context) and full-cache fp32 copies (20%), with about 36 ms of Python per step behind it.
  So fp16 alone gains 9%. `--decode graph` (new) replays each greedy decode step as a CUDA
  graph over a preallocated cache, with fused fp16 attention over 512-token length buckets.
  15 MATH500 problems, 2,048-token cap, batch 5: 68 s against 196 s (fp16, current decode)
  and 237 s (bf16, current path); `full` 86 s, `moe` 96 s.
- Agreement: on CPU, graph decode reproduces `generate` token for token for all four arms
  (tests); on the GPU, a captured graph equals the uncaptured step. Against the current decode
  at the same fp16 precision, answers share a median of about 2,300 characters before kernel
  rounding makes them diverge (3 of 15 identical); fp16 against bf16 diverges after about 300.
- The bf16 eval runs slower than recorded: the step-time model with the base model's answer
  lengths gives about 17 h per arm eval at batch 5, and the first 8 minutes ran at 37 answers
  per hour (about 24 h). Eight evals would take 140 to 190 GPU-hours on that path.

### Held-out loss by segment, 2026-11-28 (CPU, fp32)

`artifacts/data/ot3-heldout-8k`: 247 complete rows up to 8k tokens from rows 30 to 41 of 300
OpenThoughts3 row groups (training read rows 0 to 29), none identical to a training row; mix
86.6% think, 13.2% answer, 0.23% code tokens. `tools.heldout_loss` (branch `overnight/fp16`),
results in `artifacts/heldout/natural-8k`. bf16 `sft-s0` minus base, mean per-row difference in
nats per token (SE): all -0.155 (0.003), think -0.154 (0.003), answer -0.224 (0.020), code
-0.116 (0.039, 23 rows with code). The fine-tune generalises, and the 0.003 SE makes held-out
loss by segment a far finer early comparison between arms than the benchmarks (per-seed SE
about 1.1 points). fp16 `sft-s0` minus bf16 `sft-s0`: all +0.0006 (0.0001), answer +0.0001
(0.0002), code +0.0009 (0.0018). `full-s0` minus fp16 `sft-s0` (2026-11-28 16:17): all +0.018
(0.0015), think +0.003 (0.0003), answer +0.065 (0.003), code +0.058 (0.023), although on its
own training rows `full-s0`'s loss was lower over the last pass (answer -0.118, code -0.24,
think -0.006). The separate answer and code MLPs fit their small share of tokens (13% and 0.3%,
about 3.6 passes) and generalise worse than one shared MLP: an early sign against `full` in
this data regime. `moe-s0` minus fp16 `sft-s0` (2026-11-29 08:53): all +0.010 (0.0005), think
+0.010 (0.0005), answer +0.011 (0.0008), code +0.000 (0.006); on its training rows, last pass:
think -0.024, answer -0.029, code -0.021. Both doubled-MLP arms fit their training rows better
and generalise slightly worse than `sft` at this learning rate and about 3.6 passes; `full` is
worse overall and on answer, better on think (+0.003 against +0.010). The benchmarks still decide; options if they agree: a lower learning rate or
fewer passes for the mode MLPs, or more answer and code data.

### Earlier results

See [FINDINGS](../FINDINGS.md): slice composition, the toy upgrade demo, `sft-s0` loss against
base (0.157 nats per token below on unseen rows), the CPU eval rehearsal, eval decode cost, and
the mode probe (80% balanced accuracy at layer 2, about 90% from layer 12).

### Decisions (Philip)

- 2026-11-26: pilot on the 2080 Ti from `cloud/moe-fix`, `seed-mean`, seeds 0 and 1, verdict
  eval set, 8k, data `natural-8k` (2,246 complete rows, about 3.6 passes per run).
- 2026-11-27: evals use `--attention lean` with `--eval-batch-size 5`; LiveCodeBench release_v6
  through April 2025, 341 problems (the plan's 361 selects all 341).
- 2026-11-27 11:35: pilot stopped (`full-s0` at step 44, discarded).
- 2026-11-29 00:35: finish seed 0 (then estimated 23:00 2026-11-29; now about 05:00 2026-11-30) and decide on seed 1 then; seed 1
  stays queued behind it and runs unless Philip cancels it.
- 2026-11-29 12:22: queue `ct` held (pueue pause --wait) on Philip's ask; the running
  `moe-s0` eval stops once HumanEval+ is scored (GPU lent to ShaderLOD's visual review).
  Do not resume when ShaderLOD finishes; Philip restarts it himself. On restart: re-queue
  `moe-s0`'s eval (resumes at LiveCodeBench), then `sft-s0` grow, `lora-s0`, seed 1.
- 2026-11-28 about 07:45: adopt fp16 training and graph decode for every remaining run; the
  pilot continues as `pilot-0p6b-8k-fp16`. The bf16 folder is kept until the report, then deleted.

### Open decisions

1. **Prompt tokens' mode**: currently `think`; the alternative is `answer`.
2. **`lora` trainables**: base MLP frozen, trunk and LoRA trainable.
3. **`moe` top-k**: 2 (as in BTX); top-1 would need the router probability as the weight.

The data question is settled for the pilot (complete rows, natural mix), but `code` gets 0.39% of
loss tokens, so the `full` arm's code MLPs learn from about 2,500 tokens per step on the 60% of
steps that have any. Adam's per-weight scaling means they still move at about the learning
rate on those steps; measure per-mode weight movement once `full-s0` exists.

## Next

- 2026-12-02: the head-to-head at this budget cannot test the idea. A 1,000-step run is about
  41M tokens; `full` adds about 530M parameters, whose answer MLPs see about 5M tokens and code
  MLPs about 35k distinct tokens. A fresh-data rerun would only show whether the overfitting
  goes away. Do not rerun seed 1 on the old slice.
- 2026-12-02 (Philip, go): a 12-hour real-scale single-mode upgrade test on the 5080 only
  (released from BitDraft for it; no 2080 Ti use, so seed 0's leftovers wait). Train only the `code` MLPs (loss on all tokens,
  per the toy result) on code-heavy rows, against a plain fine-tune of all MLPs on the same
  rows; judge by held-out loss on think and math (should not move for the mode upgrade) and
  HumanEval+ and LiveCodeBench. First count code tokens per step on CPU and time the 5080 for
  10 minutes; if code is too thin, upgrade the `answer` mode on math instead. The
  head-to-head is written up as data-starved.
- Seed 0 finishes about 2026-11-29 evening (training about 4 h per arm, evals about 5 to 7 h).
  Early comparison: held-out loss by segment for `full-s0` and `moe-s0` against `sft-s0`, then
  their benchmark margins. Queue seed 1 the same way once seed 0 is through.
- Open: whether the code-mode data starvation needs a design change (about 35k code tokens per
  run; even complete code rows are 2.85% code tokens), and whether to add a third seed (continue
  odds at a true 2-point gap 69% to 86%, about 36 GPU-hours).
- Disposal: `~/ct-overnight/artifacts/{fp16-check,graph-check}` (raw logs and two converted base
  checkpoints, about 5 GB): delete once `full-s0` and `moe-s0` evals have run on graph decode;
  the bf16 pilot folder and `sft-s0/eval-auto-oom-20261127` once the report is written.
