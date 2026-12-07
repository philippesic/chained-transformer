# 0.6B trained on its own verified code answers improves on the bank's problems but not on HumanEval+ or MBPP+

**Conclusion.** Qwen3-0.6B trained on 8,192 of its own test-passing answers from the code
prompt bank (one row per problem, one pass) solves more of the bank's held-out problems, whether
only the code MLPs are trained (routed, +5.7 points) or every weight with self-replay (plain,
+6.9). Neither gain reaches the pre-registered endpoint, no-thinking HumanEval+ and MBPP+ (542
problems, 4 samples): routed +0.5 (95% CI -1.6 to 2.6), plain +1.1 (-1.1 to 3.3), against a
+6 bar. Routed left everything outside code unchanged by construction. Plain shortened its
thinking about fivefold and lost 16.8 points on MATH500 with thinking, which the replay set
itself probably taught. The B5 go condition is not met.

| | Routed (`full --only-mode code`, lr 3e-5) | Plain (`sft` + replay, lr 1e-5) |
| --- | ---: | ---: |
| Primary: HumanEval+ and MBPP+, no thinking (base 38.3) | +0.5 (-1.6 to 2.6) | +1.1 (-1.1 to 3.3) |
| HumanEval+ (base 36.7) | +3.2 (-1.1 to 7.5) | 0.0 (-4.2 to 4.2) |
| MBPP+ (base 39.0) | -0.7 (-3.1 to 1.8) | +1.6 (-1.0 to 4.1) |
| Bank held-out, 732 problems in unseen families (base 51.0) | +5.7 (4.3 to 7.2) | +6.9 (5.6 to 8.2) |
| Bank dev, 317 problems (selection set; base 54.3) | +5.3 (3.5 to 7.0) | +5.7 (3.9 to 7.4) |
| MATH500 dev, no thinking, greedy (base 54.4) | +2.4 (-4.1 to 8.9) | -4.8 (-13.1 to 3.5) |
| MATH500 dev, thinking, greedy (base 64.8) | -2.4 (-6.5 to 1.7) | -16.8 (-24.7 to -8.9) |
| HumanEval+, thinking, greedy (base 42.1) | -1.2 (-6.8 to 4.4) | -3.0 (-11.6 to 5.5) |
| Mean thinking-mode MATH500 answer (base 4,407 tokens) | 4,612 | 887 |

Gains are paired per problem (averaged over forms and samples) with 95% normal intervals.
Plain minus routed on the bank held-out: +1.2 (0.0 to 2.4).

**Interpretation.**

- *The gain is real but local.* Both arms gain in every prompt form on the bank's held-out
  families (routed: stub +4.3, assert example +5.8, docstring +4.1, prose +4.7, unnamed +8.0,
  bug fix +13.3; plain +6.5 to +11.9). The assert-example and docstring forms mimic MBPP and
  HumanEval. Still, the benchmarks move in both directions about equally: routed newly solves 33
  benchmark problems and loses 47.
- *Weak bank tests don't explain it.* The bank's tests are written by Qwen3-14B, and the
  benchmarks' stricter "plus" tests could have exposed answers that only pass easy cases. But
  the gap between basic and plus pass rates is unchanged (MBPP+: base 6.3, routed 5.5, plain
  6.7 points).
- *The bank's distribution differs from the benchmarks'.* The bank's held-out shares sources
  (Exercism, OCI `generic`, self-oss-instruct) and its test writer with the training rows. The
  benchmarks are harder for base (38% against 51%) and in a different style. The earlier
  self-answer test (2,048 Exercism rows) showed the same pattern: +6.3 in-distribution, -1.2 on
  HumanEval+.
- *Routed is unchanged outside code.* The routed checkpoint's trunk and thinking and answer
  MLPs are bit-identical to base, and no MATH500 answer contains a code token. Yet 103 of 125
  greedy math answers differ from base, because the mode checkpoint runs a different kernel path
  and greedy decoding diverges numerically. So routed's retention intervals measure decode noise,
  about ±4 points at 125 problems. A 3-point retention margin can't be resolved at this size; it
  needs a mode-path control (base with surgery, zero updates) or more problems.
- *Plain's thinking damage is probably the replay set's doing.* The replay was matched by rows,
  not tokens: 4.87M replay answer tokens against 2.19M target, 69% of plain's loss. Its thinking
  rows answered oasst2 chat prompts and kept only finished answers under 3,500 tokens, averaging
  910 tokens. Plain learned that length: thinking-mode MATH500 answers fell from 4,407 tokens to
  887, cap hits from 39 to 5, and HumanEval+ thinking answers from 3,650 to 415. This is a
  property of this replay, not of plain fine-tuning in general. The comparative claim stays
  unresolved.

**Conditions.** RTX 5080, bf16, seed 0.
- Target rows: `artifacts/b5/slice-target`, one row per problem from code bank stage 1
  (manifest `docs/data/code-bank-stage1.json`): 8,192 rows, 2.19M answer tokens; forms stub
  1,959, prose named 1,787, assert example 1,774, docstring 1,750, bug fix 515, unnamed 407.
  Every row passes all its accept and verify tests.
- Routed: 256 steps x 32 rows.
- Plain: 512 steps x 32 rows of target plus 8,192 replay rows (base 0.6B on decontaminated
  English oasst2 first turns, 4,096 with thinking, 4,096 without).
- Training settings: warmup 10, cosine, 8-bit AdamW, sequence length 4,096.
- Learning-rate grid, dev gain, routed: 3e-5 +5.3, 1e-4 +4.5, 3e-4 +0.9. Plain: 3e-6 +3.4,
  1e-5 +5.7, 3e-5 +4.7. Routed's choice is at the grid's low edge.
- Dev and held-out: the bank's family-disjoint splits; tests by Qwen3-14B, validated against
  each source's reference answer; every applicable form rendered; graded on all tests
  (`evals/codebank.py`).
- Primary: `evals.run`, 4 samples (temperature 0.7, top-p 0.8, top-k 20), 4,096-token cap.
  Retention: greedy, MATH500 dev split (125), HumanEval+ with thinking, 8,192-token cap.
- Code at 3d30808 to 5577f09, clean. Later commits changed only `tools/b5.py` and records.
  Preflight and run notes: `tasks/release-prototype.md` (Preflight: B5 pilot).

**Limitations.**
- One seed, and one replay design that was neither tuned nor matched by tokens.
- The primary endpoint uses HumanEval+, which this project has inspected before (dev only).
- The bank's held-out shares its test writer and sources with training.
- Retention for the routed arm is resolved structurally, not by measurement.
- Untested: LiveCodeBench and Code2Bench; thinking-mode code beyond HumanEval+; a second round
  resampled from the trained model.

**Decision.** Revise. Self-answers on this bank sharpen 0.6B on bank-like problems with no
damage under routing, but the release's code endpoint does not move. The B5 go fails. Before
more code training, the open question is why no gain transfers, and Philip chooses among:
- benchmark-like problems in the bank;
- answers from a stronger model, verified on the same bank;
- a different code endpoint.

The plain arm's replay needs redesign (replay matched to the target's tokens, thinking lengths
matched to base on reasoning prompts) before any comparative claim.

**Disposition.**
- Evidence: [summary.json](summary.json), regenerated with
  `uv run --no-sync python -m tools.b5 summary`; run scripts in [scripts](scripts/).
- Raw outputs stay in `artifacts/b5/` (3.6 GB): the chosen checkpoints `runs/routed-3e-5/model`
  and `runs/plain-1e-5/model`, all responses and scores, the slices and replay answers. They are
  kept for the follow-up Philip picks (replay redesign, second round, transfer analysis) and
  deleted when that follow-up closes.
- The four unselected checkpoints were deleted after scoring. Each rebuilds in 10 to 20 minutes
  with `bash results/b5-pilot/scripts/arm.sh ARM LR` (same seed; bitwise replay not guaranteed).
