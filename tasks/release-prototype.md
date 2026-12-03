# Release prototype: single-mode upgrades on Qwen3

## Goal

Plan, then build, a released mode model (Hugging Face model, GitHub repo, maybe a paper) whose
claim is the [code-mode upgrade](../results/code-mode-upgrade/result.md) result at a useful size:
one mode can be upgraded (code, writing) without damaging the others, where a fair plain
fine-tune does damage them.

## Authorized

- 2026-12-02: planning.
- 2026-12-03 about 02:00 (Philip, "go for this all", on the 5080, which AGENTS.md otherwise
  reserves for BitDraft; its queue was empty): overnight plumbing (dev checks, resume, eval
  fixes, LoRA merge, overlap scan) and a 4B LoRA screening on the 5080: base, code-mode LoRA,
  the same LoRA merged, a plain single-LoRA fine-tune; plus a writing-LoRA sanity check on
  sourced human answers. The writing direction is not decided by this. The full-MLP 4B version
  needs a 40 GB or larger GPU and is not run.

## Done when

- The plan below is settled with Philip and recorded with dates.
- Screening at 0.6B, the comparison and the release model are run under their own gos and
  written up with close-results.

## State

Owner: the thread "Mode-Swapping Release Prototype" (2026-12-02). Code on `cloud/moe-fix`;
the 5080 checkout is on that branch again (it had been moved back to `main`).

Decisions (Philip, 2026-12-02):

- Four versions: full MLP mode swap, LoRA mode swap, the same per-mode LoRAs merged into one
  static model, and a plain fine-tune with replay of the base model's own answers.
- Release: Hugging Face model and GitHub repo; a paper is optional.
- Working size: Qwen3-4B for the comparison and release; 0.6B on the 5080 for screening.
  Compute for 4B is open (Google AI Ultra's Colab units are being considered, not bought).
- Modes stay `think`, `code`, `answer`. `think` stays frozen in the core comparison (its
  measure is "unchanged"); a shorter-thinking `think` upgrade is optional; RL is out of scope.
- Data amounts and steps are set by screening runs, not fixed up front.
- Eval fixes before release numbers: Qwen's thinking-mode sampling with several samples per
  problem instead of greedy; a 32k new-token cap with cap hits reported; fair baselines
  (learning-rate sweep, self-distilled replay, stop at the best validation point).
- Two eval layers: small dev checks during training guide when to stop; final numbers come
  from third-party benchmarks only, never trained on. No AI judge in the dev checks.
- Writing: blind human ratings (Philip and a few others, about 100 pairs) are the deciding
  measure. AI detectors (Pangram, GPTZero) are measured, never trained on; judged chat
  benchmarks and IFEval are a helpfulness floor. Style is chosen by looking at examples first.
- Writing scope (2026-12-03): general writing plus technical writing, the range of talking to
  a model in a coding harness.

Built overnight (2026-12-03, committed, CPU tests pass):

- Dev checks during training (`devcheck`, `--dev`, `--dev-loss`), resume (`--save-every`,
  `--resume`), single-LoRA baseline routing (`--route-all`), `tools/merge_lora.py`, sampling
  in graph decode, `evals.run --samples N`, `writing_data` (StackExchange answers),
  `tools/write_samples.py`, `tools/overlap.py`. See [design](../docs/design.md#training-chained_transformertrainpy).
- Dev set `artifacts/dev/v1` (50 MATH-train, 50 OCI shard-48 tasks naming their function,
  16 thinking prompts) and `v1-chat` (plus 48 held-out StackExchange questions). Base
  Qwen3-4B on v1: math 74%, code 84%, think 100%; a check takes 2.5 minutes.
- Writing slice `artifacts/data/se-writing`: 12,213 top-voted (top 15% by score, 300 to 2,500
  characters, at most 40% code, no images) answers from 8 technical and 8 general
  StackExchange sites, rendered as markdown with empty thinking; 96 held-out questions
  (48 dev, 48 eval). CC BY-SA; sources listed in `train_sources.jsonl`.

### 4B LoRA screening (running 2026-12-03, pueue `ct`, jobwatch)

Preflight:

- Question: at 4B with LoRA, does a code-mode upgrade keep its code gain while leaving math
  and thinking alone, and does a plain single LoRA on the same rows damage them?
- Decision-changing result: mode LoRA HumanEval+ (no thinking) within 2 points of the plain
  LoRA's gain, MATH500 (no thinking) within 1 point of base, while the plain LoRA loses 3 or
  more MATH500 points. If the plain LoRA does not lose, LoRA at 4B forgets too little for the
  idea to show on this data, and the comparison needs harder interference (thinking-mode
  code, replay-free longer training) or full fine-tunes.
- Preconditions checked: the code LoRA touches nothing before the first code token (bit-equal
  logits at think positions after training, 2026-12-03); dev code checks pass 84% on base
  (they catch damage, not gains; held-out code loss 0.535 shows gains); 4B LoRA trains at
  13.5 s per 64-row step, 9.9 GB peak; the merge reproduces mode-routed logits exactly in
  fp32 (test).
- Ceiling: about 1,800 training tokens/s against an estimated 6,000: one ~280-token row per
  micro-batch, no packing. Accepted for this screening; packing before longer runs.
- Kill: training loss above 0.6 after step 50, or dev math accuracy for the mode LoRA more
  than 10 points below base (a routing bug).
- Settings: 30,016 OCI rows (469 steps x 64, a third of the 0.6B run's 90k), lr 2e-4, warmup
  20, cosine, rank 64, seed 0, one seed. Same rows and settings for the plain LoRA. Evals:
  HumanEval+ (164) and MATH500 (500) without thinking, greedy, 4,096 cap, graph decode;
  HumanEval+ with thinking (Qwen sampling, 8,192 cap) for base and mode LoRA.
- Limits accepted for a screening: one seed, untuned learning rate, greedy no-thinking evals.

Queue (in order, as of 06:25): `r4b-eval-base-r6`, `r4b-eval-modelora-r6` (mode LoRA, then
merged), `r4b-eval-plain-r6`, `r4b-train-writing-r6` (answer LoRA, one pass over 12,213 rows,
381 x 32), `r4b-eval-writing-r6` (guards plus sampled chat answers with and without thinking
for base and writing LoRA), `r4b-think-code-r6` (HumanEval+ with thinking, 80 problems,
6,144 cap, base and mode LoRA). Outputs in `artifacts/r4b/` (checkpoints about 8.5 GB each):
keep until the screening is written up.

Eval settings, changed 06:10 after three out-of-memory failures at 4B: batch fixed at 10
(automatic sizing ran to its budget and fragmentation took the rest), no-thinking cap 2,048
with `--stop-loops`, MATH500 on the fixed 250-problem sample, HumanEval+ all 164. A 4,096 cap
at batch 6 took about 9.5 s per MATH500 problem, held up by a few runaway answers. Every
model uses the same settings.

- Mode LoRA trained 02:22 to 04:18: held-out code loss 0.590 to 0.119 (0.136 by step 100,
  then nearly flat); answer-position loss bit-identical to base; dev math 74% to 70% (2 of 50),
  code 84% to 82%, thinking 100%.
- Plain single LoRA trained 04:20 to 05:47 (9.4 s per step), final loss 0.13 against the mode
  LoRA's 0.26 (the plain LoRA also fits prompt and answer tokens).
- Evals ran out of GPU memory three times (base, mode LoRA, plain): first in prompt processing,
  where the automatic batch size ignored 4B MLP activations (fixed: `prefill_reserve`), then
  from captured-graph pools and fragmentation (fixed: release graph memory between refill
  calls; fixed batch size), and finally because `expandable_segments` never applied: CUDA starts
  during imports, before `configure_allocator` set the variable (fixed: set it at runtime too).
- Results (07:15; no thinking, greedy; HumanEval+ 164, MATH500 fixed 250; paired SE):
  base 62.2 / 79.6; mode LoRA 66.5 (+4.3, SE 3.6) / 81.2 (+1.6, SE 1.7); the same LoRA merged
  64.0 (+1.8, SE 3.9) / 71.2 (-8.4, SE 2.7); plain single LoRA 68.3 (+6.1, SE 3.9) / 4.8
  (-74.8, SE 2.8; 99.6% of its math answers contain a code fence). The preflight's
  decision-changing result is met on one seed: the mode upgrade keeps math, the plain LoRA
  destroys it, and merging the mode LoRA (no switching) costs 8.4 math points. Mode-LoRA
  MATH500 ran at batch 8 (memory check), the others at 10; greedy batch noise is a few flips.
- Bug found: the plain run's dev checks showed math 74%, no fences, because dev generation
  and held-out loss re-applied mode routing to a `--route-all` model. Fixed (`Routing.force`,
  committed); the plain run's dev checks and dev held-out loss are invalid, its final evals
  (on the merged plain checkpoint) are not affected.
- Writing LoRA (answer mode, one pass over 12,213 StackExchange answers, lr 2e-4) trained
  07:15 to 08:31. It removes the model's habits completely (sampled, 48 held-out questions:
  bold 60 to 0.4 per 1,000 words, headers 100% to 0%, stock openers 17% to 0%, length 639 to
  193 words without thinking, 724 to 292 with), but it also takes on the forum persona: it
  comments on requests instead of doing them, invents personal experience ("I've been through
  two PhDs"), states wrong facts, rarely boxes math, and loops under greedy decoding. No
  thinking (answer mode does all the work there): HumanEval+ 21.3 (-40.9), MATH500 51.6
  (-28.0); dev checks had already dropped by step 75. With thinking, the untouched thinking is
  correct but the answer LoRA ignores or garbles it: it was trained only after empty thinking,
  as the 0.6B code upgrade was. Blind sheet for Philip:
  https://claude.ai/artifact/GFD6i2yBYPv5sRoANTpEZ2. Thinking-mode guards (`r4b-think-evals`)
  running.

Open:

- Final benchmark list at 4B (proposal: AIME 2025, LiveCodeBench problems after Qwen3's
  release, IFEval, plus MATH500 and HumanEval+ as no-harm checks) and the writing benchmark.
- What "personable" means; Philip reviews the voices sheet
  (https://claude.ai/artifact/FJvJW97bgFyFLTTReBdPgw) and the writing-LoRA samples.
- Packing rows per micro-batch before longer runs; 4B shape configs.

## Next

Act on the queue's wakes; write up the screening and the writing samples for Philip.
