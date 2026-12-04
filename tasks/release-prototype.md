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

- 2026-12-03 afternoon (Philip): BitDraft is done; the 5080 belongs to this project from now
  on. Remaining issues are taken one at a time before new runs.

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

### 4B LoRA screening (closed 2026-12-03)

Result: [lora-4b-screening](../results/lora-4b-screening/result.md). The preflight's
decision-changing result was met on one seed: the code-mode LoRA kept math (MATH500 79.6 to
81.2 without thinking) while the plain LoRA on the same rows destroyed it (4.8), and merging
the mode LoRA into every token cost 8.4 points. The writing LoRA (StackExchange answers) removed
the formatting habits but broke tasks; it needs answer rows written after real thinking that
still complete the task, in an assistant register.

Lessons for later runs: set `expandable_segments` at runtime (CUDA starts during imports);
budget prefill activations in eval batch sizing; `--route-all` runs need `Routing.force`
(fixed) or their dev checks measure the routed model; thinking-mode MATH500 at a 6,144 cap
takes about 65 minutes per 100 problems at 4B and leaves 30% unfinished.

Retained in `artifacts/r4b/` (24 GB) for the next-run decision: the three LoRA checkpoints
(`modelora`, `plainlora`, `writing`, 8 GB each), eval responses, writing samples, logs. Delete
the checkpoints once Philip picks the next runs, unless one is reused (`modelora` as a release
candidate or a thinking-mode MATH500 check). Merged models were deleted (rebuild with
`tools/merge_lora.py`).

Not merged: `feat/microbatch` (worktree `/home/philip/ct-microbatch`, a0f3ba6): several rows
per micro-batch (`--rows-per-micro`), CPU-tested, GPU speedup not measured.

Open:

- Final benchmark list at 4B (proposal: AIME 2025, LiveCodeBench problems after Qwen3's
  release, IFEval, plus MATH500 and HumanEval+ as no-harm checks) and the writing benchmark.
- What "personable" means; Philip reviews the voices sheet
  (https://claude.ai/artifact/FJvJW97bgFyFLTTReBdPgw) and the writing-LoRA samples.
- Packing rows per micro-batch before longer runs; 4B shape configs.

## Next

Waiting on Philip (2026-12-03): rate the writing blind sheet; choose the next runs. Proposed: a
0.6B LoRA against the full-MLP run on the same 90k rows (LoRA vs MLP swap, about 2 to 3 hours
on the 5080); measure and merge `feat/microbatch` before longer runs; rebuild the writing data
(answers after real thinking that complete the task).
