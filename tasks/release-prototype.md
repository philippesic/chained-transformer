# Release prototype: single-mode upgrades on Qwen3

## Goal

Plan, then build, a released mode model (Hugging Face model, GitHub repo, maybe a paper) whose
claim is the [code-mode upgrade](../results/code-mode-upgrade/result.md) result at a useful size:
one mode can be upgraded (code, writing) without damaging the others, where a fair plain
fine-tune does damage them.

## Authorized

Planning only (2026-12-02). No GPU runs or code changes for this task yet.

## Done when

- The plan below is settled with Philip and recorded with dates.
- Screening at 0.6B, the comparison and the release model are run under their own gos and
  written up with close-results.

## State

Owner: the thread "Mode-Swapping Release Prototype" (2026-12-02). Discussion in progress.

Decisions (Philip, 2026-12-02):

- Four versions: full MLP mode swap, LoRA mode swap, the same per-mode LoRAs merged into one
  static model, and a plain fine-tune with replay of the base model's own answers.
- Release: Hugging Face model and GitHub repo; a paper is optional.
- Working size: Qwen3-4B for the comparison and release; 0.6B on the 5080 for screening.
  Compute for 4B is open (Google AI Ultra's Colab units are being considered, not bought).
- Modes stay `think`, `code`, `answer`. `think` stays frozen in the core comparison (its
  measure is "unchanged"); a shorter-thinking `think` upgrade is optional; RL is out of scope.
- Data amounts and steps are set by screening runs (e.g. `code` at 1x, 3x, 10x fresh data,
  benchmarked along the way), not fixed up front.
- Eval fixes before release numbers: Qwen's thinking-mode sampling with several samples per
  problem instead of greedy; a 32k new-token cap with cap hits reported; fair baselines
  (learning-rate sweep, self-distilled replay, stop at the best validation point).
- Two eval layers: small dev checks during training guide when to stop; final numbers come
  from third-party benchmarks only, never trained on. No AI judge in the dev checks.
- Writing: blind human ratings (Philip and a few others, about 100 pairs) are the deciding
  measure. AI detectors (Pangram, GPTZero) are measured, never trained on; judged chat
  benchmarks and IFEval are a helpfulness floor. Style is chosen by looking at examples first.

Open:

- Final benchmark list at 4B (proposal: AIME 2025, LiveCodeBench problems after Qwen3's
  release, IFEval, plus MATH500 and HumanEval+ as no-harm checks) and the writing benchmark.
- What "personable" means. Proposal: human-written replies only (never another model's
  output), optionally a second stage preferring the human reply over the model's own. A blind
  sheet of 9 random replies from No Robots, Dolly and OpenAssistant against Qwen3-4B's answers
  went to Philip on 2026-12-02 (https://claude.ai/artifact/9kfnpc4bWsdqCdRrx1f1Da); his
  picks steer the data source.
- Dev-check sets, which must be disjoint from the final benchmarks.
- Missing plumbing: dev checks during training, mid-run resume, 4B configs, the LoRA merge,
  a decontamination check of training data against the benchmarks.

## Next

Philip's picks on the writing sheet, then the writing data source, the dev-check sets and the
final benchmark list. Qwen3-4B weights now sit in the 5080's Hugging Face cache (about 8 GB),
kept for this task.
