# Findings

## What carries into the Writer study

The original work isolated changes to one part of an answer. It did not establish a
portable code gain. The [4B writing failure](results/lora-4b-screening/result.md),
[incorrect code grading](results/prefix-reachability/result.md) and [short replay
in B5](results/b5-pilot/result.md) explain why we check the whole answer, grade
actual solutions and match the original reasoning in both training conditions.
No human preference result exists for the new Writer.

## Earlier studies

[Historical source, paused work and artifacts](results/history.md) ·
[Evaluator controls and known limitations](results/eval-scorer-checks/result.md)

- [OpenThoughts3 slice composition](results/ot3-slice-composition/result.md) (2026-11-26):
  66% of traces lack `</think>`; even complete rows give `code` about 1% and `answer` about 4%
  of loss tokens.
- [Single-mode upgrade on a toy task](results/upgrade-demo/result.md) (2026-11-26, CPU toy):
  retraining only the `code` MLPs keeps thinking bit-identical, but with loss on code alone the
  frozen `answer` mode stops matching the new code; loss on all tokens recovers most of it.
- [Pilot `sft-s0` loss against the base](results/sft-loss-vs-base/result.md) (2026-11-27, CPU
  recomputation of a 2080 Ti run): on unseen rows the fine-tune is 0.157 nats per token below the
  base by the end of pass 1, two thirds of it gained in the first 20 steps; `code` tokens are
  0.39% of the loss and barely move.
- [First-eval rehearsal on CPU](results/first-eval-rehearsal/result.md) (2026-11-27, CPU only):
  train, save and eval run end to end for all four verdict arms; LiveCodeBench's window holds 166
  problems, not the planned 361, so a true 2-point gap continues 59.5% of the time, not 69%; the
  batch refill outgrew its memory budget and is fixed.
- [Eval decode cost](results/eval-decode-cost/result.md) (2026-11-27, CPU only, GPU gain
  unresolved): every decode step copies the whole KV cache, so step time grows with rows times
  padded width; a leaner path is 3.9 to 6.0 times faster per step on CPU with identical answers.
  A third of the base model's answers hit the 8,192-token cap, and none of the capped MATH500
  answers scored.
- [Mode probe](results/mode-probe/result.md) (2026-11-27, CPU): a linear probe on base hidden
  states separates think, code and answer positions with 80% balanced accuracy at layer 2 and
  about 90% from layer 12 on (33% baseline).
- [fp16 training and graph decoding on the 2080 Ti](results/turing-fp16-speed/result.md)
  (2026-11-28, 2080 Ti): Turing has no bf16 tensor cores; fp16 autocast trains `sft` 3.3 times
  faster with the same loss over 1,000 steps (held-out within 0.0006 nats), and CUDA-graph
  greedy decoding in fp16 runs the eval about 4 times faster.
- [Code-mode upgrade](results/code-mode-upgrade/result.md) (2026-12-02, 5080, one seed):
  retraining only the `code` MLPs on OpenCodeInstruct left all other behaviour unchanged, while
  the full fine-tune collapsed MATH500 from 53% to 8% and stopped thinking; reasoning replay only
  softened that (-14 points). Corrected 2026-12-04: the reported HumanEval+ gain (26% to 36%) was
  a grading artifact; graded fairly, base scores 40% and the upgrade 36% (-4.3, SE 3.7).
- [4B LoRA screening](results/lora-4b-screening/result.md) (2026-12-03, 5080, one seed): on
  Qwen3-4B a code-mode LoRA kept MATH500 (80% to 81%); a plain LoRA on the same rows collapsed MATH500 to 5%, and the same mode LoRA
  merged into every token cost 8 points. A writing LoRA on StackExchange answers removed the
  formatting habits but took a forum persona and broke tasks (HumanEval+ -54, with thinking -31).
  Corrected 2026-12-04: the code LoRA's reported HumanEval+ gain (+4.3) was a grading artifact;
  graded fairly it lost 8.5 points (SE 3.2), merged 11.0, plain 6.7.
- [Prefix reachability](results/prefix-reachability/result.md) (2026-12-04, 5080, 4B): from base
  Qwen3-4B's own thinking cut before the first code fence, the code-mode LoRA finishes no better
  than base (88.4% against 90.0% over 70 prefixes, 8 samples); the 7 answers that reached code
  with a wrong plan fail for both. Room for a code-only upgrade after thinking is about nil.
  HumanEval+ had graded trailing usage blocks instead of solutions; fixed, and two earlier
  results corrected.
- [B5 pilot: 0.6B on its own verified code answers](results/b5-pilot/result.md) (2026-12-07,
  5080, one seed): 8,192 self-answers from the code bank raise the bank's held-out problems
  (routed code mode +5.7, plain with replay +6.9) but not HumanEval+ and MBPP+ (+0.5 and +1.1
  against a +6 bar). Routed is bit-identical outside code; plain's thinking shrank fivefold
  (MATH500 with thinking -16.8), probably taught by its short-thinking replay set.
