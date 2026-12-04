# From the same thinking, the code-mode LoRA writes no better code than base Qwen3-4B

**Conclusion.** Given base Qwen3-4B's own thinking, cut just before its first code fence, base
and the 4B code-mode LoRA (`artifacts/r4b/modelora`) finish the answer about equally well:
over 70 HumanEval+ prefixes and 8 samples each, base passes 90.0% and the LoRA 88.4% (-1.6,
bootstrap 95% interval -4.1 to -0.2 percentage points; 4 tasks worse, none better). On the 7
prefixes whose original answer reached code and failed on its merits, both models fail all 8
samples: once the thinking has settled on a wrong approach, neither model's code repairs it. The
LoRA's apparent repair of four failed answers (4.5% to 35.2% on the 11 failures, +4.2 points of
80) came from grading. Base adds a trailing "example usage" block after its solution and the
HumanEval+ scorer graded the last block. Graded on the block that defines the function, those
four tasks pass for both models.

| Prefixes (8 samples each) | Base | Code-mode LoRA | Tasks better / worse |
| --- | ---: | ---: | ---: |
| original answer passed (59) | 100.0% | 98.3% | 0 / 3 |
| original answer failed after reaching code (11) | 36.4% | 35.2% | 0 / 1 |
| all 70 | 90.0% | 88.4% | 0 / 4 |
| all 70, scored on the last block (as run) | 83.6% | 88.4% | 9 / 2 |

Both models open a fence right away in about 96% of continuations (base 96.1%, LoRA 95.4%; the
rest write a line of prose first). No continuation hit the 2,048-token cap, and none returned
to thinking: in all 80 saved answers the first fence comes after `</think>`, so this test cannot
measure code inside thinking or a return from code to thinking. The 10 answers without a fence
all hit the 6,144-token cap inside thinking.

**What it means.** Stage 2 asked whether thinking-mode code has room for a code-mode upgrade.
From these prefixes it has almost none at 4B. Of the 80 saved answers, 69 pass when graded
fairly, 4 never reach code within the cap, and 7 reach code with a wrong plan that no
continuation rescued. The ceiling for a code-only upgrade after thinking is those 7 (8.75
points), and the current LoRA recovers none of them. Gains in thinking-mode code would have to
come from the thinking or from the cap, not from the code MLPs after thinking. The grading fix
also reverses the earlier no-thinking HumanEval+ gains (see the corrections in
[code-mode upgrade](../code-mode-upgrade/result.md) and
[4B LoRA screening](../lora-4b-screening/result.md)).

**Conditions.** RTX 5080, bf16, graph decode, lean attention, refill batches (auto, 16 rows),
loop stopping; sampling at temperature 0.6, top-p 0.95, top-k 20; 8 samples per prefix; cap
2,048 new tokens. Prefixes: the first fence-opening line in each saved answer from
`artifacts/r4b/eval-think/base/humanevalplus/responses.jsonl` (HumanEval+ 80-problem sample,
thinking on, 6,144 cap); the assistant turn continues the prefix text after the chat template
(`evals.run --prefixes`), re-tokenized identically for both models. Scoring: evalplus 0.3.1,
HumanEval+ base and plus tests, on prefix plus continuation. Corrected grading: the last Python
block defining the entry point (`evals/humanevalplus.py` since dd68298), applied with
`--score-only` to copies of the same responses. Code: runs started at 509e089 with the
`--prefixes` change uncommitted, committed unchanged as d93961d. Reports:
`python -m tools.reach_report`.

**Limitations.** One model pair, one prefix set from one base sample per problem, 80 problems
(HumanEval+ was inspected in the 4B screening). Intervals bootstrap over tasks, not samples; 70
tasks is small and the "worse" side rests on 4 tasks (HumanEval/67 drops from 8/8 to 2/8). The
prefixes come from base, so they favor base's continuation style; prefixes from the LoRA's own
thinking were not tested (its thinking MLPs are base's, so they differ only by sampling).

**Decision.** Discard the plan to build thinking-then-code data for a code-only upgrade on this
evidence: the measured room after thinking is 7 problems and the upgrade recovers none. Revise
Stage 2 toward what limits thinking-mode code (wrong plans, cap hits) before more code-MLP
training.

**Disposition.** Evidence: [summary.json](summary.json) (per-task pass counts under both
gradings, group statistics, settings, model paths, git state). Raw outputs on the 5080:
`artifacts/reach/` (prefixes, both runs' responses and scores, about 20 MB) and the regraded
copies under `artifacts/rescore-defblock/reach/`, kept until Philip has read this result, then
deletable; the `modelora` checkpoint is kept as instructed (candidate for later checks).
