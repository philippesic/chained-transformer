# What would justify switching?

A Writer is useful if readers prefer its answers and it preserves technical ability
at a level of writing quality where simpler methods lose it. Keeping the original
weights frozen only guarantees that we never update them. A bad explanation can
misstate a result, introduce a bug in a later code block or derail the next turn.

## Compare four answers to each prompt

| Condition | What changes | What we learn |
|---|---|---|
| Base | Original Qwen3, adapter bypassed | Starting quality and accuracy |
| Writer | Adapter trained and used on visible prose after thinking | Candidate |
| Static | Exact Writer checkpoint active everywhere, including the prompt | Value of switching with weights held fixed |
| Plain | Separate adapter trained and used everywhere | Whether ordinary adaptation can do as well |

Static applies the same update on every token. This avoids rounding from rewriting
the underlying weights. Plain and Writer start identically and see the same edits
with the full original reasoning. Both can replay preserved code and tool calls and
penalize drift from the base model's predictions. Plain also gets these safeguards
on reasoning, where Writer is already bypassed. [Each span has its own weight
in the loss](design.md#what-is-learned).
The [B5 pilot](../results/b5-pilot/result.md) used much shorter reasoning for replay.
That makes its plain baseline a poor estimate of what a well-tuned one can do.

## First pilot, proposed

1. **Set the writing target with people.** Review about 20 examples with Philip.
   Use the same underlying task in two natural phrasings. Check that the expert prompt
   hasn't quietly added a requirement that changes the problem. Include everyday
   explanations, code, quantitative answers and explicit formatting requests.
   Hold out edits for auditing the rewriter. Keep good originals unchanged.
2. **Establish data quality.** Start with verified Qwen3-4B answers with thinking
   enabled. Copy the reasoning exactly. Edit only the prose, preserving facts,
   commands, code and results. Check source permission and split by underlying task
   before rewriting. Audit omissions, invented experience and contradictions by hand.
   Reject training overlap with benchmarks. See the [source ledger](data-licences.md).
3. **Test sensitivity before spending.** Give the blind rubric clear improvements,
   attractive wrong answers, identical pairs and the old failed writing samples if
   recoverable. Reject a rubric that rewards the old failure. Measure cap hits,
   memory and time on representative lengths. Size comparisons from observed paired
   disagreement, grouping both audiences and repeated samples by underlying task.
   If the test cannot resolve the chosen margins, redesign it before a long run.
4. **Start small.** Train a single Writer on Qwen3-4B and a matched plain control.
   Begin with supervised edits and query/output plus feed-forward adapters. Check
   failures before expanding to preference training or more layers. Tune each method
   with equal opportunity on development tasks. Compare several training strengths
   at similar blind preference, so a gentler update cannot masquerade as a routing win.
   The default CLI settings exercise the workflow. They are not selected hyperparameters.

## Score the answers

- **Reader benefit.** Show all distinct answers to a prompt once in random order.
  Check each for correctness, completeness and compliance. Rank usable answers by
  how well they help this reader act, allowing ties. Compare each condition with
  base. A usable answer beats a failure. Two failures or a tie earn half credit
  each. Report failures and preference by audience. Review fixed reasoning and
  end-to-end answers on separate ballots. Final ratings need fresh, independently
  generated answers, with Philip's ratings reported separately.
- **Faithful handoff.** Continue the same verified reasoning for each condition.
  Flag altered protected blocks, missing literals and wrong exact answers.
  These guards cannot establish factual correctness. Review the text as well.
- **End to end.** Generate from the user prompt, count timeouts and missing answers
  as failures, and check math, executable code, instructions and follow-ups separately.
  A good handoff score cannot compensate for broken reasoning or a failed task.
  Measure truncation, reasoning length and actual adapter activity. Use matched
  sampling and repeated draws for final results. The current greedy runner is diagnostic.
- **Keep tests independent.** The [frozen splits](../evals/data/benchmark-splits.json)
  reserve unseen tasks. HumanEval+ has been inspected and is development only.
  Select an untouched executable code test before a final claim. Do not tune on final IDs.

## Decision before scaling

Proposed starting thresholds, subject to the sensitivity check above. With 100 fresh
tasks in both phrasings, require the lower end of a task-grouped 95% interval for
Writer preference over base to exceed 50%. A single task with two phrasings counts
as one independent task. For each technical outcome require the paired lower bound
on the change from base to exceed −5 percentage points. Freeze margins, sample sizes,
sampling settings and the acceptable writing-quality match before opening final results.

Claim a switching advantage only if equally preferred plain and static controls clearly
lose technical accuracy (upper bound below the damage margin). Prefer the simpler
method if it matches both goals. Stop if the Writer cannot improve communication
or breaks correctness. Overlapping uncertainty or incomparable writing quality
leaves the comparison unresolved. Defer serving, multiple voices and larger models.

## What already exists

[Staged Decoding](https://arxiv.org/abs/2602.24210) is the closest comparison.
It separates reasoning and answering with adapters for instruction following and
privacy, and reports trade-offs in task utility. [Activated LoRA in PEFT](https://github.com/huggingface/peft/pull/2609)
and its [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/discussions/15213)
cover an adapter activated after an invocation sequence with a reusable base prefix.
Our experiment asks about reader benefit and repeated switching around technical
content. Switching itself is established prior work.
