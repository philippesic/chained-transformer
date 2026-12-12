# Writer data ledger

As of 2026-12-11, the only inputs approved for the Writer rehearsal are the
[four synthetic examples](../examples/pairs.jsonl). They exercise the workflow.
No real training set has been admitted.

| Material | Decision |
|---|---|
| Earlier edits and Qwen drafts | Keep private. Verify the prompt source, model snapshot, thinking and task split before reuse. Keep the eight reserved audit tasks out of tuning. |
| New prompts and rewrites | Pending review. Regenerating an answer leaves the prompt's rights unchanged. |
| Benchmarks, including retired sets | Evaluation only. Preserve [split reservations](../evals/data/benchmark-splits.json) and check for training overlap. |

For each admitted source record the intended use, provenance, revision, file
hashes, permissions, attribution and exclusions. Link the manifest from each
row's `source`. Release training requires permissive terms, known provenance
and no known third-party claim. Carry attribution into the release data card.

The [December 3 audit](../results/data-licences.md) records the earlier
code and writing experiments, including exclusions and unresolved decisions.
Recheck the actual rows and current terms for any proposed reuse.
