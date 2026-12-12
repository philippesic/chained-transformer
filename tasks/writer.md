# Writer pilot

## Goal

Find out whether helping newcomers and experts act on the same result requires
switching adapters. See the [experiment and stopping rules](../docs/experiment.md).

## Authorized

2026-12-11 — Philip approved the restart, CPU rehearsals, focused engineering
cleanup and a short 5080 feasibility check. A pilot, rental, publication of
weights or resumption of the old code bank needs a separate decision.

## Done when

There is a reviewed set of writing examples and a fair pilot design with measured
cost and sensitivity. Record a go, revision or stop decision before larger runs.

## State

- 2026-12-03 — Philip chose audience adaptation, blind preference and a separate
  correctness check. Use his edits to calibrate an open-weight rewriter. Reserve
  held-out examples for audit. Formatting counts cannot decide a win.
- 2026-12-11 — The restart narrows the initial comparison to thinking enabled,
  a frozen Qwen3 Thinker and a prose-only Writer. The protocol incorporates the
  proposal at `artifacts/restart/proposal-thinker-writer-decoupling.md` on the
  2080 Ti. Keep the draft until the pilot scope is settled. [Earlier work and
  artifact locations](../results/history.md) remain available.
- 2026-12-11 — The engineering pass is complete on CPU. The Writer and Plain
  can train independently. Blind review ranks distinct answers and reports
  failures by audience. At `9a435b1`, 54 offline tests passed. All four current
  external grader integrations passed separately. Batched MATH500 generation
  with a one-token limit retained all 125 dev failures, with zero Writer calls
  and unchanged output on resume. Disposable outputs were removed.
- 2026-12-11 — Each arm completed one 4,096-token supervised step on CPU with
  synthetic reasoning and Qwen3-0.6B snapshot `c1899de289a04d12100db370d81485cdf75e47ca`.
  Both recorded 140 forward and 140 recomputed adapter calls with finite nonzero
  gradients. The earlier 48-token rehearsal at `e325561` capped all eight
  end-to-end answers. A longer diagnostic yielded no visible follow-up. There
  is no evidence of better writing or 4B GPU feasibility.
- 2026-12-11 — The 5080 was offline in T3, timed out over Tailscale and had no
  LAN route. No jobs pending. Its checkout and editing material remain unverified.
  Philip owns the writing target and pilot decision.

## Next

Review about 20 paired examples with Philip. When the 5080 is reachable, check
the prior 26-task editing set for provenance, thinking and prompt drift on tasks
13 and 23. Preserve the eight audit tasks. Test whether the rubric rejects fluent
mistakes. Measure realistic lengths and run the [short 4B check](../docs/development.md#short-5080-feasibility-check)
on the 5080 before proposing a training budget.
