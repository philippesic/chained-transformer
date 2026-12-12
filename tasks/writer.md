# Writer pilot

## Goal

Find out whether helping newcomers and experts act on the same result requires
switching adapters. See the [experiment and stopping rules](../docs/experiment.md).

## Authorized

2026-12-11 — Philip approved the repository restart and small workflow rehearsal.
That work is complete. No training campaign, rental, publication of model weights or
resumption of the old code bank. The proposed pilot awaits its own go.

2026-12-11 — Philip approved the focused cleanup, fair comparisons, reliable blind review
and a short 5080 feasibility check. No full training campaign.

## Done when

There is a reviewed set of writing examples and a fair pilot design with measured
cost and sensitivity. Record a go, revision or stop decision before larger runs.

## State

- 2026-12-11 — Codex is implementing the readiness changes on main. T3, Tailscale
  and LAN still cannot reach the 5080. CPU checks can proceed independently.

- 2026-12-03 — Philip chose audience adaptation and blind human preference with a
  separate correctness check. Use his edits to calibrate an open-weight rewriter.
  Preserve held-out examples for audit. Formatting counts cannot decide a win.
- 2026-12-11 — The restart narrows the initial comparison to thinking enabled,
  a frozen Qwen3 Thinker and a prose-only Writer. Earlier work is
  [preserved here](../results/history.md). The [protocol](../docs/experiment.md)
  folds in the local proposal. Its original draft remains in
  `artifacts/restart/proposal-thinker-writer-decoupling.md` on the 2080 Ti for Philip
  to compare until the pilot scope is settled.
- CPU workflow check at `e325561`, Qwen3-0.6B, two synthetic training pairs and
  two dev prompts, 48-token cap. Writer active on 55 fixed-prefix positions, base on
  zero. Both failed the strict percentage-only request. All eight end-to-end answers
  hit the cap. A separate longer diagnostic finished the first answer with extra
  text and returned no visible follow-up. No evidence of improved writing or
  GPU readiness. Removed disposable rehearsal files after verification.
- 2026-12-11 — A fresh environment from cached packages passed the CPU gate.
  The five external scorer integrations passed separately. A one-token negative
  control retained all 125 MATH500 development IDs and failed every answer.
- Owner for the next decision is Philip. No jobs pending. Existing edits and
  the eight previously reserved audit tasks need verification before reuse.
  On 2026-12-11 the 5080 timed out over Tailscale and was unreachable over LAN.
  Its checkout and local material were left untouched.

## Next

Review a small set of paired answers with Philip, starting with the earlier 26-task
editing set if available. Check the reported prompt drift on tasks 13 and 23.
Keep only verified, thinking-enabled material. Before any costly run, establish
that the rating method rejects fluent mistakes, measure realistic completion
lengths and check 4B memory and time on the 5080.
