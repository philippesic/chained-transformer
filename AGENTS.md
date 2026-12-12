# Chained Transformer

Read the [README](README.md), [current task](tasks/writer.md) and
[findings](FINDINGS.md) first. The active question is whether a prose-only Writer
helps different readers act correctly while preserving technical ability.
The [experiment](docs/experiment.md) defines the comparisons and stop rules.
A task records context. It does not authorize new compute.

## Boundaries

- [Design](docs/design.md) explains handoffs. Change labeling only in
  [ModeTracker](chained_transformer/modes.py). Training and decoding share it.
  Rebuild affected inputs and rerun boundary, cache and control tests after changes.
- [Runtime](chained_transformer/runtime.py) maps each condition to a checkpoint and
  route. Check actual adapter use and bypass in controls. Preserve failures and caps.
- Keep tasks and both audience variants together across splits. Check the
  [licence ledger](docs/data-licences.md) before admitting data. Keep audit and
  final examples out of tuning. Never commit personal edits or raw model output.
- No code comments or docstrings. Use small, coherent commits. Run
  `uv run --locked python -m tools.check` before committing. The hook runs this CPU
  gate. Chain checks with merges and pushes. Report integration and GPU evidence separately.

## Operations

[Development](docs/development.md) covers setup, commands and machines. Inspect
`nvidia-smi` and `pueue status` before GPU work. Use the 5080 for this project.
On the 2080 Ti queue only in `ct`, never ShaderLOD's `gpu`. Use jobwatch beyond a
few minutes and preflight before about one GPU-hour or overnight.

Follow the [task convention](tasks/README.md). Record dated decisions, scope and
current state. Large outputs belong in ignored `artifacts/` with a purpose and
end condition. Use close-results for formal experiments. Keep compact evidence in
Git. The public remote is `origin` at `git@github.com:philippesic/chained-transformer.git`.
Ask before changing visibility, publishing elsewhere or deleting remote history.
