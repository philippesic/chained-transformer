# Reproducing work before the Writer restart

The [last complete pre-restart tree](https://github.com/philippesic/chained-transformer/tree/52b984632bff7705040fc39ab846f54b7b5b80a7)
contains the old training, code bank, benchmark, serving and cloud tools, their tests
and lockfile. Use the revision listed by a result for exact reproduction. Commands
and artifact paths in older reports refer to those checkouts. Original evidence
and scripts remain beside their reports. The two HumanEval+ corrections supersede
the earlier score tables.

## Unfinished work retired on 2026-12-11

- [Five-way experiment](https://github.com/philippesic/chained-transformer/blob/52b984632bff7705040fc39ab846f54b7b5b80a7/tasks/first-experiment.md).
  Only part of seed zero ran. On MATH500, full copies of the feed-forward layers
  scored 42.6% and the learned router 47.4%. The planned two-seed decision was
  never reached. The original design underestimated how often methods disagreed.
- [Code bank](https://github.com/philippesic/chained-transformer/blob/52b984632bff7705040fc39ab846f54b7b5b80a7/tasks/code-prompt-bank.md).
  The [first stage](b5-pilot/code-bank-stage1.json) fed the
  [negative B5 transfer test](b5-pilot/result.md). The 4B expansion produced tests
  for 22,011 usable Exercism problems. Further generation was paused. The source
  decision for training on Exercism remains open.
- [Release prototype](https://github.com/philippesic/chained-transformer/blob/52b984632bff7705040fc39ab846f54b7b5b80a7/tasks/release-prototype.md).
  The writing target, permission checks, separate blind ratings, matched controls
  and need for real reasoning carry forward. The larger model comparison, serving
  work and release plans have no active run.

## Local material

The restart left existing raw outputs alone. Git preserves code and compact evidence,
not ignored artifacts. On the 2080 Ti, `artifacts/pilot/` and `artifacts/real-model-smoke*/`
are historical checkpoints and checks. Retain until their recoverability and owners
are reviewed. The earlier 5080 records describe `artifacts/writing/edit-v1/` (including
the held-out audit split), `r4b/`, `rescore-defblock/`, `reach/`, `code-bank/` and
`b5/` under `artifacts/`. Their current contents were not verified during the restart.
Preserve the editing material until a reviewed replacement exists. Review old training
outputs against their original disposition before reclaiming space. Do not infer
permission to use them for Writer training.
