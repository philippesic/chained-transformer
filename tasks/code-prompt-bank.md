# Code prompt bank

## Goal

One frozen, model-independent bank of code problems (prompts plus verified tests). Every model
(0.6B, 4B, later rounds) writes its own answers to it and keeps the ones that pass. It must cover
every code use the release trains, claims and measures, so code training data is not revisited
(Philip, 2026-12-05).

## Authorized

- 2026-12-05 (Philip, "Do it, and review the volume and variety"): write this plan, with CPU
  sampling of candidate sources. No GPU. The pilot and the build each need their own go.
- 2026-12-06 (Philip, "You are free overnight get cracking"): the form pilot and stage 1 on the
  5080 overnight, with the pipeline code it needs.
- 2026-12-06 (Philip, "go", after the morning report): the B5 pilot on stage 1 rows (preflight in
  [release-prototype](release-prototype.md)) and then the 4B stage below. The library-task
  source and the Exercism ledger entry are still open.

## Done when

- The form pilot has measured yields per form at 0.6B and 4B, and the mix below is revised from them.
- Stage 1 is built and frozen with a manifest (source revisions, file hashes, licences, splits).
- The B5 pilot ([plan review](plan-review-0.6b.md)) has its rows.

## State

### Why (2026-12-05)

- Same prompts, same recipe, 2,048 rows ([release-prototype](release-prototype.md), self-answer
  preflight): 0.6B's own passing answers raised held-out Exercism +6.3 points (CI 3.3 to 9.4) and
  kept HumanEval+ (-1.2) and MBPP+ skill (47.3 vs 49.1 where named right); R1's answers lowered
  both. Every prompt had a starter stub, and naming broke on MBPP (97 misses vs 58).
- So: answers come from the student, prompts carry the variety, and the tests are what make
  answers trustworthy. Prompts and tests are reusable across models and rounds; answers are not.
  This is BitDraft's write-bank route plus a verifier.

### Progress (2026-12-06 night)

- Code: `chained_transformer/code_bank.py`, `tools/code_bank.py`, `tools/llama_gen.py`; outputs in
  `artifacts/code-bank/`. Function tests run in the eval sandbox with Code2Bench's pinned runtime.
- Collected (`collect.json`): Exercism 70.6k, self-oss-instruct 50.4k, OCI `generic` 117k (6 of 50
  shards), CodeContests 634 (2 of 39 shards). Removed: 33.4k in the old Exercism held-out families,
  14.7k benchmark entry-point names, 2.1k 13-gram overlaps, 1.6k duplicates. The 1% family cap let
  1,869 near-identical `BankAccount` tasks through, so the cap is 0.1% (186 per family): 167k
  problems, 75k families; splits by family: dev 390, held-out 1,062, confirm 896, train 165k.
- Library tasks are scarce: numpy 1.8k, pandas 0.6k of 167k (plan: 10%). More come from the other
  44 OCI shards; later stages should take all library-tagged problems.
- Pilot tests (1,200 problems, 7 minutes): kept tests for 66% Exercism, 78% OCI, 60% self-oss
  (mean 4.8, 5.9, 4.3 asserts); a bug mutant found for 43%.
- Pilot 0.6B (4 samples, 2,228 prompts, 19 minutes at 2,880 tokens/s), pass@1 by form:
  stub 46%, prose named 44%, assert example 41%, bugfix 39%, unnamed 38%, docstring 27%, contest
  Python 2%, contest C++ 2%. Problems sometimes solved (1 to 3 of 4): 25 to 41% per function form.
  Verify agreement (accepted answers that also pass the held-back tests): 91% overall; bugfix 84%,
  classes 85%, Exercism 87%. So training rows require all tests (accept and verify).
- Fixed after the pilot (affects stage 1, not the pilot prompts): the scorer took the last code
  block even when it was only a usage example (unnamed form 12% before, 38% after); docstring
  prompts nested the description's code fences inside the code block (OCI docstring 14% vs 56% in
  other forms); the unnamed form now needs a description that names the function, since Exercism
  prose does not describe the interface (16%).
- Contest forms are near zero at 0.6B; they are for 4B.
- Pilot 4B (same prompts, 4 samples, 2 hours at 726 tokens/s): pass@1 stub 82%, bugfix 83%,
  assert example 80%, prose named 76%, unnamed 73%, docstring 65% (the fence bug), contest C++
  19%, contest Python 5% (6% cut at 3,000 tokens). Verify agreement 97%. Problems sometimes solved:
  15 to 23% per function form, 21% contest C++; 55 to 74% of function problems are always solved.
  So at 4B the bank's signal comes from a minority of problems: at about 18% informative, 150k
  problems give about 19k informative ones plus 25% always-solved, about 25k problems and 40k
  rows, short of the 50k ceiling. Remedies for the 4B stage, in order: all contest problems
  (CodeContests 13k, open-r1/codeforces 10k) in C++ and Python with a longer token cap; Exercism
  weighted up (25% band); 8 samples instead of 4 on problems 4B solved 4 of 4, which turns some
  "always" into "sometimes". The volume plan's 4B figure is revised down until those are measured.
  4B's Python contest failures are wrong answers, not time limits (0 of 40 pass with 20 seconds).
- Full bank collected from every shard (`problems-full.jsonl`, `collect-problems-full.json`,
  1.9 GB; stage 1 still uses `problems.jsonl`): 896k problems in 227k families (OCI 793k,
  self-oss 49k, Exercism 43k, CodeContests 10.4k); splits dev 1.6k, held-out 5.9k, confirm 4.9k.
  Volume is no constraint. Library tasks are: numpy appears in about 1.8k problems and pandas,
  scipy and scikit-learn in fewer, against 163 of Code2Bench's 374 usable tasks. Proposed remedy
  (needs a go): tasks written by Qwen3-14B from real permissively licensed functions that use
  those libraries (`bigcode/python-stack-v1-functions-filtered-sc2`, the seed set behind
  self-oss-instruct); the seed function is the reference, so tests stay checked against real code.
  Checked on CPU: that seed set (249k functions, no licence on its card; StarCoder2-Instruct says
  permissive Stack v1 files) has only about 1.6k numpy, 0.8k pandas, 16 scipy and 12 scikit-learn
  functions, so it roughly doubles the pool and no more. A real fix needs a new source: library
  functions mined from permissively licensed repositories, or tasks written by an open model
  around library APIs with an independent reference. This is the open gap for Philip.
- Quality note from reading accepted rows: answers pass on code, but their prose can be wrong
  (a bugfix answer fixed `** 3` to `** 2` while explaining a different cause). Whole-answer loss
  trains that prose in the plain arm; the B5 design (loss on the whole answer in both arms, rule f)
  should state this, or mask prose for the code-mode comparison.
- 8 samples instead of 4 barely helps 4B: of 1,112 pilot prompts it solved 4 of 4, only 76
  (6.8%) fail in samples 5 to 8 (contest C++ 12 of 29, function forms 3 to 11%). So 4B's signal
  must come from harder problems (contests in C++, Exercism), not more samples.
- Stage 1 built (2026-12-06; manifest with file hashes in
  [code-bank-stage1.json](../docs/data/code-bank-stage1.json)). 40,555 problems selected (pilot
  plus 10k Exercism, 15k self-oss, 15k OCI, 555 contest problems); tests 3h47m at 685 tokens/s;
  validation kept 66% Exercism, 80% OCI, 57% self-oss (27,237 problems). 0.6B answered each in
  one form, 4 samples, 2h51m at 3,110 tokens/s. pass@1 46.5%, solved 64%; by form 43 to 50% (the
  docstring fix lifted it from 27% to 48%); Exercism 29%, OCI 56%, self-oss 47%; classes 40%,
  library 34% (only 276 problems). Sometimes solved 34%. Verify agreement 92% overall, bugfix 80%.
- Stage 1 training rows (`rows-stage1-06b.jsonl`, slice `artifacts/code-bank/slice-stage1-06b`):
  20,326 rows from 11,829 problems (8,872 sometimes solved, 2,957 always solved under the 25%
  cap; 4,356 more always-solved problems held back), 5.37M answer tokens; every row passes all
  its tests. Forms: stub 4.8k, assert example 4.5k, prose named 4.4k, docstring 4.3k, bugfix 1.3k,
  unnamed 1.0k. This covers the B5 pilot (4k to 8k rows) about three times over.
- Licence ledger: self-oss-instruct and CodeContests added as admitted; Exercism prompts added as
  proposed, waiting on Philip (CC BY 4.0, R1 answers used only as test references).
- Caches added overnight: OCI all 50 shards (about 6 GB), CodeContests 39 shards (about 7.5 GB),
  self-oss-instruct, the Stack seed functions (77 MB). `artifacts/code-bank` about 3 GB
  (problems-full 1.9 GB). Keep: the bank is the code data source; delete `problems-full.jsonl`
  if the next stage re-collects.

### Preflight: 4B stage (2026-12-06; runs after the B5 pilot)

1. Question: how many informative problems (4B solves 1 to 3 of 4) the bank can give 4B, and at
   what GPU cost, so the 4B comparison's row count is set from measurement.
2. Decision-changing result: at least 10k informative problems from this stage keeps the bank as
   4B's only code source; fewer means 4B needs teacher answers on the same bank (Philip decides).
3. Order, by informative problems per generated token from the 4B pilot: Exercism 0.25 informative
   per 2.3k tokens (4 samples), CodeContests C++ 0.21 per 4.4k, Python 0.11 per 4k.
   (a) 14B tests for every remaining training Exercism problem (about 33k, about 4 hours);
   (b) 4B on every usable training Exercism problem (about 28k), one form each, 4 samples;
   (c) 4B on all 10.2k training CodeContests problems in C++, 6k cap; (d) Python only on
   problems C++ solved at least once.
4. Throughput first (10 minutes): the 4B pilot ran 12 slots at 716 tokens/s against a ceiling of
   about 3,800 (8 GB of bf16 weights at 960 GB/s, 32 slots). Try 32 and 48 slots on 500 jobs
   and use the faster; under 1,200 tokens/s gets profiled before (b).
5. Expectations at 1,500 tokens/s: (b) 65M tokens, about 12 hours; (c) 45M, about 8; (d) small.
   Expected yield: about 7k informative Exercism plus 2k C++ plus some Python, about 10k, so the
   decision in 2 is close and the measurement matters.
6. Gates: after (b), informative rate at least 18% (pilot 25%) or stop and report. If the B5
   pilot finds neither arm gains, pause at the next step boundary and ask before continuing.
7. 2026-12-06: the B5 pilot found neither arm gains on HumanEval+ and MBPP+ (routed +0.5,
   plain +1.1; both +5 to +6 on the bank's own held-out). (a) still runs: its tests are
   model-independent and serve every route, including teacher answers on the bank. (b) onward
   waits for Philip.
8. (a) done 2026-12-07: 32,994 Exercism problems (`selections/ex4b.txt`, from
   `problems-full.jsonl`), tests in 3h45m at 580 tokens/s; 67% usable (22,011, mean 4.8 kept
   asserts, 18,465 with a bug mutant) in `validated-ex4b.jsonl`. With stage 1, about 28.6k usable
   Exercism problems are ready for (b).

### Pipeline

1. Collect prompts from admitted sources (below), keeping source, revision and licence per row.
2. Normalize each to a canonical task (description, interface, examples). Dedupe on normalized
   text and near-duplicates. Assign families (seed function, stub name or statement). Drop
   anything sharing a 13-gram or an entry-point name with an eval set (HumanEval+, MBPP+,
   Code2Bench-2509, the LiveCodeBench window, dev sets). Cap each family at 1% of the bank.
3. Tests: Qwen3-14B without thinking writes 8 asserts from the canonical task. An assert is kept
   only if an independent reference passes it: the source's own answer (R1 for Exercism,
   Qwen2.5-Coder at score 1.0 for OCI, StarCoder2 for self-oss-instruct), or the source's real
   tests for contest problems. A problem needs at least 4 kept asserts, split into accept tests and
   verify tests (plan review B2). Sandbox limits: 1 GB, 5 seconds per assert.
4. Render forms with templates, no model (table below). A seeded hash assigns each problem
   its form; 5% get two forms for paired diagnostics.
5. Split by family: dev 300, held-out 1,000 (reported per form), confirmation 1,000, rest train.
6. Per model: 4 samples without thinking (temperature 0.7, top_p 0.8, top_k 20). Accept on accept
   tests; report agreement with verify tests. Keep up to 2 distinct passing answers per problem.
   Problems the model always solves are capped at 25% of rows (they teach little).
7. Later rounds resample the same bank from the trained model; teacher answers for problems the
   student never solves can be tested on the same bank without new prompts.

### Forms (target shares, revised after the pilot)

| Form | Share | Sources | Verifier |
| --- | --- | --- | --- |
| F1 starter stub (Exercism style) | 15% | Exercism | asserts |
| F2 name only in an example assert (MBPP style) | 15% | self-oss-instruct (native), others rendered with one held-back assert | asserts |
| F3 signature and docstring (HumanEval style) | 15% | all function sources, rendered | asserts |
| F4 prose naming the function | 15% | self-oss-instruct, OCI `generic` | asserts |
| F5 prose without a name: the model picks it | 5% | all function sources | asserts against the single public top-level function |
| F6 class or stateful API | 5% | Exercism classes, self-oss-instruct | asserts with setup |
| F7 library tasks (numpy, pandas, scipy, scikit-learn, dateutil, regex, stdlib) | 10% | self-oss-instruct, OCI `generic`, tagged by imports | asserts in a venv with Code2Bench's pinned libraries |
| F8 fix a bug: code with an injected bug that fails a test | 5% | references with mutations | asserts |
| F9 change existing code from a commit message | 5% | commitpackft self-contained Python files | asserts the new file passes and the old one fails |
| F10 stdin/stdout program (LiveCodeBench style) | 5% | CodeContests, open-r1/codeforces | their real tests |
| F11 other languages: C, C++, Bash now; JS/TS, SQL, Rust, Go after toolchain installs | 5% | bank problems translated; tests translated mechanically (MultiPL-E style) | compiled or run tests |

Untested tier, kept separate and never used for the gain: code questions from WildChat and
oasst2 (explain, review, design, "is code even needed"). These are base answers for replay and
for the fence decision (plan review B4), sized to the replay need.

### Sources

| Source | Licence | Size | Role |
| --- | --- | --- | --- |
| Exercism (Nemotron CP v2) | CC BY 4.0 (exercises MIT) | 60k after decontamination, about 13.8k stub families from 115 seed exercises | F1, F6, renders; to add to the ledger |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | ODC-By (admitted in BitDraft) | 50.6k; seeds are Stack v1 functions; many name the function only in example asserts, some do not name it | F2, F4, F5, F7 |
| OCI `generic` prompts | CC BY 4.0 (admitted) | large (count at build) | F4, F7; its answers serve only as test references |
| CodeContests, open-r1/codeforces | CC BY 4.0, ODC-By | about 20k problems with real tests | F10 |
| commitpackft (Python) | per-file permissive (admitted in BitDraft) | to count | F9 |
| WildChat-4.8M, oasst2 | ODC-By, Apache 2.0 | large | untested tier |

Excluded: KodCode (non-commercial), UltraData (unnamed generator), TACO/APPS lineage (OCI
`algorithmic`, Nemotron v2 `code`: contest statements, admitted only by CodeContests match),
MBPP train (overlaps MBPP+), LeetCode sets (feed LiveCodeBench).

### Volume

Accepted rows needed, distinct problems at about one pass (BitDraft F041: distinct data helped,
repetition cost up to 21 points):

- B5 pilot at 0.6B: 4k to 8k. Screening grid at 0.6B: up to 30k. 4B comparison and release: up
  to 50k (screening sets the real number). Held-out splits: 2,300 problems.
- Measured yield at 0.6B (Exercism): 70% of prompts get tests; 39% of those solved by one of 4
  samples; 0.27 solved problems per prompt. Of usable problems, 61% never solved, 27% sometimes
  (1 to 3 of 4), 12% always.
- At 4B (72% pass@1 on held-out Exercism) most easy problems are always solved; its signal must
  come from harder forms (F7 to F10). This is the least certain number and the pilot measures it.
- Size: 150k tested problems. 0.6B then yields about 40k solved problems, above its 30k maximum.
  4B yields an estimated 50k to 60k rows under the 25% always-solved cap. Available sources exceed
  150k after dedupe; the family cap keeps Exercism under about a quarter.

GPU cost at measured 5080 rates:

- Tests: 14B at 580 tokens/s, about 2.3 problems/s. 150k problems take about 18 hours; stage 1
  (40k) about 5.
- 0.6B answers: 2,750 tokens/s, about 1.9 problems/s. 40k problems take about 6 hours.
- 4B answers: about 550 tokens/s measured (8 slots); 150k problems would take 90 to 170 hours.
  So: one screening sample first to skip problems 4B finds trivial, 32 slots, or a rented GPU
  when the 4B work starts.

### Review: does it cover what we need?

1. B5 endpoint (no-thinking HumanEval+ and MBPP+): F3 and F2 are their exact forms. Per-form
   held-out scores catch a naming regression like today's before any benchmark run.
2. Code2Bench-2509, the primary release code benchmark: 163 of its 374 usable tasks need
   libraries. F7 plus library-using rows elsewhere cover that. The sandbox must provide the same
   pinned libraries (the host's system Python has no numpy), as a read-only venv.
3. LiveCodeBench: F10.
4. Coding-harness realism (release writing scope): F8, F9 and the untested tier.
5. Other languages: F11 keeps code mode from narrowing to Python. Measuring that needs a
   MultiPL-E retention check, which the eval plan does not yet include (to add).
6. Thinking: gain rows are no-thinking (primary endpoint); replay rows in both settings come from
   the same bank (B5).
7. Rounds and teacher help use the same prompts and tests, so neither needs a new bank.

Known reasons we could still have to revisit, and what limits each:

- Agentic and multi-turn coding (tool calls, repository sessions) is out: the renderer is
  single-turn (plan review C7). If the release ever claims it, that is new data (SWE-rebench
  trajectories, admitted in BitDraft). This is the one real gap, by scope.
- Self-answers only sharpen (gain bounded by what 4 samples find). More needs teacher answers,
  which this bank can verify. That means new answers, not new prompts.
- False accepts from 14B-written tests: the verify split measures them; contest and commit forms
  have independent tests as an anchor.

## Next

Waiting on Philip:

1. B5 pilot ran (2026-12-07, [results/b5-pilot](../results/b5-pilot/result.md)): stage 1
   self-answers gain on the bank's held-out but not on HumanEval+ and MBPP+. Philip decides the
   next code step; the 4B stage's sampling waits on it (its tests, step (a), are done).
2. Library tasks: choose a source (mined permissive library functions, or open-model tasks around
   library APIs with an independent reference); the current bank cannot reach 10%.
3. 4B stage: all contest problems in C++ and Python with a 6k token cap, Exercism weighted up;
   4B needs harder problems, since 8 samples barely help.
4. Confirm Exercism prompts in the licence ledger.
5. Not built yet: F9 (edits from commitpackft), F11 beyond contest C++ (JS/TS, SQL, Rust, Go need
   toolchains), the untested tier (WildChat and oasst2 code questions). Contest forms exist but
   only matter at 4B.
