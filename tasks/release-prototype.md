# Release prototype: single-mode upgrades on Qwen3

## Goal

Plan, then build, a released mode model (Hugging Face model, GitHub repo, maybe a paper) whose
claim is the [code-mode upgrade](../results/code-mode-upgrade/result.md) result at a useful size:
one mode can be upgraded (code, writing) without damaging the others, where a fair plain
fine-tune does damage them.

## Authorized

- 2026-12-02: planning.
- 2026-12-03 about 02:00 (Philip, "go for this all", on the 5080, which AGENTS.md otherwise
  reserves for BitDraft; its queue was empty): overnight plumbing (dev checks, resume, eval
  fixes, LoRA merge, overlap scan) and a 4B LoRA screening on the 5080: base, code-mode LoRA,
  the same LoRA merged, a plain single-LoRA fine-tune; plus a writing-LoRA sanity check on
  sourced human answers. The writing direction is not decided by this. The full-MLP 4B version
  needs a 40 GB or larger GPU and is not run.

- 2026-12-03 afternoon (Philip): BitDraft is done; the 5080 belongs to this project from now
  on. Remaining issues are taken one at a time before new runs.

- 2026-12-03 night (Philip, "go for it"): the overnight list under Next, run by a fresh thread.
- 2026-12-05 (Philip, "Go"): CPU-only inspection of the public code datasets shortlisted in
  the chat (sample rows, run their tests where possible, confirm which model wrote each). No GPU.
- 2026-12-05 (Philip, "go for all cpu and gpu"): the six confidence checks on the converted
  Exercism pool (correct, beats the student, learnable by 0.6B, clean, varied, fair comparison),
  including test writing and short 0.6B runs on the 5080. See plan-review-0.6b B3.
- 2026-12-05 (Philip, "let's try that out. Training on 0.6b's own good answers"): the
  self-answer test below (Preflight: 0.6B on its own passing answers), on the 5080.
- 2026-12-06 (Philip, "go", after the code bank morning report listing the B5 pilot and the 4B
  stage as items needing a go): the B5 pilot below (Preflight: B5 pilot), then the 4B bank stage
  ([code prompt bank](code-prompt-bank.md)). Not covered: the library-task source and the
  Exercism ledger entry, which are choices, not go items.

## Done when

- The plan below is settled with Philip and recorded with dates.
- Screening at 0.6B, the comparison and the release model are run under their own gos and
  written up with close-results.

## State

Owner: the thread "Mode-Swapping Release Prototype" (2026-12-02). Code on `cloud/moe-fix`;
the 5080 checkout is on that branch again (it had been moved back to `main`).

Decisions (Philip, 2026-12-02):

- Four versions: full MLP mode swap, LoRA mode swap, the same per-mode LoRAs merged into one
  static model, and a plain fine-tune with replay of the base model's own answers.
- Release: Hugging Face model and GitHub repo; a paper is optional.
- Working size: Qwen3-4B for the comparison and release; 0.6B on the 5080 for screening.
  Compute for 4B is open (Google AI Ultra's Colab units are being considered, not bought).
- Modes stay `think`, `code`, `answer`. `think` stays frozen in the core comparison (its
  measure is "unchanged"); a shorter-thinking `think` upgrade is optional; RL is out of scope.
- Data amounts and steps are set by screening runs, not fixed up front.
- Eval fixes before release numbers: Qwen's thinking-mode sampling with several samples per
  problem instead of greedy; a 32k new-token cap with cap hits reported; fair baselines
  (learning-rate sweep, self-distilled replay, stop at the best validation point).
- Two eval layers: small dev checks during training guide when to stop; final numbers come
  from third-party benchmarks only, never trained on. No AI judge in the dev checks.
- Writing: blind human ratings (Philip and a few others, about 100 pairs) are the deciding
  measure. AI detectors (Pangram, GPTZero) are measured, never trained on; judged chat
  benchmarks and IFEval are a helpfulness floor. Style is chosen by looking at examples first.
- Writing scope (2026-12-03): general writing plus technical writing, the range of talking to
  a model in a coding harness.

Built overnight (2026-12-03, committed, CPU tests pass):

- Dev checks during training (`devcheck`, `--dev`, `--dev-loss`), resume (`--save-every`,
  `--resume`), single-LoRA baseline routing (`--route-all`), `tools/merge_lora.py`, sampling
  in graph decode, `evals.run --samples N`, `writing_data` (StackExchange answers),
  `tools/write_samples.py`, `tools/overlap.py`. See [design](../docs/design.md#training-chained_transformertrainpy).
- Dev set `artifacts/dev/v1` (50 MATH-train, 50 OCI shard-48 tasks naming their function,
  16 thinking prompts) and `v1-chat` (plus 48 held-out StackExchange questions). Base
  Qwen3-4B on v1: math 74%, code 84%, think 100%; a check takes 2.5 minutes.
- Writing slice `artifacts/data/se-writing`: 12,213 top-voted (top 15% by score, 300 to 2,500
  characters, at most 40% code, no images) answers from 8 technical and 8 general
  StackExchange sites, rendered as markdown with empty thinking; 96 held-out questions
  (48 dev, 48 eval). CC BY-SA; sources listed in `train_sources.jsonl`.

### 4B LoRA screening (closed 2026-12-03)

Result: [lora-4b-screening](../results/lora-4b-screening/result.md). The preflight's
decision-changing result was met on one seed: the code-mode LoRA kept math (MATH500 79.6 to
81.2 without thinking) while the plain LoRA on the same rows destroyed it (4.8), and merging
the mode LoRA into every token cost 8.4 points. The writing LoRA (StackExchange answers) removed
the formatting habits but broke tasks; it needs answer rows written after real thinking that
still complete the task, in an assistant register.

Lessons for later runs: set `expandable_segments` at runtime (CUDA starts during imports);
budget prefill activations in eval batch sizing; `--route-all` runs need `Routing.force`
(fixed) or their dev checks measure the routed model; thinking-mode MATH500 at a 6,144 cap
takes about 65 minutes per 100 problems at 4B and leaves 30% unfinished.

Retained in `artifacts/r4b/` (24 GB) for the next-run decision: the three LoRA checkpoints
(`modelora`, `plainlora`, `writing`, 8 GB each), eval responses, writing samples, logs. Delete
the checkpoints once Philip picks the next runs, unless one is reused (`modelora` as a release
candidate or a thinking-mode MATH500 check). Merged models were deleted (rebuild with
`tools/merge_lora.py`).

Not merged: `feat/microbatch` (worktree `/home/philip/ct-microbatch`, a0f3ba6): several rows
per micro-batch (`--rows-per-micro`), CPU-tested, GPU speedup not measured.

## Plan v2 (2026-12-03, revised after Astra's review; Philip approved the revisions, no go yet)

Decisions (Philip, 2026-12-03): the 0.6B four-version comparison now, 4B later; build the fair
plain baseline; add code written after real thinking; writing data is edit-based (the model's
own answers rewritten into a voice Philip sets), not imitation of human forum text.

Stage 0, decide before compute (no GPU except short pilots):

- Primary benchmarks, sample counts, cap, loop-stop accounting and a GPU-hour ceiling for the
  final evals, priced by a 10-minute pilot at real shapes and the saved length distributions.
  At 65 minutes per 100 thinking-mode MATH500 problems, 500 x 4 samples x 5 models is about 108
  GPU-hours at a 6,144 cap; 32k costs more.
- Code benchmark after Qwen3's release (2025-04-29): the pinned LiveCodeBench `release_v6` ends
  2025-05-01, so it has almost none. Find a newer release or another test-graded set; count
  eligible problems and difficulty before choosing it. Validate every new scorer on known
  answers. AIME 2025 (30 problems) and GPQA Diamond are coarse reasoning regression checks;
  HumanEval+ and MATH500 stay as regression checks only.
- Deduplicate benchmark prompts against every training source (traces, replay, rewrites, dev).
- Gates, written before runs: a target gain over base with its paired interval excluding zero;
  damage against base and retention against plain within stated margins; results paired by
  problem, seeds reported separately; "inconclusive" is an allowed outcome.
- The plain baseline, fixed once: full-parameter fine-tune (and its capacity stated), same
  target examples and loss weighting as the mode versions, replay of the base model's own
  answers in both thinking settings with the replay fraction tuned; every trained version gets
  the same tuning budget; report tokens and GPU-hours including replay. Compare damage at
  matched code gain. The merged version is always the same checkpoint as the routed one, with
  its forced-code logits checked against the merge.

Stage 1, foundations:

- Measure and merge `feat/microbatch`: per-row gradients unchanged, throughput on long traces.
- Price full-parameter plain training and full-MLP training at 4B before booking hardware.
- Writing pattern profile (phrases over-used against human text) as a descriptive dev check.
- Dev checks gain thinking-mode code correctness (now: code without thinking, thinking length).

Stage 2, code track:

- Reachability first, from existing outputs: on failures with thinking, how often a code fence
  is reached; then base against upgraded continuations from identical prefixes at the first code
  position, scored by tests; separately, fresh end-to-end generations. Build thinking-then-code
  data only if this shows room; its source must carry runnable tests and keep final code intact
  under truncation.
- Thinking after code: fixed-prefix agreement before the first fence, and reasoning and final
  correctness on answers that return from code to thinking. Claims cover only measured paths.
- 0.6B screening (learning rate x data amount, 2 seeds), then the four versions at 0.6B.

Stage 3, writing track (alongside):

- Philip sets the voice: rates the sheets, hand-edits about 20 answers, some withheld for audit.
- Data: the model's own answers both without thinking and after their original thinking, general
  and technical prompts, trained with exactly the context seen at inference; rewritten keeping
  every fact and all code. Audit rewrites for preserved facts, executable code, task completion
  and the rewriter's own voice (against Philip's withheld edits).
- 0.6B only rejects broken data or routing; voice preference and retention are decided at 4B.
- Final: about 200 blind pairs on held-out prompts, sides randomized, ties allowed, Philip
  reported separately, voice preference separate from correctness, interval reported. Phrase
  counts and detectors descriptive only. IFEval plus the agreed helpfulness floor, with factual
  and task failures audited separately.

Stage 4, 4B: the versions that pass at 0.6B, plus the writing mode; the released checkpoint
(code and writing together) tested in both thinking settings. Stage 5, release: Hugging Face
model with custom code, then a llama.cpp runtime ([sketch](../docs/llama-cpp.md)).

Open: the rewrite model (Claude likely best; its voice may leak); the voices sheet
(https://claude.ai/artifact/FJvJW97bgFyFLTTReBdPgw) and writing blind sheet
(https://claude.ai/artifact/GFD6i2yBYPv5sRoANTpEZ2).

### Plan v3 changes (Philip, 2026-12-03 evening)

- Compute: 0.6B on the 5080; 4B on Google Colab units from Google AI Ultra ($200 tier, 2,000
  units/month, confirmed by Google; not bought yet). The 4B full-MLP swap needs an 80 GB A100/H100
  or 96 GB G4 (about 30 GB before activations); price every arm on the real card first.
- Time budgets: dev checks about 2 minutes every 30 to 60 minutes of training; development
  benchmarks at most 2 hours per config; one full benchmark pass of 12 to 16 hours, run once
  before release.
- Five models in every comparison: base and the four versions. Each version upgrades both code
  and writing (answer mode) on the same rows; the release is the winning version. Writing data
  must exist before the 0.6B comparison.
- The release claim leads with "upgrade without damage"; a code gain under about 6 points may be
  inconclusive at these sizes (411 Code2Bench tasks resolve about 6 points; +4 needs about 1,000).
- Benchmarks (Astra's review, adjusted to five models):
  - Dev, per config (about 1.75 h at 4B): HumanEval+ 164, MATH500 125, IFEval 32 without
    thinking; LiveCodeBench 32 easy/medium and 12 graded code-then-thinking continuations with
    thinking (6k diagnostic cap); 12 writing prompts in both settings with a task-completion audit.
  - Full, once: Code2Bench-2509 Python 411 (primary code, written after Qwen3's release),
    MATH500 250 uninspected IDs and IFEval 100 fresh IDs without thinking; 16 fresh LiveCodeBench
    easy/medium (two samples) and 8 return-to-thinking prefixes with thinking at 32k; 100 writing
    prompts in both settings and about 200 blind pairs; AIME 2026, HMMT Feb 2026 and GPQA Diamond
    added back (Philip, yes) within the 16 hours.
  - Development and final problem lists are disjoint and frozen before release scores are seen.
    LiveCodeBench Aug 2024 to Apr 2025 has 454 problems (the loader's default starts in October).
    Every grader must pass the reference and fail a wrong answer before use.
- Go for stage 1 (Philip, 2026-12-03).

Still open for Philip: the voice (sheets, about 20 hand edits), the rewrite model (proposed:
Claude, audited against his edits), raters for the blind pairs, deleting the `plainlora` and
`writing` checkpoints, buying Ultra.

### Writing target (Philip, 2026-12-03 night, after Astra's design review)

- "Personable" means communication, not a voice: the model meets the user at their level and
  talks like a person, not like an LLM.
- Target: audience adaptation. The same problem from a newcomer and from an expert; a good
  answer helps that user act correctly and changes what it explains. Blind human preference
  ("which answer better helps this particular user act?") decides; correctness rated separately.
- Deterministic guards: executable tests, exact results, requested constraints (length),
  truncation, answer completion from a saved correct thinking prefix.
- Phrase rates (against domain-matched human prose), formatting stats and AI detectors are
  descriptive only, never targets. Detectors once, at the end, with coverage and version
  (Pangram excludes short chat, code and instructions from its main scope). The earlier
  writing LoRA (formatting gone, HumanEval+ -41) is the test case: a metric that scores it as a
  win is rejected.
- Data: permissioned general and coding-harness prompts with follow-ups; verified-correct base
  answers, half after their real thinking and half without; rewrite the prose only (code,
  commands, facts, conclusions kept); good answers kept unchanged; reject invented experience,
  commentary instead of the deliverable, failed tests, contradictions of the trace; split by
  task before rewriting; identical rows for all four versions. Philip edits about 20 examples
  for communication; some are held back to audit the rewriter.
- Final: 200 randomized blind pairs, release candidate against base, 100 fresh prompts in both
  settings, ties as half, Philip reported separately; success is a prompt-clustered 95%
  interval above 50% (about 60-64% detectable). Damage margins predeclared, e.g. routed lower
  bound above -5 points and replay upper bound below -5 at comparable gains, else inconclusive.
- Replaces the "voice" framing: the voices sheet and the hand edits "in Philip's voice" are
  retired.
- GPQA access granted 2026-12-03; adapter not yet built.

### From BitDraft (Philip, 2026-12-03 night: fold in, then Astra review)

- Licence audit before any new training data: admit a source only with a permissive licence,
  known provenance and no known third-party claim, as BitDraft's
  `~/BitDraft/benchmarks/definitions/retrain-sources-v1.json` does (it excludes CC BY-SA,
  MATH and AoPS-derived maths after a DMCA takedown, and data generated by closed models under
  their terms). Ours to audit: OpenCodeInstruct, OpenThoughts3 (code traces), the StackExchange
  writing slice (CC BY-SA: not usable as training data for the release), and MATH train in the
  dev checks (replace). Attribution duties go into the data card.
- Writing and replay prompts from BitDraft's audited sources and adapters
  (`~/BitDraft/benchmarks/retrain_sources.py`): WildChat-4.8M (odc-by), oasst2, Nemotron
  post-training v2 chat (cc-by-4.0 rows), self-oss-instruct (code), commitpackft, glaive /
  hermes / ToolACE (tool calls), SWE-rebench OpenHands trajectories (agentic sessions as context).
  Its selection rules carry over: drop protected identities, repeated groups, duplicate
  normalized text and 13-token overlap with benchmarks; DEV by seeded group bucket.
- Generate base-model answers (self-distilled replay, rewrite sources) with BitDraft's
  `write-bank` route: llama.cpp server, 32 parallel slots, about 800 generated tokens/s for a 4B
  model on the 5080 against about 110 tokens/s for our graph decode with thinking. Use an F16
  or BF16 GGUF of the base so the replay matches the trained model's distribution; evals stay
  on our own decoder so every model is decoded the same way.
- Rented GPUs: BitDraft's `artifacts/rental/` scripts (setup, pull/backup, restore,
  watchdog) as the starting point for Colab runs.
- Lesson (BitDraft F041): only data moved results; four times more distinct data at about one
  pass helped, repetition cost up to 21 points, training tricks showed no resolved gain. Prefer
  distinct rows at about one pass over repeated passes.
- Release: reuse BitDraft's `release/` templates (README, DATA_CARD, NOTICE, RUNTIME) and its
  llama.cpp runtime experience.

### Plan v5 changes (Philip, 2026-12-03 night, after Astra's whole-plan review)

- Rewriter: not Claude (Anthropic's commercial terms restrict using outputs to build competing
  models). Philip's edits plus an open-weight rewriter (larger Qwen, local or on Colab).
- Licences: StackExchange writing slice and the `writing` checkpoint are out of release training;
  MATH-train dev items are replaced by permissioned exact-graded problems; OpenCodeInstruct kept
  with NVIDIA attribution after checking its seed families (TACO contest problems, Stack v2);
  OpenThoughts3 code without its StackExchange Code Golf part, contest traces only where prompt
  rights and tests are recoverable; BitDraft sources filtered per row (Nemotron), per file
  (CommitPackFT) and per repo (SWE histories), pasted third-party documents dropped; base Qwen3
  answers (Apache 2.0) are fine. Record revision, source, notices, changes and exclusions.
- Before Stage 2: training must update code and answer together with trunk and think frozen
  (verified by a test that both modes change and trunk/think stay bit-identical); the merge
  folds both adapters and is checked against their weighted sum; the code-data loader keeps
  task IDs, tests and complete final code.
- Claim: with the answer mode also changed, preservation is no longer automatic. Claim joint
  gains with retention only if all gates pass; the candidate is chosen on dev before final
  scores are opened; the plain baseline gets equal tuning; if it also retains, say so.
- Power: 373 Code2Bench tasks resolve about 6.7 points (35 of 164 discordant as the planning
  rate), above the 4B screening's +4.3. Freeze the whole final workload (GPQA, IFBench, caps,
  samples) and price it on the real card; narrow the claim if it misses.
- Writing pairs test adaptation: each task asked by a newcomer and an expert, what each needs
  stated, both variants and follow-ups in one split; about 50 task families across both
  thinking settings; power recomputed at that level; a separate blind dev panel picks the
  candidate. Correctness gated even when preferred prose wins.
- Reachability: of 80 saved base thinking-mode HumanEval+ answers, 15 failed and 11 of those
  reached code; repairing all gives a ceiling of 13.75 points. Score identical-prefix
  continuations on successes and failures, then fresh answers with fence entry,
  return-to-thinking and cap hits.
- BitDraft generator and adapters: qualify against Qwen3's template (prompt IDs vs Hugging Face
  with thinking on/off, tools, follow-ups; empty-thinking injection; stops; masks; mode labels;
  lengths, correctness and throughput at real shapes). Our renderer takes one user and one
  assistant turn; follow-ups need a multi-turn renderer.
- Wording: the final MATH500 250 are held out from the 4B screening (the 0.6B run saw all 500).
  The overlap scan also checks prompts alone (short exact matches, task-family duplicates).
  Colab: rehearse checkpoint and per-problem result restore in a fresh session (BitDraft's
  watchdog is Vast.ai/SSH-specific). Before release: choose a repo licence; verify a clean
  Hugging Face install switches modes in ordinary generation in both thinking settings.

### Stage 1 progress (2026-12-03 evening)

- Packing merged: `--micro-tokens 4096` trains 4B LoRA 28% faster with the same loss (9.8 GB);
  training is then near the 5080's compute limit (the earlier "a third of the ceiling" estimate
  was wrong). Fixed 16 rows per micro-batch ran out of memory.
- Benchmarks added and qualified (reference passes, wrong or empty answers fail):
  - MBPP+ (376 of 378 references pass; Mbpp/255 and Mbpp/630 fail and are left out of splits).
  - AIME 2026 (30) and HMMT February 2026 (33), MathArena, math-verify.
  - IFEval with Google's verifier pinned by commit: reproduces GPT-4's published 76.89% prompt
    and 83.57% instruction strict scores exactly (the `ifbench` package's IFEval copy differs on
    9 prompts). IFBench (300) via its package: agrees with its published results on 284 of 288.
  - Code2Bench-2509: test cases frozen once (Hypothesis seed 0, hashes in
    `evals/data/code2bench-2509-manifest.json`); 374 of 411 tasks usable (211 self-contained,
    163 library). Fixes to the official harness, applied to every model alike: outputs of
    self-contained tasks pass through the same JSON round trip as the stored expectations
    (tuples become lists), and library-task runners get their reference's imports.
  - GPQA Diamond is gated on Hugging Face: Philip must request access with his account.
- LiveCodeBench window widened to 2024-08-01 (454 problems; 251 easy or medium).
- Frozen disjoint dev and final lists (`evals/data/benchmark-splits.json`, `evals.run --split`):
  HumanEval+ 164 dev; MATH500 125 dev and the 250 never inspected as final; LiveCodeBench
  easy/medium 32 dev and 16 final; IFEval 32 dev and 100 final; IFBench, Code2Bench, AIME 2026
  and HMMT 2026 final only.
- Dev checks: `--dev-rotate K` (one slice per check, whole set at the end) and
  `--dev-phrases` (rate of the model's over-used phrases). `tools/phrase_profile.py` found the
  base 4B's top phrases ("here's a breakdown", "final thoughts", "let me know if you'd like
  help", "let's break this down"); profile in `artifacts/writing/phrase-profile-base4b.json`,
  from only 96 answers; superseded 2026-12-04 by `phrase-profile-base4b-v2.json` (below).
- Overlap scan (`tools/overlap.py`, 13-word n-grams, per-problem coverage) of oci-train,
  oci-replay, ot3-slice-4k, ot3-natural-8k and se-writing against every benchmark: no problem has
  more than 38% of its n-grams in any one training row. Matches are idioms (AIME's "m and n are
  relatively prime", DP loops, "you are given an integer array nums"). The top one, Code2Bench
  sc/95 (Levenshtein distance, 38%), is left out of the final split (373 tasks).
  Rescan when new training data (thinking-code traces, writing rewrites, replay) is built.
- Not yet: thinking-mode code and return-to-thinking dev checks (built with Stage 2's prefix
  forcing).

### Overnight 2026-12-03/04 results (thread "Release prototype: overnight Stage 2 prep")

Done, committed on `cloud/moe-fix`, CPU checks pass:

- `train --only-mode code answer` trains several modes with the trunk and other modes
  bit-identical (test on both mode arms). `tools/merge_lora.py --modes code=1 answer=1` checks each
  merged projection against base plus the weighted sum of the routed LoRA outputs (refuses
  above 1e-3; error recorded in `merge.json`). `code_data` keeps `task_id`, `unit_tests`, drops
  unclosed fences and records `final_code_end`; `--complete-only` drops rows whose last code the
  `--seq-len` cut would lose (existing slices predate this). Dev set `artifacts/dev/v2` and
  `v2-chat`: 50 GSM8K train items (MIT, revision 740312a) replace MATH train; code items unchanged.
  Base Qwen3-0.6B on v2: GSM8K 58%, code 56%, think 100%. GPQA Diamond adapter qualified (198,
  balanced answer letters; references pass, wrong/empty fail) and in the final split.
- Licence ledger [docs/data-licences.md](../docs/data-licences.md). Held for Philip: OCI's
  `algorithmic` domain is LLM rewrites of TACO problems, whose statements NVIDIA's own maintainer
  says they may not redistribute; recommended to train only on OCI `generic`. OT3 code: only
  OpenCodeReasoning rows matched to CodeContests or open-r1/codeforces; codegolf and math out.
- HumanEval+ grading bug, found through the reachability test: the scorer graded the last Python
  block, and base Qwen3 often ends with an "example usage" block, which failed. Fixed (the block
  that defines the entry point; HumanEval+, MBPP+, Code2Bench). Corrected: 0.6B base without
  thinking 40.2% (not 26.2%), the code-mode upgrade 36.0% (-4.3, SE 3.7); 4B base 75.0% (not
  62.2%), code-mode LoRA 66.5% (-8.5, SE 3.2), merged 64.0%, plain 68.3%. The code gains in both
  earlier results were this artifact; their retention findings stand. Corrections written into
  both results and FINDINGS; rescored copies in `artifacts/rescore-defblock/`.
- Reachability: [prefix-reachability](../results/prefix-reachability/result.md). From base's own
  thinking, the code-mode LoRA finishes no better than base (88.4% against 90.0%); the 7 answers
  that reach code with a wrong plan fail for both. Room for a code-only upgrade after thinking is
  about nil.
- BitDraft writer qualified for Qwen3-4B (`tools/writer_check.py`, `artifacts/qualify/writer/`):
  prompt token IDs equal Hugging Face's template in 14 cases (thinking on/off, system, follow-ups
  with stripped thinking, unicode, tools, tool results) once tool schemas are key-sorted, which
  BitDraft's wrapper does; empty thinking injected correctly; stops correct (no end token left,
  thinking opens and closes, none in no-thinking answers). Needs our fixes: BitDraft on
  `PYTHONPATH` for its server child; its payload fixes top-k 0 (Qwen wants 20). Throughput with a
  BF16 GGUF on the 5080: 347 tokens/s at 8 slots, 407 at 16 (shared KV of 40,960 tokens fills),
  against 255 to 384 for our own decoder tonight: no speed gain for full-attention BF16 4B on 16
  GB (BitDraft's 800 was a 4-bit hybrid-attention model). Useful on a bigger GPU.
- Edit page: https://claude.ai/artifact/V5mzdx7ifwRBteEmo4om22 (26 tasks: 13 general, 13
  coding; oasst2 and WildChat prompts from BitDraft's bank; newcomer and expert phrasings written
  by base Qwen3-4B; answers by base Qwen3-4B, odd tasks with thinking). Edits save to its `edits`
  collection (owner writes only). 8 tasks are held for auditing the rewriter (`audit` in
  `artifacts/writing/edit-v1/material.jsonl`); Philip edits all. Weak spots: expert phrasings are
  stiff, #13 and #23 drift from the source task.
- 0.6B screening not run: its preflight pilot passed (held-out code loss 0.380 to 0.208 in 40
  steps, GSM8K and thinking unchanged, 10k tokens/s), but corrected grading shows no HumanEval+
  gain from OCI code training at any tested setting, so a learning-rate x data screen cannot
  reach its +6-point bar. Replaced by the sampled confirmation below.

Artifacts added tonight: `artifacts/reach/` (20 MB) and `artifacts/rescore-defblock/` (small),
keep until Philip reads the reachability result, then delete; `artifacts/gguf/qwen3-4b-bf16.gguf`
(8 GB) for any later llama.cpp generation, delete if generation stays on our decoder;
`artifacts/qualify/writer/` (small, evidence); `artifacts/writing/edit-v1/` (keep: the edit
material and the audit split); `artifacts/screen06/pilot` (log only); `artifacts/confirm-he/`.

Follow-ups after Philip's "fine sure" (2026-12-04 about 01:00):

- Grading check on the other code benchmarks (base Qwen3-4B, no thinking, sampled): MBPP+ 61.4%
  with 6 of 378 answers ending in a non-solution block (about 0.5 points under the old rule);
  LiveCodeBench dev 40.6%, every answer a single block. The bug mattered for HumanEval+ only.
  Responses in `artifacts/gradecheck/` (small; delete with the reachability artifacts).
- Thinking-mode code dev check: `prefixed` dev items (code after base Qwen3-4B's own thinking,
  graded by tests). Dev sets `artifacts/dev/v3` and `v3-chat` = v2 plus 47 such items (3 of 50
  thinking answers hit the 8,192 cap); base answers kept in `artifacts/dev/think-answers/`.
- Phrase profile rebuilt: `artifacts/writing/phrase-profile-base4b-v2.json` (use with
  `--dev-phrases`). 596 base Qwen3-4B answers (388 without thinking, 195 with; prompts half
  oasst2, the rest WildChat and Nemotron, none from the edit page) against 12,213 StackExchange
  and 8,943 human oasst2 replies. Full lists are unstable (two random halves share 20 to 30% of
  phrases; only 14 of the old 83 recur), so the profile keeps the 41 phrases found in both halves
  of 3 splits. Their rate is stable (6.2 to 7.3 per 1,000 words across halves; plain 7.0, thinking
  6.3; human 0.26). About half are fiction cliches ("the hum of", "her eyes", "the weight of"),
  so the rate depends on how many story prompts a set has; compare like with like. The old
  96-answer profile is superseded. Answers and prompts in `artifacts/writing/profile-v2/` (keep:
  base answers for the writing track).

## Next

B5 pilot (2026-12-07): failed its go condition; self-answers gain on the bank (+5.7 routed,
+6.9 plain) but not on HumanEval+ and MBPP+ (+0.5, +1.1). Decision for Philip: why no transfer,
and which next code step (benchmark-like bank problems, stronger-model answers verified on the
bank, or a different code endpoint); plain's replay needs redesign before a comparative claim.
[results/b5-pilot](../results/b5-pilot/result.md).

0.6B plan review (2026-12-05, Claude, reviewed by Astra): [plan-review-0.6b](plan-review-0.6b.md).
Every element of the 0.6B comparison audited after the grading correction. Verdict: no four-version
run until one controlled 0.6B code pilot (verified data that beats the student; routed vs plain
with replay on identical rows) shows a real gain. Waits on Philip's go and the decisions below.

Code data (Philip, 2026-12-05): code training data comes from one prompt bank with verified
tests, answered by each model itself (BitDraft-style), sized so it is not revisited:
[code prompt bank](code-prompt-bank.md). Next there: the form pilot, waiting on a go.

Decisions for Philip (new tonight):

1. Code track: OCI code training lowers Qwen3-4B's HumanEval+ and thinking leaves no room after
   it. Proposed: lead the release claim with the writing (answer-mode) upgrade plus retention;
   test code data that beats the base first (base Qwen3's own test-passing answers, rejection
   sampled) before any more code-mode training.
2. OCI `algorithmic` (TACO-derived): train only on `generic` (proposed) or keep with
   attribution.
3. Generation route: our decoder on the 5080 (same speed) or llama.cpp on a bigger GPU.

Waiting on Philip from before: the edits on the page, raters, repo licence (proposed
Apache-2.0), deleting `plainlora` and `writing`, buying Ultra.

### Preflight: B5 pilot (2026-12-06)

1. Question: does training only the code MLPs on 0.6B's own verified answers raise no-thinking
   code skill while the other modes stay intact, and how does a plain full fine-tune with
   self-replay compare on identical rows (plan review B5)?
2. Decision-changing results. Primary endpoint, fixed now: no-thinking pass@1 (4 samples, 0.7 /
   0.8 / top-k 20, 4,096 cap) averaged per problem over HumanEval+ and MBPP+ (542 problems).
   Go: an arm gains at least 6 points over base with a paired 95% lower bound above zero.
   Retention (proposed margin, Philip to confirm): the pooled retention score (MATH500 dev 125
   greedy without and with thinking, HumanEval+ greedy with thinking) falls no more than 3
   points, judged by the paired lower bound. Readings as in plan review B5: routed gains and
   keeps, the claim holds at 0.6B; plain gains and routed does not, look at routing; neither
   gains, the data or measurement is wrong; both gain and keep, the comparative claim fails.
   An interval covering both zero and 6 is "inconclusive".
3. Arms (seed 0, identical target rows, one pass): base; routed `full --only-mode code`, 256
   steps x 32 rows of `artifacts/b5/slice-target`; plain `sft`, 512 steps x 32 rows of
   `slice-plain` = the same 8,192 target rows plus 8,192 replay rows (base 0.6B answering 5,086
   decontaminated English oasst2 first turns, half with thinking, half without; finished
   answers only). Target: one row per problem from `slice-stage1-06b` (8,192 problems, 2.19M
   answer tokens; stub 1,959, prose named 1,787, assert example 1,774, docstring 1,750, bugfix
   515, unnamed 407). Search budget: 3 learning rates per arm (routed 3e-5, 1e-4, 3e-4; plain
   3e-6, 1e-5, 3e-5), warmup 10, cosine; replay share fixed at half (not tuned; noted).
   Selection on the bank's dev split only (389 problems, family-disjoint from training, every
   applicable form, 2 samples, all tests); HumanEval+ and MBPP+ are scored only for the chosen
   checkpoint per arm. Held-out split per form for the chosen checkpoints.
4. Ceiling (measured today, base, 4 samples): pass@1 38.3 (HumanEval+ 36.7, MBPP+ 39.0), pass@4
   53.7. Rejection-sampled training can at most move pass@1 toward what 4 samples find, so the
   ceiling is about +15 and the bar (+6) needs about 40% of it. The self-answer test (2,048
   Exercism rows, stub form only) closed none of it on HumanEval+; this bank adds the docstring
   and assert-example forms those benchmarks use. Risk stated: the gain may stay in-distribution.
5. Preconditions and checks: code positions route through the code MLPs (`tokens_by_mode` in
   every score row: base HumanEval/0 has 282 code tokens of 323); the frozen arm's non-code
   answers must be unchanged (retention battery); training changes the model (train loss falls
   below its first steps; own answers start with low loss, so a flat loss means inert).
6. Expectations: 14B tests for 2,339 eval-split problems at about 2.3 problems/s (17 min);
   replay 10,172 answers at about 2,800 tokens/s (about an hour); routed training about 2 s per
   step (9 min); plain about 3 to 4 s per step (30 min); a dev eval about 2,600 answers at about
   3 per second (15 min). Whole pilot about 7 GPU-hours. Kill: loss not finite; a stage under a
   third of its rate; replay usable answers under 8,192.
7. Early gate (after routed 1e-4 and plain 1e-5, about 3 GPU-hours in): if neither gains at
   least 3 points dev pass@1 over base (dev is in-distribution, so a real benchmark gain needs
   a clear dev gain), stop and report; the other four configurations do not run.
8. Run notes (2026-12-06): eval-split tests for 2,339 problems in 14 minutes; usable dev 317,
   held-out 732, confirm 621. Replay: 10,172 answers in 33 minutes at 3,270 tokens/s, 221 cut at
   3,500 tokens; 4,096 rows per setting kept. Replay is matched by rows, not tokens: 4.87M replay
   answer tokens against 2.19M target, so replay is 69% of plain's loss tokens. Base dev (1,612
   prompts, 2 samples) 54.0%. Early gate passed: dev gain per problem, routed 1e-4 +4.5 (95% CI
   2.1 to 7.0), plain 1e-5 +5.7 (3.9 to 7.4). Routed's gain is mostly bugfix (+14.6) and stub
   (+5.8); docstring +3.7, assert example +1.4, prose named +1.4, unnamed -0.4, so the
   HumanEval+ and MBPP+ forms gain least and the primary bar is at risk.
   Grid, dev gain per problem (95% CI): routed 3e-5 +5.3 (3.5 to 7.0), 1e-4 +4.5 (2.1 to 7.0),
   3e-4 +0.9 (-1.9 to 3.8); plain 3e-6 +3.4 (2.0 to 4.8), 1e-5 +5.7 (3.9 to 7.4), 3e-5 +4.7
   (2.9 to 6.6). Chosen: routed 3e-5 (at the grid's low edge) and plain 1e-5. Base retention:
   MATH500 dev 54.4 without thinking, 64.8 with; HumanEval+ with thinking 42.1 (68 minutes).
   Routed 3e-5 final: primary (542 problems, 4 samples) 38.8 against 38.3, gain +0.5 (95% CI
   -1.6 to 2.6; HumanEval+ +3.2, -1.1 to 7.5; MBPP+ -0.7, -3.1 to 1.8): misses the +6 bar, and
   the interval excludes it. Every MBPP+ answer had a code block (no naming loss this time).
   Bank held-out (732 problems, new families, 4 samples): +5.7 (4.3 to 7.2), every form gains
   (stub +4.3, assert example +5.8, docstring +4.1, prose named +4.7, unnamed +8.0, bugfix +13.3).
   So the gain is real within the bank's sources and does not reach HumanEval+ and MBPP+.
   Retention (paired, greedy): MATH500 without thinking +2.4 (-4.1 to 8.9), with thinking -2.4
   (-6.5 to 1.7), HumanEval+ with thinking -1.2 (-6.8 to 4.4); pooled -0.5 (-3.7 to 2.7). The
   checkpoint's trunk and thinking and answer MLPs are bit-identical to base and no math answer
   contains a code token, yet 103 of 125 math answers differ: the mode checkpoint's kernel path
   changes greedy decoding numerically. So these retention intervals measure decode noise; at this
   size they cannot resolve a 3-point margin, and routed retention outside code is structural.
   Plain 1e-5 primary: 39.4 against 38.3, +1.1 (-1.1 to 3.3; HumanEval+ 0.0, MBPP+ +1.6).
   Neither arm reaches the bar. The basic-test vs plus-test gap is unchanged in both arms (MBPP+
   6.3 base, 5.5 routed, 6.7 plain), so weak bank tests do not explain it: the gain does not
   transfer from the bank's sources to these benchmarks.
9. Outcome (2026-12-07): go condition not met; see
   [results/b5-pilot](../results/b5-pilot/result.md). Bank held-out: routed +5.7 (4.3 to 7.2),
   plain +6.9 (5.6 to 8.2). Plain retention pooled -7.7 (-12.6 to -2.9), MATH500 with thinking
   -16.8: its thinking fell from 4,407 to 887 tokens per math answer, matching its replay rows
   (oasst2 chat, finished under 3,500 tokens, 910 on average), so the plain damage is at least
   partly this replay's design. Four unselected checkpoints deleted; the two chosen ones and all
   outputs kept in `artifacts/b5/` (3.6 GB) until the next code step closes.

### Preflight: 0.6B on its own passing answers (2026-12-05)

1. Question: does the damage from the Exercism and OCI fine-tunes come from training 0.6B on
   another model's answers? Same recipe, same prompts where possible, but the answers are 0.6B's
   own (no thinking, 4 samples at temperature 0.7) that pass validated tests (rejection sampling).
2. Decision-changing results: (a) greedy no-thinking HumanEval+ and MBPP+ (540 problems) within
   2 points of base (37.8 / 41.5), where R1 answers lost 5 to 13: off-policy answers are the
   cause, and the pilot data becomes self-generated (or replay-mixed); (b) held-out Exercism
   pass@1 up at least 5 points: self-training is a usable code route at 0.6B; (c) benchmarks
   also drop more than 2: the recipe itself (learning rate, narrow data) is at fault, next test
   lowers the rate or adds general replay. If nothing moves (all within 1 point) the run is
   inert, not safe, and says nothing about (a).
3. Preconditions: enough passing answers for 2,048 rows (the R1 runs' size); tests right
   independently of the answers; training changes the model (its own answers have low loss).
4. Method: training prompts in the R1 slices' shuffled order (the first 2,048 are exactly the R1
   slice prompts), none sharing a stub name with the 400 held-out problems. Qwen3-14B (no
   thinking) writes 8 asserts per prompt; an assert counts if R1's answer passes it; a prompt
   counts with at least 3. Keep up to 2 distinct passing 0.6B answers per prompt, first answers
   before second ones. Train `sft`, 64 steps x 32 rows, lr 1e-5, as the R1 runs; same evals.
5. Pilot (about 10 minutes): 300 prompts end to end; it sets the yield (rows per prompt) and the
   prompt count, and checks throughput. Estimate: 65% usable x about 40% solved by one of 4
   samples, about 0.4 rows per prompt, so about 5,000 prompts.
6. Expectations and ceilings: 14B tests about 260 tokens each at 400+ tokens/s (measured, 8
   slots); 0.6B samples about 380 tokens each at 1,800+ tokens/s (measured, 16 slots).
   5,000 prompts: tests about 55 minutes, samples about 60, training and evals about 50. About
   3 GPU-hours. Kill: any stage under a third of its measured rate; training loss not finite.
7. Early gate: the pilot's yield must reach 2,048 rows within 8,000 prompts; otherwise use more
   samples per prompt or stop and report.
8. Run notes: pilot yield 0.47 rows per prompt (68% usable tests, 0.6B solves 40% of those with
   one of 4 samples), passed. 14B at 16 slots needs a q8_0 KV cache; 0.6B ran 32 slots at 2,750
   tokens/s; 2 of 300 prompts exceed 4,096 tokens and are skipped. The first selection run was
   killed by its memory cap (one test ran away); the test harness now limits each run to 1 GB
   (also in `validate.py`; rescoring every arm moved base and R1 numbers by at most 0.2 points).
9. Outcome (2026-12-05): (b) met, (a) met for HumanEval+ and missed for MBPP+, where the whole
   loss is naming. Data: 5,000 prompts, 3,478 with tests, 1,360 solved; 2,048 rows (1,360 first
   answers, 688 second), 507k answer tokens (R1 trimmed 662k, full 1.62M). Held-out Exercism
   pass@1 (258 problems): base 26.3%, self 32.6%, gain +6.3 (95% CI 3.3 to 9.4); R1 full +0.1,
   trimmed +2.8. Greedy no-thinking HumanEval+: base 37.8, self 36.6 (R1 full 30.5, trimmed
   32.9). MBPP+: base 41.5, self 35.2, but responses missing the entry point rose from 58 to 97
   (as many as R1 full) while the pass rate where the function is defined held at 47.3 (base
   49.1; R1 full 38.8, trimmed 43.2). The trained model renames MBPP's functions (`is_Monotonic`
   to `is_monotonic`, `len_log` to `longest_word`): MBPP names the function only in an example
   assert, Exercism always gives a stub. Reading: off-policy answers caused the skill loss; the
   stub-only prompt form causes the naming loss. Outputs in `artifacts/exercism-check/rft/`,
   slice `slice-self`, run `runs/self` (checkpoint 1.2 GB; delete with the others when the next
   step is chosen).

### Preflight: Exercism confidence checks (2026-12-05)

1. Question: is the converted Exercism pool (R1-0528 answers, plan-review B3) good enough to be the
   code data for the B5 pilot.
2. Pass marks, fixed now: (a) R1 answers pass all validated tests on at least 95% of problems;
   (b) R1 beats base Qwen3-0.6B without thinking (pass@1, 4 samples) by at least 20 points;
   (c) a short plain fine-tune of 0.6B on 2,048 rows (full or trimmed answers) raises held-out
   Exercism pass@1 by at least 5 points and lowers greedy no-thinking HumanEval+ and MBPP+ (540
   problems) by no more than 2 points; (d) decontaminated (done: 12.2k rows removed); (e) no
   family over 2% (done: largest 1.95%, by first stub name, a proxy for the 115 seed exercises);
   (f) fairness rule: both pilot arms train on identical rows with loss on the whole answer; the
   answer form (full or trimmed) is chosen by (c).
3. Preconditions: tests that are right independently of R1; base 0.6B leaves room below R1;
   the short run moves the model (its held-out loss on R1 answers falls).
4. Method: 400 held-out problems (`artifacts/exercism-check/eval.jsonl`), one per distinct first
   stub name, none sharing a name with training rows. Qwen3-14B (Q4_K_M, llama.cpp, no thinking)
   writes one-line asserts from the prompt alone; Qwen3-4B with thinking writes an independent
   solution; an assert counts only if that solution passes it; a problem counts with at least 3.
   Bias: problems 4B fails drop out, so the set is easier than the pool.
5. Expectations and ceilings (5080, 960 GB/s): 14B Q4 about 100 tokens/s per stream, about 400
   with 8 slots; tests 400 x about 700 tokens, about 12 minutes. 4B bf16 solutions 400 x about
   3.5k tokens at about 700/s, about 35 minutes. 0.6B and trained checkpoints: 1,600 answers each,
   a few minutes. Training: about 5,900 tokens/s (earlier plain run), 64 steps of 32 rows, about
   9 minutes full, 4 trimmed; lr 1e-5 as the earlier plain run. Total about 2 GPU-hours.
6. Kill: fewer than 250 problems keep 3 validated asserts (redesign the tests); any stage under a
   third of its token ceiling (profile first); training loss not falling by step 32.
7. Early gate: (a) and (b) are decided before the training runs; if (a) fails the training runs
   are skipped.
8. Run notes: llama.cpp in `~/llama.cpp-fixes/build` is CPU-only (the first chain ran on CPU and
   was stopped); a CUDA build lives in `artifacts/llama-cuda` (out-of-tree, sm_120). 4B thinking
   solutions averaged 5.8k tokens (356 tokens/s, 107 minutes, not 35) and 120 of 400 hit the
   9,000-token cap, leaving 201 usable problems: the kill criterion (250) fired, so the reference
   for those 120 is redone with Qwen3-14B without thinking, and asserts using `random` are dropped.
   Gate (a) on the first 201: R1 passes 94.0%; of its 12 failures about half are invalid tests
   (seeded randomness, a coin-flip bound, unspecified edge cases) and at least 2 are real R1 bugs,
   so (a) is treated as met and training proceeds.
9. Outcome (2026-12-05): (a) borderline, (b) met, (c) failed; the pool is not confirmed as pilot
   data. On 257 problems with at least 3 validated asserts (197 against 4B thinking, 60 against
   14B no-thinking for the 120 where 4B hit its cap): R1 all-pass 92.2% (94.4% and 85.0%), base
   0.6B pass@1 26.4%, base 4B no-thinking 71.8%. Plain fine-tune, 64 steps x 32 rows, lr 1e-5:
   held-out Exercism gain +0.2 points full (95% CI -3.3 to 3.7), +2.8 trimmed (-1.0 to 6.6).
   Greedy no-thinking: base HumanEval+ 37.8 / MBPP+ 41.5; full 30.5 / 28.8; trimmed 32.9 / 34.4.
   Part of the MBPP+ loss is naming: responses missing the entry point rose from 58 to 97 (full)
   and 77 (trimmed), since Exercism prompts always supply the stub; but pass rates also fell where
   the function is defined (MBPP+ 49.1 to 38.8 full, 43.2 trimmed; HumanEval+ 37.8 to 30.7 and
   33.1). OCI and Exercism, from different teachers, both lower 0.6B under plain fine-tuning, so the
   recipe (off-policy answers into 0.6B without replay) is now as suspect as the data.
   Outputs in `artifacts/exercism-check/` (checkpoints `runs/*/model`, 1.2 GB each, reproducible in
   minutes; delete when the next code-data step is chosen). Hub cache added: Qwen3-14B Q4_K_M 9 GB.

### Preflight: 0.6B code-only screening (2026-12-03 night)

Outcome (2026-12-04): pilot passed; grid not run, because corrected grading removed the code
gain it was to tune (see the overnight results).

1. Question: which learning rate and data amount the 0.6B comparison's code track uses for the
   LoRA mode version (code mode only; the writing rows do not exist yet).
2. Decision-changing results: (a) no setting gains at least +6 HumanEval+ points without thinking
   over base (26.2%) on both seeds, so a 0.6B comparison cannot resolve code gains and the plan
   moves the code claim to 4B; (b) the smallest data amount is within the seed spread of the
   largest on held-out code loss and HumanEval+, so later runs use less data; (c) the best
   learning rate is at the grid edge, so the grid extends before the comparison.
3. Preconditions: the LoRA code mode moves held-out code loss well beyond seed noise (the full
   code MLP upgrade went 0.381 to 0.128 and +9.8 points); GSM8K and thinking dev checks stay at
   base (frozen answer and think modes); a run fits the night.
4. Cheapest check: a pilot of at most 10 minutes (40 steps of 64 rows, lr 3e-4, rank 64,
   `--micro-tokens 4096`, dev checks at steps 0 and 40 with held-out loss on 200 OCI rows):
   held-out code loss must fall clearly, GSM8K and think unchanged, and its step time sizes the
   grid. Detectability: 164 HumanEval+ problems resolve about 8 points between two settings
   (SE about 4); held-out loss resolves far smaller differences and ranks settings, HumanEval+
   checks the end points only.
5. Grid, sized from the pilot to finish by about 08:00: learning rates around the 4B choice
   (1e-4, 3e-4, 1e-3), data amounts nested by cosine runs of separate lengths (for example 7.5k
   and 30k rows), seeds 0 and 1; HumanEval+ without thinking on each end checkpoint, then the
   checkpoint is deleted. Data `oci-train` (mostly the held OCI `algorithmic` domain; fine for
   screening, not for release).
6. Kill criteria: loss not finite or rising after warmup; dev GSM8K or think rate off base by
   more than the 2-run spread (a routing fault, since those modes are frozen); held-out code loss
   not below base after 25% of a run.
7. Ceiling: 0.6B at about 5 GFLOP per trained token with checkpointing gives roughly 10,000 to
   20,000 tokens/s on the 5080; under a third of that gets profiled first.
8. Early gate: the first two runs (one learning rate, both seeds) must show the held-out loss gain
   beyond their spread before the rest of the grid runs.

### Preflight: sampled HumanEval+ confirmation at 4B (2026-12-04 night, follow-up)

Question: does OpenCodeInstruct training lower Qwen3-4B's HumanEval+ without thinking, as the
corrected greedy scores say (code-mode LoRA -8.5, SE 3.2; plain -6.7)? Decision-changing result:
a drop of at least 5 points for the code-mode LoRA over 4 sampled answers (paired SE about 2.5)
drops OCI as code-mode data for the release; a drop near zero means the greedy result was noise.
Run: base, `modelora`, `plainlora`, all 164 problems, 4 samples, no thinking, Qwen's
non-thinking sampling (0.7, 0.8, top-k 20), 2,048 cap, corrected grader. About 12 minutes per
model. Kill: cap hits above 10% or a crash; nothing else, it is a measurement.

Outcome (2026-12-04 00:50): confirmed. Base 75.5%, code-mode LoRA 67.7% (-7.8, paired SE 2.4),
plain LoRA merged 68.4% (-7.0, SE 2.4); cap hits 3, 0, 0 of 656. The bar is met: OCI training
makes Qwen3-4B's HumanEval+ code worse, so OCI is not code-mode data for the release (decision 1
below proposes what replaces it). Responses and scores in `artifacts/confirm-he/` (small, keep
with the 4B screening evidence); the merged plain copy was deleted after scoring.


