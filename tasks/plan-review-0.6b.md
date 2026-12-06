# 0.6B comparison: element-by-element review (2026-12-05)

Scope: everything the release plan ([release-prototype](release-prototype.md): plans v2 to v5,
writing target, BitDraft fold-in) asks of the 0.6B four-version comparison, checked against what
we now know: corrected grading, OCI training makes code worse, reachability at 4B. Drafted by
Claude, reviewed by Astra (GPT-6.2 Astra, high effort), revised. "(Astra)" marks a fix Astra
changed or added. Severity: **B** blocks the comparison, **M** would mislead a result, **m**
minor. Nothing here is authorized to run; each GPU step needs its own go.

## Verdict

Do not start the four-version comparison. No configuration has yet shown a real gain. Every code
gain so far was the scoring bug, and the only writing run broke tasks. The next step is one
controlled 0.6B code pilot on verified data that beats the student, comparing routed and plain
training on identical rows (B5). The four versions, the learning-rate x data grid, writing
training and 4B all wait on its outcome.

## A. The claim

1. **Goal wording (M).** The task goal names "the code-mode upgrade result" as the claim; its
   code gain was the grading artifact and only retention survives. Fix (Astra): state two claims
   separately: (a) a routed upgrade gains and keeps the other modes; (b) a tuned plain fine-tune
   damages them at comparable gain. Each needs its own evidence.
2. **No gain anywhere yet (B).** A frozen mode is unchanged by construction, so retention without
   a gain shows plumbing, not the claim. Fix: the B5 pilot before anything else.
3. **Thinking-mode code (M).** At 4B, base's thinking already leads to correct code 90% of the
   time and the remaining failures are wrong plans, which a code-MLP upgrade cannot change. Fix
   (Astra): keep no-thinking code as the primary endpoint; the 4B result covers one adapter
   trained on OCI and 70 prefixes, so it does not settle 0.6B (see F3).

## B. Code data

1. **Retire OCI (B).** Written by Qwen2.5-Coder-32B (older than Qwen3) with tests written by the
   same model; the `algorithmic` domain (78% of shard 1) is rewrites of TACO contest problems
   whose rights NVIDIA disclaims. Training on it: 0.6B -4.3 (SE 3.7, unresolved), 4B -7.8
   (sampled, SE 2.4). Fix: no OCI in training, replay or checkpoint selection.
2. **Qualify the accepted answers, not the teacher (B, Astra).** Rule (2026-12-05): no data
   trains a model until its quality is shown. On a small sample of the chosen source, compare
   Qwen3-4B answers with rejection-sampled 0.6B answers at the intended decoding settings:
   accepted yield, correctness under tests the answers were not filtered on, distinct problems
   covered, difficulty, cost per accepted problem. Benchmark averages and teacher age do not
   establish these.
3. **One rights-cleared function-form source (B, Astra).** Start with one source. Keep the tests
   used to accept answers separate from the tests used to verify them. Check statement ancestry
   and overlap with benchmark task families before generating. Candidates still to audit:
   self-oss-instruct prompts (ODC-By, function form, StarCoder2-written tests: weak verification),
   `microsoft/rStar-Coder` (CC BY 4.0; seeds may carry the TACO/APPS claim), MBPP train and
   validation (small; must not overlap MBPP+). KodCode and LeetCodeDataset licences unverified;
   LeetCode also feeds LiveCodeBench. CodeContests and open-r1/codeforces are admitted only by
   row matching and are stdin/stdout form.
   Public sets from recent open models, sampled on CPU (2026-12-05, Philip's go; 20 to 200 rows
   each in `artifacts/data-audit/`, delete once a source is chosen). None is function-form,
   test-verified, everyday Python without thinking:
   - Exercism (Nemotron CP v2, CC BY 4.0): 79k synthetic variants of 115 Python Exercism
     problems; R1-0528 answers without thinking, in aider's whole-file edit format with a long
     system prompt; no tests, so unverified; the `uuid` field is constant. Closest to our form.
   - OpenCode v1 `general` (CC BY 4.0, Qwen3-Coder-480B, questions by gpt-oss-120b): about half
     the rows repeat a question (with and without AGENTS.md); 25% answer directly with no tool
     calls, the rest write files through OpenCode tools. Explanations, debugging, React and Python.
   - Contest sets: Nemotron v1 code (R1-0528, thinking only in the sample; prompts left empty and
     must be rebuilt from TACO/APPS/CodeContests), CP v2 Python (open-r1/codeforces and
     CodeContests, generator unstated, thinking), SYNTHETIC-2 verified (only 12.7k code rows,
     HackerRank/TACO-style statements, R1-0528), Superior-Reasoning (gpt-oss-120b, AtCoder and
     Codeforces). Stdin/stdout form and contest ancestry.
   - Repo work: CoderForge (Qwen3-Coder-480B, per-row MIT/BSD, median 60 agent turns), Nemotron
     SWE v1 (agent sessions), Cascade-2 `swe_agentless` (DeepSeek-V3.2, single turn: issue plus
     code to search/replace patch, thinking; NVIDIA Open Model License, not checked).
   - Maple (Qwen3.5-122B, CC BY 4.0): full-stack web apps, thinking, median 15.6k-character answers.
   - UltraData-SFT-2605 no-think `Code` (Philip accepted the terms 2026-12-05): prompts reused from
     OCI (47% of 24 files), OpenCodeReasoning 1 and 2, rStar-Coder, KodCode (non-commercial) and
     AM-Thinking; answers regenerated by a model neither the card nor the MiniCPM5 pages name, so it
     fails the known-provenance rule. Answers are code only (median 591 characters). On 600 rows
     matched to OCI, run against OCI's tests in a sandbox with function names aliased: 78.9% pass
     all tests where OCI's own answer does (a lower bound: OCI's tests assume OCI's interface);
     1.2% of answers contain corrupted characters in code (`== 부` for `== 0`). Not for training.
   Option 2 (Philip, 2026-12-05: "try the first two"): `artifacts/data-audit/option2/pool.jsonl`,
   plain single-turn chat converted from Exercism (72,628 distinct prompts, about 13.8k distinct
   stub functions; aider boilerplate removed, the stub shown as a fenced file, the whole-file listing
   turned into a plain fence) and OpenCode `general` rows with no tool calls and no custom AGENTS.md
   (2,776 distinct). Answers: Exercism median 3.1k characters (approach, code, explanation),
   OpenCode median 1.3k. Of 1,500 Exercism answers, 99.1% import cleanly and define the stub's
   names; correctness is untested (no tests). 396 rows share a 13-gram with 18 HumanEval+/MBPP+
   problems and must be dropped. Deciding whether it beats the base needs tests per prompt
   (e.g. teacher-written tests kept only when the R1 answer passes them) and a GPU comparison.
   Confidence checks (2026-12-05, Philip's go; details in release-prototype's Exercism preflight):
   R1 answers 92% correct on validated tests and 66 points above base 0.6B, but a short plain
   fine-tune lowered HumanEval+ by 5 to 7 and MBPP+ by 7 to 13 points and barely moved held-out
   Exercism. Not confirmed as pilot data.
   Self-answers (2026-12-05): 0.6B's own test-passing answers on the same prompts, same recipe:
   held-out Exercism +6.3 points (CI 3.3 to 9.4), HumanEval+ -1.2, MBPP+ skill held (47.3 vs
   49.1 where the function is named right) but naming broke as with R1. Off-policy answers
   caused the skill loss; stub-only prompts cause the naming loss. See release-prototype.
   Hub cache added for this audit: Exercism 0.7 GB, OpenCode `general` 5.5 GB, 24 UltraData files
   about 0.7 GB; delete with `artifacts/data-audit` once a source is chosen.
4. **Task form (M).** Fix (Astra): declare the intended use and its task mix first, mostly
   function form, and include ordinary prompts where the model decides whether to open a code
   fence; Code2Bench asks for a fence explicitly, so it never tests that decision. Report
   results per form.
5. **The pilot (B, redesigned with Astra).** One frozen bank of accepted examples. Arms on
   identical rows and target exposure: base; full code-MLP mode; full-parameter plain fine-tune
   with size-matched self-replay of base 0.6B answers in both thinking settings. Small equal
   search budget per arm. Primary endpoint fixed in advance: no-thinking pass@1 averaged per
   problem over HumanEval+ and MBPP+ (540 problems, 4 samples), which detects about 5.5 points
   at 80% power against about 13 for 100 problems (re-estimate from real paired variation).
   Go: gain of at least 6 points with paired lower bound above zero, and routed retention lower
   bound above the agreed damage margin; an interval covering both zero and a useful gain is
   "inconclusive". Confirmation on separate IDs.
   Readings: plain gains and routed does not, so look at routing, fence entry or optimization;
   neither gains, so the data or measurement is wrong; both gain and both retain, so the
   comparative claim fails.
6. **Old slices (B for release use).** `oci-*` and `ot3-*` hold OCI algorithmic, math and
   codegolf rows and predate `--complete-only`. Fix: excluded from release training, replay and
   selection; kept only as named test fixtures.

## C. Writing (answer-mode) data

1. **Philip's edits (B for rewriter qualification only, Astra).** The edits gate the chosen
   target and audit the rewriter. Prompt repair, correctness rubrics, split design and rater
   recruitment can proceed without them.
2. **The rewriter must beat base (B).** A larger Qwen carries the same habits; the 5080 fits
   about Qwen3-14B at 4 bits. Fix (Astra): use the 8 held-back families once, blind, as a filter
   that can catch a bad rewriter, not prove a good one; if promising, qualify on fresh families.
3. **Whose answers at 0.6B (M).** Rewriting cannot fix wrong content, and 4B answers would mix a
   capability gain into a style change. Fix (Astra): each student's own verified answers in
   their original context; at 0.6B score preservation and task completion in both settings, and
   keep general prompts in the audit so correctness filtering does not quietly turn writing into
   math and code.
4. **Correctness of general answers (B for a writing claim, Astra).** "Keep every claim" keeps
   errors, and a good newcomer answer may need an added true fact. Fix: per task, specify required
   facts, permitted additions and forbidden errors; an independent reviewer checks correctness.
5. **Synthetic newcomer and expert phrasings (M).** Base 4B wrote them; experts read stiff, #13
   and #23 drift. Fix (Astra): real prompts for training, but expertise inferred from jargon
   confounds audience with topic; use explicit audience cues and human-checked same-task pairs,
   including held-out phrasings.
6. **Answer mode also writes no-thinking math and instruction answers (M).** Fix: on every
   writing run, disjoint GSM8K, IFEval and HumanEval+ checks in both settings, including answers
   after a saved correct thinking prefix (the StackExchange LoRA garbled correct reasoning).
7. **Follow-ups (M, Astra).** Renderer is single-turn. Fix: no follow-ups at 0.6B; the claim is
   single-turn until a multi-turn renderer is qualified.
8. **Audit split misses a condition (B for writing, Astra; verified).** The 8 held-back tasks
   include no coding task without thinking (3 coding, all with thinking). Fix: re-draw the split
   stratified by kind and thinking before Philip's edits are viewed.
9. **Writing power (M, Astra).** 200 judgments over about 50 families: if judgments within a
   family agree strongly, the effective sample nears 50 and about 70% preference is needed for
   80% power, not 60 to 64%. Fix: estimate within-family agreement on a separate panel; rate
   whether each answer meets that audience's stated needs, so a uniformly shorter answer cannot
   win both variants.

## D. The four versions

1. **Full MLP swap (m).** Fits at 0.6B (264M trainable). 4B needs an 80 GB card.
2. **LoRA swap (m).** Fix (Astra): fixed rank for the pilot; rank axis only if it would change
   the release choice.
3. **Merged LoRA (M).** Same checkpoint as routed; static inference sums both adapters on every
   token. Fix (Astra): report code-only and joint merges separately so adapter interference shows.
4. **Plain with self-distilled replay (B).** Not built. Fix: full-parameter, identical target
   rows and weighting, size-matched replay of base answers in both settings from licence-clean
   prompts.
5. **Equal tuning budget (B for comparative claims).** Fix (Astra): an equal, explicit search
   budget per independently trained arm, with learning rates suited to each arm; the replay
   fraction is tuned inside plain's budget; the merge inherits its checkpoint. Report target
   exposure, replay tokens and GPU time.
6. **Joint upgrade hides attribution (B, Astra).** Plan v3 changes code and answer modes
   together, and the answer mode decides whether code mode runs at all. Fix: on the same prompts
   evaluate code-only, answer-only and both, and measure code entry, correctness after entry and
   end-to-end correctness.

## E. Screening and stopping

1. **Select on execution, not loss (B).** OCI held-out loss fell 0.380 to 0.208 in 40 steps
   while HumanEval+ dropped; the screening preflight ranked by loss. Fix: rank by test-graded dev
   pass rate; loss only as a sanity check.
2. **Dev code items are OCI (B).** `artifacts/dev/v2`/`v3` code items are OCI algorithmic tasks
   with OCI's own tests. Fix (Astra): independent tests, plus a dev stratum from outside the
   training source; a held-out split of the new source alone repeats the transfer mistake.
3. **Dev resolution (M).** Fix (Astra): size from paired discordance and the smallest useful
   gain; at 0.21 discordance 100 tasks give about plus or minus 9 points, so screening 6-point
   differences needs more; choose among few checkpoints.
4. **Prefixed dev items (M).** They come from 4B's thinking and the builder keeps only finished
   answers whose first fence follows the thinking. Fix (Astra): same-size prefixes, with cap
   failures and code-inside-thinking reported as separate strata.
5. **`think_rate` counts tokens (M, Astra).** It does not check the eventual answer. Fix: grade
   the answer and report cap hits.

## F. Benchmarks and grading

1. **Floors and headroom (M).** Qwen3-0.6B reports 27.9 on GPQA Diamond without thinking (chance
   25); AIME/HMMT 2026 and hard LiveCodeBench are likely near zero. 0.6B has never been scored on
   Code2Bench, LiveCodeBench, MBPP+, IFEval, IFBench or GPQA (GSM8K dev: 58%). Fix (Astra):
   choose 0.6B gates by headroom in the direction that matters (a high base score detects damage
   well) and detectable effect, calibrated on IDs outside the frozen final split.
2. **Grader audits on trained models too (B for a headline grader, Astra).** Base-only failure
   reads miss false passes and errors specific to a trained model's format, the HumanEval+ bug's
   pattern. Fix: blind audit of passes, failures and paired disagreements, base and trained.
3. **Code inside thinking happens at 0.6B (M, Astra; verified).** My draft proposed dropping the
   return-to-thinking checks because 4B never does it. 0.6B wrote a code block inside its
   thinking in 12 of 164 HumanEval+ answers (6 passed); those blocks route through the code
   mode. Fix: keep a descriptive path check; 12 cases cannot support a gate.
4. **MATH500 inspected at 0.6B (m).** Disclose; the "never inspected 250" applies to 4B.
5. **Proxies (M, Astra).** IFEval scores explicit constraints only; rate factual correctness and
   usefulness separately. Code2Bench gives library tasks their reference imports; report the
   self-contained and library strata separately.

## G. Statistics and gates

1. **Gates (B, Astra).** Freeze a useful gain, a matching tolerance and damage margins; show
   routed non-inferiority and plain damage at overlapping gains with a direct paired difference;
   otherwise report which claim is unresolved.
2. **Endpoints (M).** Freeze primary endpoints, weights, thinking setting and candidate before
   confirmation; cluster by problem or writing family; report seeds separately.

## H. Compute, records, process

1. **4B compute (m for 0.6B).** A 4B routed LoRA trains locally (10.6 GB peak), so a 4B transfer
   check needs no purchase. Targets for 4B must be qualified for 4B: a teacher that beats 0.6B
   says nothing about 4B.
2. **Retention (m).** Keep responses, paired scores and grader revisions; they answered F3
   without a GPU. Checkpoint deletion stays Philip's decision.
3. **Process (M, Astra).** Replace "read 20 failures" with review of paired disagreements and a
   sample of agreements, plus a regression test for each confirmed grader bug. Fix stale headline
   tables: the code-mode-upgrade table still shows 26.2% under its correction.

## Order of work (proposed, each GPU step on its own go)

1. CPU, about a day: freeze endpoints, margins and gates; audit one function-form source
   (licence, ancestry, independent tests); estimate discordance from saved outputs; re-draw the
   writing audit split; fix the stale table. Philip edits the page in parallel.
2. GPU, a few hours: 4B answers vs 0.6B self-sampling on a small sample of that source; price
   generation, training and evaluation.
3. GPU, about a day: the B5 pilot (base, routed full code mode, plain with replay).
4. If it passes: a second seed, then a local 4B LoRA transfer check with 4B-qualified targets.
   If not: spend the budget on the identified cause; the four versions and Ultra wait.
