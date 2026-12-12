# Data licence ledger

A source enters release training only with a permissive licence, known provenance and
no known third-party claim. Prompts carry the rights question even when responses are regenerated. Every admitted
source's attribution duty goes into the release data card. Evaluation-only use (benchmarks, dev
checks) is listed separately and never trains.

Audited 2026-12-03 from dataset cards, Hugging Face metadata, the source papers and maintainer
statements. Revisions are the dataset repository commits on that date; record per-file hashes
when a slice is built.

## Decisions from the earlier experiments

These are the recorded source decisions, including held and excluded sources.
The Writer rehearsal uses only synthetic examples. No new dataset was admitted during
the restart. Check the actual row, intended use and current terms before relying on this ledger.

| Source | Status | Use |
| --- | --- | --- |
| OpenCodeInstruct, `generic` domain | admitted, attribution | code-mode rows |
| OpenCodeInstruct, `algorithmic` domain | held for Philip | code-mode rows |
| OpenThoughts3 code, `nvidia/OpenCodeReasoning` rows from CodeContests or open-r1/codeforces | admitted per row, attribution | thinking-then-code rows |
| OpenThoughts3 code, other `nvidia/OpenCodeReasoning` rows (TACO, APPS) | excluded | |
| OpenThoughts3 code, `stackexchange_codegolf` | excluded | |
| OpenThoughts3 math | excluded | |
| StackExchange writing slice (`artifacts/data/se-writing`) | excluded from training | dev chat prompts only |
| Base Qwen3 answers (replay, rewrite sources) | admitted | replay, writing |
| BitDraft's admitted sources | admitted with Plan v5 filters | writing and replay prompts |
| GSM8K train | evaluation only | dev checks |
| Exercism prompts (Nemotron Competitive Programming v2; R1-0528 answers used only as test references) | proposed, attribution; needs Philip's confirmation | code prompt bank |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` prompts (StarCoder2 answers used only as test references) | admitted (BitDraft list), attribution | code prompt bank |
| `deepmind/code_contests` statements and tests | admitted, attribution | code prompt bank, contest form |
| Qwen3-14B-written unit tests (Apache 2.0) | admitted | code prompt bank verifiers |

## OpenCodeInstruct

`nvidia/OpenCodeInstruct`, revision `8f3ba5b`, CC BY 4.0, NVIDIA; card: "ready for
commercial/non-commercial use". Technical report arXiv:2504.04030 (Ahmad et al., 2025).

- Responses, unit tests and judgements: Qwen2.5-Coder-32B-Instruct (Apache 2.0); seed tasks
  and skill tags: Qwen2.5-32B-Instruct (Apache 2.0). No closed-model or Llama output, so no
  provider terms or naming clause.
- `generic` seeds: Python functions with docstrings from GitHub, mined "following" SelfCodeAlign
  (Wei et al., 2024), whose seeds are The Stack v1 functions (permissively licensed files only,
  `bigcode/python-stack-v1-functions-filtered-sc2`). The report does not name its corpus
  itself; the Stack v2 is not identified as the source. The seed code was discarded; only an
  LLM-written task survives. Residual risk low.
- `algorithmic` seeds: 25,443 TACO problems (AIZU, AtCoder, CodeChef, Codeforces, Codewars,
  GeeksForGeeks, HackerEarth, HackerRank, Kattis, LeetCode), mutated and crossed by
  Genetic-Instruct, so each task is an LLM rewrite derived from a contest statement. TACO is
  Apache 2.0 for its own authorship but credits web-crawled statements and says of HackerRank
  "We don't know what the legal rights or data licenses of HackerRank" are. NVIDIA's
  OpenCodeReasoning maintainer (Wasi Ahmad, also this report's first author) wrote on
  2025-04-15: "We are not allowed to re-distribute `APPS` and `TACO` questions"
  ([discussion 4](https://huggingface.co/datasets/nvidia/OpenCodeReasoning/discussions/4)).
  Derivatives of those statements carry that claim. Held for Philip: recommended to train
  only on `generic` rows for the release. The current `oci-train`, `oci-replay`, `oci-heldout`
  slices and dev set code items are mostly `algorithmic` (78% of shard 1).
- Decontamination: n-gram against its evaluation benchmarks (HumanEval(+), MBPP(+),
  LiveCodeBench v4, BigCodeBench); our own overlap scan applies regardless.
- Attribution: "OpenCodeInstruct, NVIDIA, CC BY 4.0", link to the dataset and licence, cite
  the report, state that rows were filtered (passing tests, closed code fences) and reformatted
  (empty thinking prepended).

## OpenThoughts3 code

`open-thoughts/OpenThoughts3-1.2M`, revision `61bcf9d`, Apache 2.0. Answers by QwQ-32B
(Apache 2.0), 16 per question. Per-row `source` field; the Hugging Face viewer's index (first
90,000 rows, all code) shows exactly two code sources: `nvidia/OpenCodeReasoning` (45,387) and
`stackexchange_codegolf` (44,613). The remaining 160,000 code rows are not indexed; check the
field per row when building a slice and refuse unknown sources.

- `stackexchange_codegolf`: StackExchange content is CC BY-SA; dropped.
- `nvidia/OpenCodeReasoning` (CC BY 4.0) questions come from TACO, APPS, CodeContests and
  open-r1/codeforces. NVIDIA does not redistribute the TACO and APPS questions (above), while
  OpenThoughts3 copies the question text. Admit a row only when its question is matched in
  `deepmind/code_contests` (CC BY 4.0) or `open-r1/codeforces` (ODC-By 4.0), which also supply
  its tests; drop everything else. Matching is by normalized statement text; a row with no
  match or no tests is dropped.
- Math rows: sourced from sets such as `ai2-adapt-dev/openmath-2-math` (MATH/AoPS lineage,
  excluded as in BitDraft). The existing slices `ot3-slice-4k`, `ot3-natural-8k` and
  `ot3-heldout-8k` contain math and codegolf rows and are not release-clean.
- Attribution: OpenThoughts (Guha et al., 2025, arXiv:2506.04178), Apache 2.0 notice;
  OpenCodeReasoning (NVIDIA, CC BY 4.0); CodeContests (DeepMind, CC BY 4.0, which credits
  Codeforces, Description2Code (MIT) and CodeNet (Apache 2.0)); open-r1/codeforces (Hugging Face,
  ODC-By 4.0, statements from codeforces.com).

## BitDraft's admitted sources

From `~/BitDraft/benchmarks/definitions/retrain-sources-v1.json` (audited there 2026-11-22, not
re-verified here). Prompts only; responses come from base Qwen3 (Apache 2.0). Plan v5 filters
apply on top.

| Source | Licence | Filter here | Attribution |
| --- | --- | --- | --- |
| nvidia/Nemotron-Post-Training-Dataset-v2 (chat, code, stem, multilingual) | CC BY 4.0 rows only | per-row licence field; math split excluded | NVIDIA, CC BY 4.0 |
| allenai/WildChat-4.8M | ODC-By | not toxic or redacted; user turns only; pasted third-party documents dropped | AI2, ODC-By, cite WildChat |
| OpenAssistant/oasst2 | Apache 2.0 | human prompts | notice |
| CohereLabs/aya_dataset | Apache 2.0 | | notice |
| bigcode/self-oss-instruct-sc2-exec-filter-50k | ODC-By | | BigCode, ODC-By |
| bigcode/commitpackft | MIT card | per-file permissive licence | per-file notices |
| allenai/qasper | CC BY 4.0 | | AI2, CC BY 4.0 |
| emozilla/pg19 | Apache 2.0, public-domain texts | | notice |
| ccdv/govreport-summarization | US government works | | source credit |
| glaiveai/glaive-function-calling-v2 | Apache 2.0 | | notice |
| NousResearch/hermes-function-calling-v1 | Apache 2.0 | prompts only | notice |
| Team-ACE/ToolACE | Apache 2.0 | prompts only | notice |
| nebius/SWE-rebench-openhands-trajectories | CC BY 4.0 | per-repository licence; 60 gate repositories reserved | Nebius, CC BY 4.0 |
| microsoft/orca-math-word-problems-200k | MIT | GPT-4-family questions: residual terms risk, recorded | notice |

Excluded there and here: MATH and AoPS-derived sets, ultrachat (closed-model generations),
dolly (CC BY-SA), SWE-Gym OpenHands trajectories (closed models), open-perfectblend, every
benchmark.

## Evaluation only

- `openai/gsm8k` main train split, revision `740312a`, MIT: dev-check math items
  (`artifacts/dev/v2`).
- StackExchange writing questions (CC BY-SA): dev chat prompts in `v1-chat` and `v2-chat`;
  never trained on for the release.
- Every benchmark in `evals/` (GPQA Diamond also asks that its questions not be published).
