# Prospective trial preparation

This document records the source checks, cohort, original design, and runtime used by the completed local BBEH trial. See [results.md](../results.md) for the verified trial report.

## v4 recovery

The local workspace, likely Desktop and Documents locations, the downloaded `Routing-Research-Complete` archive and its extracted copy, and accessible Google Drive search results yielded no original v4 kit. The downloaded archive contains the supplement and trial harness. [The supplement](../research/defense.tex) and [claim notes](../research/CLAIMS.md) preserve the distinction between the historical frozen-checkpoint comparison and the newer ridge results. A second targeted search of relevant local and backup locations, accessible GitHub and Codex history, matching mail metadata, and public project references yielded no original files. The project owner confirmed the original kit is currently inaccessible. Recovery and the merge remain blocked on the unavailable original manuscript and artifacts.

## Selected prompt source

Use the full BIG-Bench Extra Hard (BBEH) files for Boolean Expressions and Multistep Arithmetic. The dataset materials are CC BY 4.0, and the repository requests citation of Kazemi et al., *BIG-Bench Extra Hard* (2025). Attribute Google LLC and the authors, retain the license link, and indicate any changes when distributing adapted material. The eligible population is these two public task files. Freshness here concerns evaluation data held out from this project's policy fitting and pilot. Exposure during model pretraining remains unknown. [Pinned release and license](https://github.com/google-deepmind/bbeh/blob/80d12ca916b7158f22293fcf3144f4d3d854d4be/README.md) · [Paper](https://arxiv.org/abs/2502.19187)

| Dispatch-time task label | Eligibility on the source target | Pinned source and SHA-256 |
| --- | --- | --- |
| `boolean_expressions` | Nonblank input and one option in the form `(A)` through `(E)`. | [task.json](https://raw.githubusercontent.com/google-deepmind/bbeh/80d12ca916b7158f22293fcf3144f4d3d854d4be/bbeh/benchmark_tasks/bbeh_boolean_expressions/task.json) · `49e763f10dbea048be56036c8cbf2a6d0bb735235e3806b50809a1addb57eee2` |
| `multistep_arithmetic` | Nonblank input and a signed or unsigned ASCII integer. | [task.json](https://raw.githubusercontent.com/google-deepmind/bbeh/80d12ca916b7158f22293fcf3144f4d3d854d4be/bbeh/benchmark_tasks/bbeh_multistep_arithmetic/task.json) · `47207086cd2afe74df9968172d24134c82af8c666144092f04e4c1ebad8cf3d2` |

Use the source task name as the dispatch label. Preserve the exact input as the source text. Keep targets in a grading-only file. Exclude exact and adjudicated near-duplicates before drawing cohorts. Preserve the source file, revision, row identifier, exclusions, and any prompt-rendering change for every selected item.

### Local source check and historical coverage

The 400 eligible BBEH inputs have distinct normalized text. The original raw comparison found zero matches against 7,620 bundled RouteLLM held-out IDs. A source-only character 5-gram screen found no pair at or above Jaccard 0.85 across 79,800 pairs after removing leading words common within each task.

The pinned historical scan read the RouteLLM GSM8K and MMLU resource files and the complete RouterBench zero-shot prompt column. There were zero exact normalized matches and zero character 5-gram Jaccard matches at or above 0.85 in either the full-text or BBEH-prefix-stripped view.

| Historical source | Rows | Prompt fields | Distinct normalized prompts |
| --- | ---: | ---: | ---: |
| RouteLLM GSM8K and MMLU CSVs, contamination prompt fields, and GSM8K train/test questions | 24,170 | 24,187 | 22,738 |
| RouterBench zero-shot prompt lists across all archive tasks | 36,497 | 45,574 | 36,577 |
| Combined historical inventory | — | — | 51,865 |

The checker accepted all historical prompt fields in scope. Neither source recovers the original v4 prompt inventory. v4 and model-pretraining exposure remain unknown, and text similarity checks leave semantic overlap unresolved.

The inputs and outputs live in the ignored `research/data/` directory. The reports contain source IDs and hashes.

| Artifact under `research/data/bbeh/` | SHA-256 |
| --- | --- |
| `historical-overlap.json` | `a6a2e631065003791d86ca93ee6f6c6c313485416bb31d090a340c242f7449bf` |
| `historical-prompt-hashes.txt` | `d3335955aa920765ff71090fe5dc301e08ee9f4877be129636d817328f0dad15` |
| `cohort-inventory.csv` | `cb4a68fe8a07277353b26ede57b3c55efc9f1f9b935bab11002d0ecfc8e49d46` |

Run the historical check from the project root using the local pinned environment. Choose a new output path when regenerating the fingerprint file.

```sh
research/data/replay-venv/bin/python -B prospective-trial/check_historical_overlap.py \
  --boolean research/data/bbeh/bbeh_boolean_expressions.json \
  --arithmetic research/data/bbeh/bbeh_multistep_arithmetic.json \
  --history-out /tmp/routing-historical-prompt-hashes.txt
```

### Cohort inventory

The inventory reserves 80 development, 30 pilot, 80 evaluation and 10 reserve prompts **per task**. Each row records the one-based source row and canonical prompt and family digests. The arithmetic family key uses the normalized operator definition block before `Let A`. The Boolean family key uses the five sorted option skeletons, each retaining parentheses and the operators `and`, `or`, and `not`. The 400 rows have 400 distinct keys under these rules. Within each task, rows are sorted by SHA-256 of the fixed string `routing-bbeh-cohort-v1`, a newline and the family digest, then assigned in the order development, pilot, evaluation and reserve. These structural keys provide disjoint splits under the stated rule. The shared source and prompt construction still limit inference beyond this cohort.

The inventory was fixed before generating BBEH outcomes. The confirmatory trial lock comes later, after model fitting and the disjoint pilot. Add the canonical hashes for development and pilot prompts to the history used for that lock.

## Initial protocol design

- **Routing policies.** Fit per-task character TF-IDF and ridge on paired development outcomes. Use signed reference-minus-alternate correctness for the incumbent and its positive part for the candidate. Hold features and regularization constant. Freeze both fitted artifacts and score pilot and confirmatory prompts from text and the dispatch label alone.
- **Candidate local endpoints.** Use the publisher's Q4_K_M GGUF artifacts for Qwen2.5 1.5B Instruct as reference and 0.5B Instruct as alternate. The publisher SHA-256 is `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` for the reference and `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` for the alternate. Verify the local bytes and record the actual runner build, full chat template, decoding configuration, input and output limits, failure rule and retry policy before the pilot. See local runtime verification below for the installed artifacts and smoke-test evidence. [Reference artifact and hash](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf) · [Alternate artifact and hash](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf)
- **Judging.** Request one final answer. Grade a Boolean response by exact option and an arithmetic response by exact integer value after trimming. Score malformed responses and terminal failures incorrect. Send anonymized output IDs to the checker and hold the endpoint mapping separately until decisions are committed. Freeze the actual prompt renderer and checker together.
- **Proposed operating point.** Use a half-offload quota, equal task weights and family alpha 0.05. Treat a one-point task loss tolerance as provisional. With 80 evaluation rows per task, one net loss changes that task's batch accuracy by 1.25 points even before audit uncertainty. Set the tolerance before committing the confirmatory plan, with the chosen sample size and intended use recorded.
- **Sizing sequence.** Reserve development, pilot and evaluation families before fitting. As a planning scenario, allow up to 80 development, 30 pilot and 80 evaluation prompts per task. If those counts survive screening, the paired endpoint call limits with zero retries are 320 for development, 120 for pilot and 320 for confirmatory collection. Apply the frozen policies to the pilot to estimate disagreement rates and win/loss/tie counts. Use [`plan_audit.py`](../prospective-trial/plan_audit.py) for sensitivity across plausible counts, then lock one audit size per task before reading confirmatory outcomes. These quantities are call-count planning inputs.
- **Budget and registration.** The draft is for an accuracy-only local arm. Record the local compute limit and actual resources separately. A monetary arm additionally needs authorized pilot and collection spend, the per-policy replay cap, measured prices and conservative reservations. After overlap review, model and runner verification, fitting, and the disjoint pilot, run `trial.py freeze` and record its lock digest in a timestamped immutable or access-controlled record before the confirmatory generation.

### Local runtime verification

The two GGUF files, the publisher's runner archive, and the extracted runtime are installed under the ignored `research/data/local-models/` directory. Both model files matched the publisher hashes above. The Linux x86-64 CPU archive `llama-b13368-bin-ubuntu-x64.tar.gz` matched SHA-256 `20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83`. The extracted `llama-b13368/llama-b13368/llama-server` reports `1.2.0-dev (build 13368, commit 7b923e60a)` and has SHA-256 `83e9fb9dc312deff07f9fc13b8d1d1bba6c0f4831e0120f48ce020832ab2b006`. [Publisher release assets](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b13368)

Each CPU server was bound to loopback in offline mode. Both reported healthy and completed the prompt “Reply with the single word blue.” The alternate returned `Blue` and the reference returned `Blue.`. Both reported the same built-in Jinja template, SHA-256 `4e9918361c284a93880606d182d64da6a9fe97cdc1f5c5a78c1c8840444246fc`. The smoke run used four CPU threads, seed 20261222, temperature 0, top-k 1, and a 16-token output cap. The runner version and file digests pin the local installation. The trial still needs a frozen renderer, decoding and failure rules, and a collection limit. With each model’s built-in chat template, the 200 Boolean inputs used 814–1,587 tokens and the 200 arithmetic inputs used 345–615 tokens. Both servers were tested at a 4,096-token context. Recheck token counts with the frozen renderer and completion reserve before generation. The local smoke evidence is in `research/data/local-models/smoke-evidence.json`; tokenization used prompt text only.

### Verified live configuration

The completed trial used the same b13368 build through the publisher’s Linux x86-64 Vulkan package, SHA-256 `cf3808175fe69d93f2b5283a9585638603cb61a7b4e6bb7e03fc2f8994ebddd5`. Download and retain `llama-b13368-bin-ubuntu-vulkan-x64.tar.gz` in `research/data/local-models/`. Extract it so the runner is at `research/data/local-models/llama-b13368-vulkan/llama-b13368/llama-server`. The installed binary and libraries matched the publisher archive; the reference model offloaded all 29 layers to the GTX 1650 Ti on `Vulkan1`. Put the two pinned model GGUFs in the same `local-models/` directory. [Vulkan release asset](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b13368)

The cohort CSV ships with the release under `prospective-trial/`. Place the BBEH JSON files in `research/data/bbeh/`, and use the historical checker above to generate the runner’s required `research/data/bbeh/historical-prompt-hashes.txt`. The checker defaults to the pinned archives in `research/data/source.zip` and `research/data/routerbench_0shot.pkl`. [RouteLLM source acquisition](../research/README.md) · [RouterBench source acquisition](../research/routerbench/README.md)

The collector preflights the final rendered input, uses at most 128 completion tokens in a 4,096-token context, and registers each generation on disk before dispatch. It binds the server to loopback and makes zero retries. The fixed output directory contains the signed and gross rankers, pilot scores and assignments, evaluation lock, raw response receipts, cost ledger, and summary. The first local run used a 1-point task loss margin and a census of evaluation assignment disagreements. [Live trial results](../results.md)

### Audit sizing sensitivity

A local, hypothetical run used 2,000 draws per fraction with seed 20261221, 80 evaluation rows and 20 disagreements per task, equal task weights, family alpha 0.05, and a one-point task margin.

| Paired disagreement scenario | Audit 10 per task | Audit 15 per task | Audit all 20 per task |
| --- | ---: | ---: | ---: |
| Both tasks have 5 wins, 2 losses and 13 ties | 0% | 6.9% | 100% |
| First task has 7 wins, 2 losses and 11 ties, second has 2 wins, 4 losses and 14 ties | 0% | 0% | 0% |

Cells give the simulated rate of passing both accuracy gates. In the second scenario, a census finds a +1.875-point pooled change and a −2.5-point change in the second task, which breaches the task margin. The pilot must supply the actual assumptions for audit sizing.

## Reporting and replication

Use the frozen assignments and verified paired records to report weighted net accuracy change, candidate wins and losses, task intervals, and endpoint failure counts. Report absolute policy accuracies if the grading design covers both policies' selected outputs across the full cohort. For a monetary arm, reconcile actually paid charges against receipts and report policy replay costs separately. A single public cohort can support a batch-specific result. A future-traffic claim requires independently collected batches and a predeclared analysis at the batch or appropriate cluster level. Add any null result or task regression to the submission abstract when the necessary results and manuscript are available.
