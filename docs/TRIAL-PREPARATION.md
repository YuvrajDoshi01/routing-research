# Prospective trial preparation

This document records completed source checks and a draft experiment. The confirmatory cohort and protocol are open. No endpoint responses have been collected.

## v4 recovery

The local workspace, likely Desktop and Documents locations, the downloaded `Routing-Research-Complete` archive and its extracted copy, and accessible Google Drive search results yielded no original v4 kit. The downloaded archive contains the supplement and trial harness. [The supplement](../research/defense.tex) and [claim notes](../research/CLAIMS.md) preserve the distinction between the historical frozen-checkpoint comparison and the newer ridge results. The merge requires the original manuscript and associated files or a location from which to recover them.

## Selected prompt source

Use the full BIG-Bench Extra Hard (BBEH) files for Boolean Expressions and Multistep Arithmetic. The dataset materials are CC BY 4.0, and the repository requests citation of Kazemi et al., *BIG-Bench Extra Hard* (2025). Attribute Google LLC and the authors, retain the license link, and indicate any changes when distributing adapted material. The eligible population is these two public task files. Freshness here concerns evaluation data held out from this project's policy fitting and pilot. Exposure during model pretraining remains unknown. [Pinned release and license](https://github.com/google-deepmind/bbeh/blob/80d12ca916b7158f22293fcf3144f4d3d854d4be/README.md) · [Paper](https://arxiv.org/abs/2502.19187)

| Dispatch-time task label | Eligibility on the source target | Pinned source and SHA-256 |
| --- | --- | --- |
| `boolean_expressions` | Nonblank input and one option in the form `(A)` through `(E)`. | [task.json](https://raw.githubusercontent.com/google-deepmind/bbeh/80d12ca916b7158f22293fcf3144f4d3d854d4be/bbeh/benchmark_tasks/bbeh_boolean_expressions/task.json) · `49e763f10dbea048be56036c8cbf2a6d0bb735235e3806b50809a1addb57eee2` |
| `multistep_arithmetic` | Nonblank input and a signed or unsigned ASCII integer. | [task.json](https://raw.githubusercontent.com/google-deepmind/bbeh/80d12ca916b7158f22293fcf3144f4d3d854d4be/bbeh/benchmark_tasks/bbeh_multistep_arithmetic/task.json) · `47207086cd2afe74df9968172d24134c82af8c666144092f04e4c1ebad8cf3d2` |

Use the source task name as the dispatch label. Preserve the exact input as the source text. Keep targets in a grading-only file. Exclude exact and adjudicated near-duplicates before drawing cohorts. Preserve the source file, revision, row identifier, exclusions, and any prompt-rendering change for every selected item.

### Local source check and historical coverage

The two staged files matched the pinned bytes. Each had 200 eligible inputs. The 400 inputs were distinct under the trial harness's Unicode, case and whitespace normalization. Raw UTF-8 SHA-256 comparison against 7,620 bundled RouteLLM held-out IDs produced zero exact matches. That inventory covers exact text in the held-out split. Normalized historical checks require the underlying prompts. A source-only lexical screen removed each task’s common leading words and compared character 5-gram sets across all 79,800 input pairs. No Jaccard similarity reached 0.85. This screen leaves semantic and template-family overlap unresolved. [Bundled RouteLLM IDs](../research/results/heldout_scores.csv)

| Inventory | Status |
| --- | --- |
| BBEH source inputs | Exact normalized comparison and lexical similarity screen complete across both task files. Semantic and template-family review remain open. |
| RouteLLM historical archive | Raw exact comparison complete for the bundled held-out IDs. Full archive and normalized/lexical checks remain open. |
| RouterBench historical archive | Raw prompt snapshot is required. Included result CSVs contain aggregate outcomes. |
| v4 manuscript and calibration prompts | Source inventory unavailable. Record unknown coverage if it stays unavailable. |
| Fit, pilot and confirmatory cohorts | Reserve separate, nonoverlapping prompt-family groups after reviewing near-duplicates. Commit cohort IDs and exclusions before fit or pilot outcomes are viewed. |

From the repository root, run the offline check with the two pinned source files saved under the paths shown.

```sh
python -B prospective-trial/check_bbeh_source.py \
  --boolean /path/to/bbeh_boolean_expressions.json \
  --arithmetic /path/to/bbeh_multistep_arithmetic.json
```

## Draft protocol and pilot

- **Routing policies.** Fit per-task character TF-IDF and ridge on paired development outcomes. Use signed reference-minus-alternate correctness for the incumbent and its positive part for the candidate. Hold features and regularization constant. Freeze both fitted artifacts and score pilot and confirmatory prompts from text and the dispatch label alone.
- **Candidate local endpoints.** Use the publisher's Q4_K_M GGUF artifacts for Qwen2.5 1.5B Instruct as reference and 0.5B Instruct as alternate. The publisher SHA-256 is `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` for the reference and `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` for the alternate. Verify the local bytes and record the actual runner build, full chat template, decoding configuration, input and output limits, failure rule and retry policy before the pilot. The weights and runner were absent from the local installations checked. [Reference artifact and hash](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf) · [Alternate artifact and hash](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf)
- **Judging.** Request one final answer. Grade a Boolean response by exact option and an arithmetic response by exact integer value after trimming. Score malformed responses and terminal failures incorrect. Send anonymized output IDs to the checker and hold the endpoint mapping separately until decisions are committed. Freeze the actual prompt renderer and checker together.
- **Proposed operating point.** Use a half-offload quota, equal task weights and family alpha 0.05. Treat a one-point task loss tolerance as provisional. With 80 evaluation rows per task, one net loss changes that task's batch accuracy by 1.25 points even before audit uncertainty. Set the tolerance before committing the confirmatory plan, with the chosen sample size and intended use recorded.
- **Sizing sequence.** Reserve development, pilot and evaluation families before fitting. As a planning scenario, allow up to 80 development, 30 pilot and 80 evaluation prompts per task. If those counts survive screening, the paired endpoint call limits with zero retries are 320 for development, 120 for pilot and 320 for confirmatory collection. Apply the frozen policies to the pilot to estimate disagreement rates and win/loss/tie counts. Use [`plan_audit.py`](../prospective-trial/plan_audit.py) for sensitivity across plausible counts, then lock one audit size per task before reading confirmatory outcomes. These quantities are call-count planning inputs.
- **Budget and registration.** The draft is for an accuracy-only local arm. Record the local compute limit and actual resources separately. A monetary arm additionally needs authorized pilot and collection spend, the per-policy replay cap, measured prices and conservative reservations. After overlap review, model and runner verification, fitting, and the disjoint pilot, run `trial.py freeze` and record its lock digest in a timestamped immutable or access-controlled record before the confirmatory generation.

### Audit sizing sensitivity

A local, hypothetical run used 2,000 draws per fraction with seed 20261221, 80 evaluation rows and 20 disagreements per task, equal task weights, family alpha 0.05, and a one-point task margin.

| Paired disagreement scenario | Audit 10 per task | Audit 15 per task | Audit all 20 per task |
| --- | ---: | ---: | ---: |
| Both tasks have 5 wins, 2 losses and 13 ties | 0% | 6.9% | 100% |
| First task has 7 wins, 2 losses and 11 ties, second has 2 wins, 4 losses and 14 ties | 0% | 0% | 0% |

Cells give the simulated rate of passing both accuracy gates. In the second scenario, a census finds a +1.875-point pooled change and a −2.5-point change in the second task, which breaches the task margin. The pilot must supply the actual assumptions for audit sizing.

## Reporting and replication

Use the frozen assignments and verified paired records to report weighted net accuracy change, candidate wins and losses, task intervals, and endpoint failure counts. Report absolute policy accuracies if the grading design covers both policies' selected outputs across the full cohort. For a monetary arm, reconcile actually paid charges against receipts and report policy replay costs separately. A single public cohort can support a batch-specific result. A future-traffic claim requires independently collected batches and a predeclared analysis at the batch or appropriate cluster level. Add any null result or task regression to the submission abstract when the necessary results and manuscript are available.
