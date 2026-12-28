# Task-Aware LLM Routing

[![Verify workflow status](https://github.com/YuvrajDoshi01/routing-research/actions/workflows/verify.yml/badge.svg)](https://github.com/YuvrajDoshi01/routing-research/actions/workflows/verify.yml)

A reproducible system for comparing fixed-budget LLM routing policies. It fits task-specific TF-IDF ridge rankers, freezes each policy’s assignments before evaluation, and replays those selections against paired model responses. The local workflow covers development, pilot, and evaluation. Separate offline experiments cover RouteLLM and RouterBench.

## Historical local results

### Latest ARC-Challenge evaluation

| Policy on 200 test questions | Correct answers | Accuracy |
| --- | ---: | ---: |
| Always reference (1.5B) | 140/200 | 70.0% |
| Always alternate (0.5B) | 59/200 | 29.5% |
| Either TF-IDF ridge router at 50% offload | 101/200 | 50.5% |

The probe and full run used 840 localhost calls at $0 in API charges. The full report includes the five-budget sweep and explains the GPU timing change during collection. [ARC-Challenge results](results.md#local-arc-challenge-held-out-evaluation)

### Earlier BBEH trial

The live local trial evaluated 160 BBEH prompts with Qwen2.5-Instruct 1.5B as the reference and 0.5B as the alternate. Both routing policies sent exactly 80 evaluation prompts to the alternate and produced identical assignments.

| On the fixed evaluation batch | Always-reference | Either router |
| --- | ---: | ---: |
| Correct answers | 15/160 (9.375%) | 14/160 (8.75%) |
| Accuracy retention | 100% | 93.33% |
| Selected endpoint p50 / p95 | 1.934 s / 2.753 s | 1.697 s / 2.716 s |
| Selected tokens | 137,883 | 139,592 |
| API charges | $0 | $0 |

Routing reduced median endpoint latency by **12.25%** and used **1.24% more tokens**. The routers lost one reference success, and neither improved on the other. The frozen trial returned `retain_incumbent`. See the task breakdown, scope, and separate offline comparisons in [results.md](results.md).

The earlier replay of the same Qwen receipts gives **9.0625% expected accuracy** for uniform random routing at a global quota of 80 alternate calls, with task quotas free to vary. Its hindsight oracle ceiling is **9.375%**. Against always using the reference, each learned router has a bootstrap 95% interval of **[−1.875, 0] pp** and exact McNemar **p = 1.00**. A development-trained token penalty saved 250 tokens versus the frozen routers while retaining 93.33% of reference accuracy. Total usage remained 1.06% above always-reference. [Replay results and methods](results.md#retrospective-replay-of-the-qwen-receipts)

A separate **80-call local reserve pilot** tested whether a brief rationale helps on the same two checkpoints. At a 512-token completion limit, each model scored 2/20 with answer-only prompts. Reasoning scored 1/20 on the 1.5B model and 0/20 on the 0.5B. [Reserve pilot results](results.md#local-reserve-pilot-on-answer-format)

### Cross-policy replay

The same saved Qwen responses support fixed-quota comparisons on the 160 BBEH evaluation prompts and the 200 ARC-Challenge test prompts. The [retrospective routing table](prospective-trial/headline-routing.md) reports task-only allocation, expected uniform within-task random routing, signed and gross ridge ordering, a local RouteLLM SW ranking adaptation, and a hindsight quota oracle. Within-task random routing at the signed router’s frozen task counts has **9.2969% expected accuracy** on BBEH. At 50% offload on ARC-Challenge, the matched expectation is **49.75%**, signed and gross ridge ordering each achieve **50.5%**, and the SW adaptation achieves **48.0%**. These retrospective comparisons are exploratory.

![Accuracy by alternate-call share for six routing policies on BBEH and ARC-Challenge](prospective-trial/headline-routing.svg)

## Planned confirmation on independent prompts

The new study is unrun. Its sole primary test compares signed ridge with expected uniform random routing at the same registered integer alternate-call quota within each task, with tasks weighted equally. The preregistered table also includes gross ridge, a development-only RouteLLM SW adaptation, a development-only task allocator at the same total alternate-call count, and a quota oracle whose rule is frozen before evaluation. The oracle uses paired grades only after collection.

A disjoint pilot reports all four paired correctness outcomes and within-task score association. It informs the exact evaluation sample sizes and quotas using prompt-level simulations that rerank at fixed quotas. The protocol requires a frozen lock before evaluation dispatch and separate budget approval before any live collection. [Protocol and commands](prospective-trial/README.md#plan-a-fixed-quota-confirmation)

## Quickstart

Use Python 3.12 with the dependencies in [requirements.txt](requirements.txt).

**Offline verification**

```sh
python verify.py
```

This checks release hashes, runs the unit tests and synthetic fixture, and reproduces the two manuscript tables and the retrospective routing table and figure. `python verify.py --pdf` also builds the supplement when PDFLaTeX and Latin Modern are installed.

**Live local trial**

Stage the pinned sources and historical prompt index under `research/data/bbeh/`. Stage both Qwen GGUFs and the b13368 Linux Vulkan runner under `research/data/local-models/`. The published assets, expected layout, and index-generation command are in [Trial preparation](docs/TRIAL-PREPARATION.md). The measured configuration uses an NVIDIA GPU exposed to llama.cpp as `Vulkan1`.

```sh
python prospective-trial/local_trial.py --dry-run
python prospective-trial/local_trial.py
```

The dry run verifies inputs and prints the request and token ceilings. The live command runs development, pilot and evaluation with a cap of 760 localhost generations and $0 API spend. It saves the evaluation lock before issuing evaluation requests. Results, the cost ledger, and per-call receipts go to `research/data/bbeh/local-trial-20261222/`. The same command resumes from completed calls and stops for reconciliation if a reservation lacks a terminal receipt.

**Replay the Qwen receipts**

```sh
python prospective-trial/bbeh_replay.py
```

Use the completed local run and the pinned BBEH source inputs. [Aggregate report](prospective-trial/bbeh-replay-results.json)

**Plan a future Gemini trial**

```sh
python prospective-trial/gemini_trial.py /path/to/manifests/prompts.csv --dry-run
```

The local estimate uses published Pro and Flash text rates, caps all reserved attempts, and includes reasoning tokens. Execution requires a separately approved microdollar cap and the expected provider model versions. [Gemini preparation and receipts](prospective-trial/README.md#prepare-a-gemini-proflash-collection)

## Architecture

The local runner verifies the cohort and model artifacts, captures paired development outcomes, fits signed-loss and gross-loss ridge rankers, measures pilot disagreement, and locks the evaluation scores and assignments. It then joins both endpoint responses against the frozen decisions to measure paired accuracy and selected endpoint usage. The offline RouteLLM replay matches alternate-call counts. The RouterBench replay matches rounded predicted savings buckets. [Architecture and data flow](architecture.md)

## Historical context and scope

The original v4 source and checkpoint kit were stored on an unavailable cloud instance. The bundled LaTeX is the later supplement, and its newly fitted comparisons have their own provenance. The prospective Qwen results apply to a fixed public cohort with documented overlap coverage. The project’s completed evidence spans offline replays and accuracy-only local trials. The independent confirmation remains pending. [Research supplement](research/README.md) · [Remaining work](docs/TODO.md)
