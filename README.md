# Task-Aware LLM Routing

A reproducible system for comparing fixed-budget LLM routing policies. It fits task-specific TF-IDF ridge rankers, freezes each policy’s assignments before evaluation, and replays those selections against paired model responses. The local workflow covers development, pilot, and evaluation. Separate offline experiments cover RouteLLM and RouterBench.

## Headline results

The live local trial evaluated 160 BBEH prompts with Qwen2.5-Instruct 1.5B as the reference and 0.5B as the alternate. Both routing policies sent exactly 80 evaluation prompts to the alternate and produced identical assignments.

| On the fixed evaluation batch | Always-reference | Either router |
| --- | ---: | ---: |
| Correct answers | 15/160 (9.375%) | 14/160 (8.75%) |
| Accuracy retention | 100% | 93.33% |
| Selected endpoint p50 / p95 | 1.934 s / 2.753 s | 1.697 s / 2.716 s |
| Selected tokens | 137,883 | 139,592 |
| API charges | $0 | $0 |

Routing reduced median endpoint latency by **12.25%** and used **1.24% more tokens**. The routers lost one reference success, and neither improved on the other. The frozen trial returned `retain_incumbent`. See the task breakdown, scope, and separate offline comparisons in [results.md](results.md).

## Quickstart

Use Python 3.12 with the dependencies in [requirements.txt](requirements.txt).

**Offline verification**

```sh
python verify.py
```

This checks release hashes, runs the unit tests and synthetic fixture, and regenerates the two manuscript tables. `python verify.py --pdf` also builds the supplement when PDFLaTeX and Latin Modern are installed.

**Live local trial**

Stage the pinned sources and historical prompt index under `research/data/bbeh/`. Stage both Qwen GGUFs and the b13368 Linux Vulkan runner under `research/data/local-models/`. The published assets, expected layout, and index-generation command are in [Trial preparation](docs/TRIAL-PREPARATION.md). The measured configuration uses an NVIDIA GPU exposed to llama.cpp as `Vulkan1`.

```sh
python prospective-trial/local_trial.py --dry-run
python prospective-trial/local_trial.py
```

The dry run verifies inputs and prints the request and token ceilings. The live command runs development, pilot and evaluation with a cap of 760 localhost generations and $0 API spend. It saves the evaluation lock before issuing evaluation requests. Results, the cost ledger, and per-call receipts go to `research/data/bbeh/local-trial-20261222/`. The same command resumes from completed calls and stops for reconciliation if a reservation lacks a terminal receipt.

## Architecture

The local runner verifies the cohort and model artifacts, captures paired development outcomes, fits signed-loss and gross-loss ridge rankers, measures pilot disagreement, and locks the evaluation scores and assignments. It then joins both endpoint responses against the frozen decisions to measure paired accuracy and selected endpoint usage. The offline RouteLLM replay matches alternate-call counts. The RouterBench replay matches rounded predicted savings buckets. [Architecture and data flow](architecture.md)

## Historical context and scope

The original v4 source and checkpoint kit were stored on an unavailable cloud instance. The bundled LaTeX is the later supplement, and its newly fitted comparisons have their own provenance. The prospective Qwen results apply to a fixed public cohort with documented overlap coverage. The project’s evidence spans offline replays and an accuracy-only local trial. [Research supplement](research/README.md) · [Remaining work](docs/TODO.md)
