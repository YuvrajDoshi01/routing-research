# Task-aware routing results

## Live local trial on BBEH

Both routers answered **14 of 160 prompts correctly (8.75%)**, compared with **15 of 160 (9.375%)** for always using the larger local model. They retained **93.33%** of reference accuracy, losing one correct answer and rescuing none. The paired change was **−0.625 percentage points** with an exact fixed-cohort census interval of **[−0.625, −0.625] pp**.

| Evaluation task | Always-reference | Signed incumbent | Gross candidate | Routed change |
| --- | ---: | ---: | ---: | ---: |
| Boolean Expressions | 15/80 | 14/80 | 14/80 | −1.25 pp |
| Multistep Arithmetic | 0/80 | 0/80 | 0/80 | 0 pp |
| **Overall** | **15/160** | **14/160** | **14/160** | **−0.625 pp** |

Arithmetic retention is undefined because reference accuracy was zero. The development cohort had no alternate-only successes, so the signed and gross training targets were identical. The policies selected the same 80 alternate calls in the evaluation batch, with zero assignment disagreements in either task. The candidate’s gain and exact lower bound against the incumbent were both **0 pp**. The frozen decision rule returned `retain_incumbent`.

| Operational measure on 160 evaluation prompts | Always-reference | Either router | Routed change |
| --- | ---: | ---: | ---: |
| Selected endpoint latency p50 | 1,933.63 ms | 1,696.79 ms | −12.25% |
| Selected endpoint latency p95 | 2,753.50 ms | 2,715.69 ms | −1.37% |
| Selected input and output tokens | 137,883 | 139,592 | +1.24% |
| API charges | $0 | $0 | Percentage savings undefined |
| Terminal failures | 0 | 0 | 0 |

Latency is the nearest-rank percentile of measured local HTTP generation times for each policy’s frozen selections. Scoring both rankers took **5.83 ms p50** and **9.42 ms p95** per prompt, measured separately. Hardware and electricity were unmetered.

The collector completed **760 local generation calls**, with **320 development, 120 pilot, and 320 evaluation calls**, zero terminal failures, and 669,888 measured tokens across all stages. The 320 paired evaluation calls used 277,894 tokens. The preregistered maximum was 3,112,960 tokens at a $0 API cap. Independent verification reconciled the 760 unique reservations and terminal receipts, raw-response hashes, token usage, frozen-then-dispatched ordering, grading, and reported metrics.

The local runs used Qwen2.5-Instruct Q4_K_M checkpoints at 1.5B (reference) and 0.5B (alternate) with llama.cpp build `b13368` and NVIDIA Vulkan offload. The paired results describe this fixed public BBEH cohort. The overlap screen checked 51,865 historical prompts, with model-training and original v4 coverage unresolved. [Trial data and runtime provenance](docs/TRIAL-PREPARATION.md)

Local evidence is in `research/data/bbeh/local-trial-20261222/`, including `report.json`, `local-api-cost-ledger.csv`, and the evaluation lock registered at `2026-12-22T17:01:18.871675+00:00` with SHA-256 `617453781bf9ffae45ea2619af99b368523693400a28dba50e76dc5aaa8b3d7e`.

### Retrospective replay of the Qwen receipts

The random policy selects a uniformly random set of exactly 80 of the 160 prompts for the alternate model. All metrics use the endpoint that policy would select from the saved pairs.

| Policy on the Qwen evaluation cohort | Correct answers | Accuracy | Selected tokens | Selected latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Always reference | 15 | 9.375% | 137,883 | 1,933.63 / 2,753.50 ms |
| Either frozen ranker | 14 | 8.750% | 139,592 | 1,696.79 / 2,715.69 ms |
| Uniform random, 80 alternate calls (expectation) | 14.5 | 9.0625% | 138,947 | 953.80 / 2,718.69 ms |
| Hindsight accuracy oracle, 80 alternate calls | 15 | 9.375% | 136,774 | 905.90 / 2,571.19 ms |
| Hindsight accuracy oracle, unrestricted (9 alternate calls) | 15 | 9.375% | 136,774 | 1,825.94 / 2,734.98 ms |
| Development token penalty, 80 alternate calls | 14 | 8.750% | 139,342 | 1,682.78 / 2,715.69 ms |

Random latency entries are expected nearest-rank quantiles across allocations. Their central 95% allocation ranges are 929.71–1,037.10 ms for p50 and 2,685.96–2,744.14 ms for p95. Randomizing within the observed allocation of 10 Boolean and 70 arithmetic alternate calls gives an expectation of 14.875 correct. Both oracles can avoid the single reference-only loss. All other endpoint correctness pairs were tied, including 14 both-correct and 145 both-wrong pairs. The oracles use actual evaluation token counts to break accuracy ties. Their latency is measured on the resulting selections.

The routed-minus-reference difference was −0.625 pp. The two-sided exact McNemar test gives **p = 1.00** from one discordance. The paired percentile bootstrap (20,000 draws, seed 20261222), resampling prompts within each task with the observed choices held fixed, gives a **95% interval of [−1.875, 0] pp** under that resampling model. The interval is sensitive to the lone discordance and does not estimate across-batch variation or establish noninferiority. The fixed-cohort census contrast remains exact.

#### Why the assignments matched

Signed loss is reference correctness minus alternate correctness. Gross loss counts reference-only successes. Their training labels differ only on alternate-only successes, and there were zero in development. Boolean had four reference-only successes and arithmetic had one. The two models match exactly on all 5,845 Boolean and 9,078 arithmetic coefficients and both intercepts. Their evaluation predictions also match exactly. Each task had 80 distinct scores, and the global quota cutoff had no score tie. The global bottom-80 selection sent 10 Boolean and 70 arithmetic prompts to the alternate.

For either ranker, Spearman correlation with prompt character count was +0.590 pooled, −0.025 within Boolean and −0.013 within arithmetic. Pooled correlation with task ID was −0.703 (Boolean = 0, arithmetic = 1). The within-task correlations show little association with prompt length in these receipts.

#### Token penalty replay

The penalty fits a separate linear regression per task to predict alternate-minus-reference total tokens from prompt character count using only development receipts. It adds 0.1 score units per 1,000 predicted extra tokens to the frozen gross loss score before selecting the lowest 80. The coefficient was fixed for this retrospective analysis. The adjusted policy changed four assignments and moved two alternate slots from arithmetic to Boolean. It retained **93.33%** of reference accuracy and used **250 fewer tokens** than the original routers. At **139,342 tokens**, it still used **1.06% more** than always-reference.

With the pinned Qwen trial artifacts and source cohort staged, run `python prospective-trial/bbeh_replay.py` to regenerate the [aggregate replay report](prospective-trial/bbeh-replay-results.json).

### Comparison with offline replays

The RouteLLM replay below controls the exact number of alternate calls. Its gross ranker beat the signed ranker by 0.315 percentage points at 3,810 alternate calls. RouterBench matched rounded predicted spend and call counts, and the gross variant gained about 0.19 to 0.22 percentage points at half offload while increasing replayed archive cost. The live Qwen run used different models and tasks and returned a 0-point candidate gain. The offline comparisons provide design baselines for call and spend controls. Each accuracy result applies to its own cohort.

## Local reserve pilot on answer format

The two installed Qwen models each saw the same 20 reserved BBEH prompts in both formats. The original trial had not used these prompts. The pilot ran **80 local generations** with **$0 API charges**, with 69,224 input tokens, 10,426 completion tokens and zero terminal failures. Both formats used a 512-token completion limit. Format order alternated within each task and model.

| Checkpoint | Format | Correct | Invalid format | Truncated | Endpoint p50 / p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | Answer-only | 2/20 | 2 | 2 | 2,127.63 / 9,051.72 ms |
| Qwen2.5 1.5B | Reasoning + final line | 1/20 | 16 | 11 | 8,896.98 / 10,109.85 ms |
| Qwen2.5 0.5B | Answer-only | 2/20 | 11 | 2 | 670.74 / 6,405.52 ms |
| Qwen2.5 0.5B | Reasoning + final line | 0/20 | 17 | 4 | 805.39 / 6,501.96 ms |

Invalid-format and truncation counts can overlap. A truncated response scores as incorrect. Reasoning rescued no answers and lost one answer for the 1.5B checkpoint and two for the 0.5B checkpoint. All correct answers were in Boolean Expressions. Under answer-only, the models got the same two prompts right. Under reasoning, only the 1.5B model answered any prompt correctly. This supplies no alternate-only correct answers to train a rescue signal on this cohort.

These results describe the specified prompts, parser and token allowance. Endpoint latency excludes server startup. See the [aggregate report](prospective-trial/bbeh-reasoning-pilot-results.json) and [reproduction steps](prospective-trial/README.md#replay-the-reserve-prompt-format-pilot).

## Local ARC-Challenge calibration probe

The probe used 20 paired validation questions. The 1.5B reference answered **12/20 (60%)** correctly and the 0.5B alternate answered **6/20 (30%)**. The six-answer lead cleared the gate of at least 10 correct reference answers and a lead of at least three. Both models were correct on five questions, only the reference on seven, only the alternate on one, and neither on seven.

| Local checkpoint | Correct | Invalid answer format | Measured tokens | Endpoint p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Instruct 1.5B | 12/20 | 1 | 2,457 | 12,658.75 / 17,894.45 ms |
| Qwen2.5-Instruct 0.5B | 6/20 | 8 | 2,514 | 5,903.75 / 9,176.87 ms |

The 40 localhost calls had zero endpoint failures, zero truncated responses and $0 in API charges. The exact-letter rubric scores invalid formats as incorrect. These results cover the calibration cohort. The held-out evaluation is reported below. ARC-Challenge stems match historical RouterBench prompts for 298/299 validation rows and 1,172/1,172 test rows. See the [verified probe report](prospective-trial/arc-probe-results.json) and [reproduction steps](prospective-trial/README.md#run-the-arc-challenge-calibration-probe).

## Local ARC-Challenge held-out evaluation

The fixed ARC-Challenge run completed all 840 authorized localhost generations: 40 probe, 320 development, 80 pilot, and 400 evaluation calls. All stages had zero terminal failures and $0 in API charges, with 99,119 measured prompt and completion tokens. The runner fit both policies on 160 training questions and froze assignments at all five quotas before collecting paired responses on 200 test questions. Each test response was reused across quotas. The official test stems all match historical RouterBench questions, so these are new local model measurements on a previously used benchmark.

| Endpoint policy | Correct | Selected tokens | Observed p50 / p95 (ms) |
| --- | ---: | ---: | ---: |
| Always reference (1.5B) | 140/200 (70%) | 23,591 | 12,526.40 / 17,886.61 |
| Always alternate (0.5B) | 59/200 (29.5%) | 23,923 | 155.26 / 277.34 |

Both endpoints answered 50 questions correctly. The reference alone was correct on 90 questions, the alternate alone on nine, and both missed 51. There were six invalid answer formats on the reference and 45 on the alternate. Both counts include only evaluation responses.

| Alternate-call quota (calls) | Signed accuracy | Gross accuracy | Uniform random expected accuracy | Quota oracle accuracy | Signed / gross selected tokens | Uniform random expected tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% (20) | 64.5% | 65% | 65.95% | 74.5% | 23,626 / 23,635 | 23,624.2 |
| 25% (50) | 59.5% | 56.5% | 59.875% | 74.5% | 23,671 / 23,676 | 23,674 |
| 50% (100) | 50.5% | 50.5% | 49.75% | 74.5% | 23,717 / 23,748 | 23,757 |
| 75% (150) | 39% | 39.5% | 39.625% | 54.5% | 23,793 / 23,840 | 23,840 |
| 90% (180) | 32% | 33.5% | 33.55% | 39.5% | 23,889 / 23,883 | 23,889.8 |

| Alternate-call quota | Signed p50 / p95 (ms) | Gross p50 / p95 (ms) | Uniform random expected p50 / p95 (ms) |
| --- | ---: | ---: | ---: |
| 10% | 12,515.66 / 17,886.60 | 12,510.02 / 17,886.60 | 12,496.98 / 17,884.75 |
| 25% | 12,449.12 / 17,883.14 | 12,438.79 / 17,883.14 | 8,848.12 / 17,865.58 |
| 50% | 355.76 / 17,806.78 | 355.76 / 17,804.42 | 348.16 / 17,792.33 |
| 75% | 160.96 / 17,756.44 | 161.98 / 17,756.44 | 162.60 / 14,552.05 |
| 90% | 157.54 / 12,528.49 | 157.54 / 12,616.93 | 157.75 / 11,792.73 |

At the primary 50% quota, both rankers scored 101/200 (50.5%) and retained 72.14% of the reference accuracy. They made different assignments on 24 questions. Gross minus signed accuracy was 0.0 percentage points, with seven wins, seven losses, an exact two-sided McNemar p-value of 1.0, and a paired bootstrap 95% interval of [−3.5, +3.5] percentage points. Each ranker scored 19.5 points below always-reference, with six wins and 45 losses (paired bootstrap 95% interval [−26.0, −13.0], exact McNemar p = 1.83 × 10⁻⁸). The bootstrap holds the frozen assignments fixed. The other quotas are exploratory.

At 50% offload, uniform random routing averaged 49.75% accuracy. An oracle with access to both evaluation grades reached 74.5%, the same as the unconstrained oracle. Among the measured deployable policies in the sweep (two fixed and ten learned), always-reference was the only nondominated point for accuracy versus selected tokens. All policies used $0 of API charges, so percentage dollar savings are undefined. Hardware and electricity costs were unmetered.

The latency table replays elapsed times from the saved endpoint receipts. The checkpoints ran serially under different observed timing conditions, and GPU telemetry earlier in collection recorded throttling at 75 MHz. Of the 200 reference calls, 136 took at least one second. All 200 alternate calls finished in under one second. These elapsed times describe the saved run and cannot establish a controlled speedup. See the [verified sweep report](prospective-trial/arc-sweep-results.json) for all pairwise comparisons and observational Pareto frontiers. The [Pareto figure](prospective-trial/arc-pareto.svg) plots the measured and expected operating points.

## Future Gemini collection

The [Gemini runner](prospective-trial/gemini_trial.py) prepares a paired Pro/Flash collection. The current evidence contains zero Gemini generations and $0 Gemini spend. A future disjoint pilot can measure whether both endpoints score above the Qwen trial floor and whether their errors differ before an evaluation is locked. [Runner setup](prospective-trial/README.md#prepare-a-gemini-proflash-collection)

## Release verification

Python 3.12.3 ran locally with NumPy 1.26.4, pandas 2.2.3, SciPy 1.11.4, and scikit-learn 1.4.1.post1. These installed versions differ from some of the [release pins](requirements.txt).

| Check | Outcome |
| --- | --- |
| `python -B verify.py` | Passed release checksum validation and all 54 unit tests. The two manuscript tables regenerated byte-for-byte from the bundled CSVs, and the staged synthetic trial passed. |
| Independent verifier probes | A no-op table generator, a generator that omitted one table, and a successful no-op PDF compiler stub were each rejected in temporary fixtures. |
| `python -B prospective-trial/plan_audit.py prospective-trial/audit-scenario.example.json` | Parsed output matched [the bundled scenario results](prospective-trial/scenario-results.json) exactly. |
| Full refits and PDF rebuild | The initial verification used packaged replay CSVs. The pinned raw archives were downloaded later for the historical overlap screen. The PDF build requires `pdflatex`. |

The fixes reject invalid trial and audit-planner inputs earlier, roll back incomplete trial lock outputs, verify downloaded RouteLLM bytes before caching them, and require release verification to produce fresh tables and a fresh PDF when requested.

## Synthetic paired trial

The demo used 20 fictional prompts across two tasks, with ten alternate calls per policy. It audited all 20 assignment disagreements, recorded 20 candidate wins and zero losses, and returned `evidence_passed`. The pooled accuracy lower bound was +100 percentage points by construction.

| Cost measure | Incumbent | Candidate | Cap |
| --- | ---: | ---: | ---: |
| Pre-dispatch policy reserve | 4,310 µUSD | 4,350 µUSD | 4,500 µUSD per policy |
| Replayed policy cost | 3,640 µUSD | 3,460 µUSD | 4,500 µUSD per policy |
| Paired trial collection | — | 7,060 µUSD combined | 9,200 µUSD |

The synthetic candidate replay cost 180 µUSD less than the incumbent. Here 1 µUSD equals $0.000001. These are fixture values.

For the separate audit-sizing scenario, the simulated pass rates for auditing 25%, 50%, 75%, and 100% of disagreements were 0%, 0%, 2%, and 100%.

## Benchmark CSV reproduction

The original-mix RouteLLM replay contains 7,620 held-out prompts. Positive flip reduction means fewer prompts changed from a correct reference answer to an incorrect alternate answer.

| Alternate-call share | Calls per policy | Gross minus signed accuracy | Negative-flip reduction |
| --- | ---: | ---: | ---: |
| 25% | 1,905 | −0.328 pp | 0.262 pp |
| 50% | 3,810 | +0.315 pp | 0.669 pp |
| 75% | 5,715 | −0.026 pp | 0.341 pp |

[RouteLLM replay CSV](research/results/replay.csv).

At the RouterBench 50% share, the two policies used 13,328 alternate calls per split and had identical rounded planned spend. The rows average five splits of the same 26,656 archived prompts.

| Alternate model | Gross minus signed accuracy | Added archived cost per cohort |
| --- | ---: | ---: |
| GPT-3.5 Turbo | +0.188 pp | $0.0961 |
| Mixtral | +0.223 pp | $0.1043 |

[RouterBench paired contrasts](research/routerbench/paired.csv).
