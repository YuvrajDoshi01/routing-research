# Task-aware LLM routing architecture

This Python research package compares policies that send a fixed share of a prompt batch to an alternate model. It measures pooled and task-level accuracy, counts correct answers lost and rescued, and examines how planned and observed costs differ. The release contains retrospective experiments and a prospective trial harness. The prospective harness supports the pinned local collector and deterministic grader, or externally supplied receipts and grades. A separate fixed-quota confirmation protocol uses independent splits and complete paired evaluation grades.

## Data flow

```mermaid
flowchart TD
    A[Pinned RouteLLM outcome archive] --> B[Fixed-call replay]
    C[Pinned RouterBench outcome and cost archive] --> D[Matched planned-spend replay]
    B --> E[Replay, audit and held-out score CSVs]
    D --> F[Fold, task, spend and paired contrast CSVs]
    E --> G[LaTeX table generator]
    F --> G
    G --> H[Research supplement PDF]
    N[Disjoint splits and paired development grades] --> O[Score pilot and size evaluation]
    O --> P[Freeze roster, evaluation sizes and quotas]
    P --> Q[Analyze complete paired grades]
    Q --> R[Primary fixed-quota interval and descriptive policy results]
    I[Registered plan, scored manifest and overlap index] --> J[Freeze assignments and draw audit IDs]
    J --> K[Paired local or external collection and grading]
    J --> L[Analyze frozen trial]
    K -->|Receipts, audit scores and optional ledger| L
    L --> M[Accuracy and cost verdict JSON]
```

## Offline research

| Stage | Implementation | Data contract |
| --- | --- | --- |
| RouteLLM replay | [`research/evaluate.py`](research/evaluate.py) | Reads a SHA-256-pinned archive with GPT-4 and Mixtral correctness for GSM8K and MMLU. Removes known contaminated prompts and exact duplicates, fits task-specific character TF-IDF ridge models on a development split, then evaluates held-out prompts at 25%, 50%, and 75% alternate-call shares. Writes `replay.csv`, `audit.csv`, and `heldout_scores.csv` under `research/results/`. |
| RouterBench replay | [`research/routerbench/replay_budget.py`](research/routerbench/replay_budget.py) | Reads a pinned zero-shot archive with correctness and cost records. Fits task-specific word TF-IDF ridge models and estimates endpoint prices by task and prompt-length band on training folds. Each policy gets the same quota in each rounded predicted-savings bucket, giving equal call counts and rounded planned spend. Held-out outcome and historical price records supply the replay metrics. |
| Reporting | [`research/tables.py`](research/tables.py), [`research/defense.tex`](research/defense.tex) | Reads saved replay CSVs, renders the two LaTeX tables, and incorporates them into the supplement. |

Both replays compare a **signed** training target, reference correctness minus alternate correctness, with a **gross** target, the positive part of that difference. Smaller scores get priority for the alternate. The RouteLLM replay crosses each policy's per-task call counts with the other's within-task ordering to measure how each contributes to the observed difference. It also simulates outcome audits by sampling prompts where the policies selected different endpoints.

## Prospective trial

The independent confirmation uses [the version-2 split lock](prospective-trial/README.md#plan-a-fixed-quota-confirmation). `split_audit.py` verifies overlap and artifact hashes, fits the signed and gross ridge and RouteLLM SW score rules on development pairs, and checks the registered design against the disjoint pilot grades and sizing settings. The lock freezes the integer task quotas, task-only allocation, scoring and tie rules, assignments, and primary inference settings before evaluation dispatch. `routing_comparison.py` verifies the registered lock digest and the paired grade provenance. It compares signed ridge with expected uniform within-task random routing at equal task weights, and resamples whole paired prompts within task at fixed quotas for the primary interval. The other policies are prespecified descriptive comparisons. The hindsight quota oracle consumes paired evaluation grades during analysis.

The legacy paired-audit path uses the following workflow.

1. **Register and freeze.** [`trial.py freeze`](prospective-trial/trial.py) consumes a plan, a scored prompt manifest, and a historical normalized prompt-hash index. It records artifact and toolchain digests, applies the same integer alternate-call quota to both policies, and randomly samples from their assignment disagreements within each task. It writes a lock and audit-ID CSV. For a cost comparison it also checks pre-dispatch reserves against the per-policy and paired-collection caps.
2. **Collect and score.** An external runner executes both registered endpoint versions for every prompt. An external grader produces binary correctness for each frozen audit ID. Terminal failures count as incorrect. The [schema](prospective-trial/SCHEMA.md) specifies receipts, scores, and ledger rows.
3. **Analyze.** [`trial.py analyze`](prospective-trial/trial.py) verifies the registered lock digest, toolchain, complete receipt pairs, and exact audit membership. [`inference.py`](prospective-trial/inference.py) computes simultaneous finite-population lower bounds from paired wins and losses. The weighted pooled lower bound must exceed zero, and every task must meet its registered loss margin.
4. **Evaluate cost if registered.** [`cost.py`](prospective-trial/cost.py) uses integer USD microdollars for per-policy reserves, selected-call replay costs including retries and routing overhead, and actual paired collection costs. Both policy replays must fit the common cap, the candidate replay must cost no more than the incumbent, and actual collection must fit its separate cap. Providers and the external runner enforce any live spending limits.

[`demo.py`](prospective-trial/demo.py) exercises the full pipeline with fictional prompts, receipts, and charges. [`plan_audit.py`](prospective-trial/plan_audit.py) estimates how often the accuracy gate would pass under pilot-specified disagreement counts and audit sizes. That probability depends on the supplied scenario. The primary trial verdict applies to the frozen batch and registered assumptions.

**Live local entry point.** Run [`local_trial.py`](prospective-trial/local_trial.py) for the pinned, offline localhost workflow. It verifies source and endpoint hashes, records a durable reservation before each generation, fits only on development answers, saves pilot assignments before collecting pilot outcomes, and persists the evaluation lock and audit IDs before evaluation dispatch. It logs raw response digests, usage and endpoint latency for paired calls. [`local_metrics.py`](prospective-trial/local_metrics.py) distinguishes actual paired collection from frozen policy replays against an always-reference baseline. The local API ledger is separate from hardware and electricity.

The ARC-Challenge runner starts with a paired probe on 20 validation questions and gates the full trial on reference accuracy and the gap between the endpoints. A passing trial fits the rankers on 160 training questions, checks routing disagreements on 40 other validation questions, and freezes the evaluation manifest and assignment locks for 10%, 25%, 50%, 75%, and 90% offload before dispatching any of the 200 test questions. The sweep replays those locks against one set of paired receipts. It reports accuracy, token usage, and latency at each budget alongside uniform random and hindsight oracle baselines. ARC-Challenge uses official split boundaries and screens for duplicate stems between splits. Its test questions also appear in historical RouterBench data, so this is a repeated-benchmark study with newly measured local outputs.

## Running and verifying

The supported environment is Python 3.12 with the versions in [`requirements.txt`](requirements.txt). Run the following from the project root.

```sh
python verify.py
python verify.py --pdf
python prospective-trial/local_trial.py --dry-run
python prospective-trial/local_trial.py
python prospective-trial/demo.py /tmp/routing-trial-demo
python prospective-trial/plan_audit.py prospective-trial/audit-scenario.example.json
```

The verifier checks release hashes, runs the unit tests, regenerates and compares the tables, and runs the synthetic demo in a temporary copy. The optional PDF build needs PDFLaTeX and the documented fonts. The demo needs a new output directory each run. Full refits additionally require the public benchmark archives documented in the [RouteLLM guide](research/README.md) and the [RouterBench guide](research/routerbench/README.md).
