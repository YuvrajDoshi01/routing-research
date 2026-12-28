# Prospective Routing Trial Kit

This kit prepares a one-batch paired shadow trial on newly collected prompts. It freezes the comparison, validates dispatch and scoring records, and reports whether prespecified accuracy and cost criteria pass. The core verifier consumes local files. The pinned local runner can generate paired responses over loopback with a $0 API cap. The synthetic fixture exercises the workflow without establishing any real performance claim.

## Quick check

Use Python 3.12 in a clean environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py /tmp/fresh-routing-demo
python plan_audit.py audit-scenario.example.json
```

The demo creates a complete synthetic example, including plan, manifest, endpoint receipts and ledger. Choose a new output directory each time. Example costs and endpoint versions are fictional.

## Run the pinned local trial

From the repository root, provision the pinned BBEH inputs, historical prompt index, Qwen GGUF files and Vulkan runtime described in [Trial preparation](../docs/TRIAL-PREPARATION.md). Then run:

```sh
python prospective-trial/local_trial.py --dry-run
python prospective-trial/local_trial.py
```

The launcher verifies the packaged cohort and pinned assets. It uses a fixed run directory, loopback-only generation, durable request reservations and zero retries. The cap is 760 generations with a maximum 3,112,960 combined tokens and $0 in API charges. It fits the rankers on development outcomes, records pilot assignments before pilot collection, and locks evaluation assignments before evaluation generation. It produces paired receipts and grades, a per-prompt local API ledger, and a comparative report. An unresolved reservation halts resume without resending that request. [Local trial results](../results.md)

## Replay the reserve prompt format pilot

The pilot compares answer-only and brief reasoning prompts on the 20 previously unused BBEH reserve items. Each prompt runs once in each format on both installed Qwen endpoints, for 80 local generations. Both formats have the same 512 completion-token cap and 4,096-token context. Format order alternates within each task and model. The second format requires a rationale followed by exactly one final line such as `FINAL: (A)` or `FINAL: -42`. Format failures and truncated outputs are counted separately and score as incorrect.

```sh
python prospective-trial/bbeh_reasoning_pilot.py --dry-run
python prospective-trial/bbeh_reasoning_pilot.py
```

The run saves a frozen protocol, paired receipts, and a report under `research/data/bbeh/local-reasoning-pilot/`. The endpoint runtime is the same pinned loopback setup described above. Reusing the command resumes only slots with no reservation. A reservation without a terminal response stops the run. The reserve prompts are now an exploratory cohort for this project.

## Run the ARC-Challenge calibration probe

Save the [AllenAI ARC archive](https://s3-us-west-2.amazonaws.com/ai2-website/data/ARC-V1-Feb2018.zip) as `research/data/arc-challenge/source/ARC-V1-Feb2018.zip` in the ignored data directory. The runner checks SHA-256 `6d2d5ab50b2ceec6ba5f79c921be77cf2de712ea25a2b3f4fff3acc101cecfa0` and verifies the pinned local model artifacts.

```sh
python prospective-trial/arc_trial.py --dry-run
python prospective-trial/arc_trial.py --probe
```

The probe runs both local models on the same 20 validation questions. The full-run gate requires at least 10 correct reference answers and a lead of at least three correct answers over the alternate. If the gate passes, run:

```sh
python prospective-trial/arc_trial.py --run
python prospective-trial/arc_sweep.py
```

The full run uses 160 training questions for development, 40 additional validation questions for the pilot, and 200 test questions for evaluation. The sweep uses the saved evaluation pairs across five alternate-call budgets. Model inference runs on localhost with $0 API spend.

Normalized ARC-Challenge question stems match RouterBench for 6 of 1,119 train rows, 298 of 299 validation rows, and 1,172 of 1,172 test rows. The local measurements use an existing benchmark and newly generated responses. [Historical benchmark source](https://github.com/withmartian/routerbench)

## Reproduce the headline comparison

From the repository root, run the generator against the bundled BBEH and ARC-Challenge aggregate replays.

```sh
python prospective-trial/headline_figure.py --output-dir /tmp/routing-headline
```

The [table](headline-routing.md) and [figure](headline-routing.svg) use the same accuracy points. The verifier regenerates both in a fresh directory and compares them byte for byte. This step needs only the two bundled JSON reports.

## Prepare a Gemini Pro/Flash collection

The collector uses Gemini Developer API text requests to `gemini-3.1-pro-preview` and `gemini-3.8-flash`. Start with a disjoint pilot manifest with columns `prompt_id,task,prompt` and one unique ID per row. Include the answer-format instruction in `prompt` and keep grading targets in a separate local file. Freeze source and grading rules separately from this collection script. [Google model catalog](https://aistudio.google.com/docs/models)

From the repository root, estimate the authorized workload locally. The dry run reads no key and makes no network requests.

```sh
python prospective-trial/gemini_trial.py prompts.csv --dry-run \
  --max-input-tokens 4096 --max-output-tokens 1024 --attempts 3
```

The reserve multiplies the exact manifest size by both models and all allowed attempts. It charges up to the input cap and reserves 65,536 thinking tokens on top of the configured visible output cap for each attempt. The estimate uses standard text pricing through 200,000 input tokens with the higher January 2027 Flash rates. For 160 prompts and the example flags it reserves 960 possible attempts and 629,882,880 µUSD ($629.882880). This is a conservative reservation based on published model limits and rates. Check current prices before approving a budget. [Gemini pricing](https://aistudio.google.com/docs/pricing)

For a later approved run, set `GOOGLE_API_KEY` in the local shell and use the same manifest and token limits with `--execute --out PATH --budget-micros APPROVED_CAP --pro-version EXPECTED_PRO --flash-version EXPECTED_FLASH`. Set both expected versions to the exact `modelVersion` strings registered for the study. The published endpoint IDs identify the requested models. The collector checks the returned version in every generation receipt because the provider controls endpoint revisions. The local gate rejects an estimate above the approved amount before reading the key. Approve the workload and set provider-side controls separately.

During collection, the runner checks input counts before dispatch and stores the plan, per-attempt reservations, response hashes, terminal response and usage receipts, and aggregate estimated usage. Explicit HTTP 429 responses may be retried within the reserved attempt count. Backoff honors bounded retry hints. Reuse the same arguments and output directory to resume. An unresolved reservation stops dispatch so its outcome can be reconciled before resending. For the registered BBEH transfer experiment, use the frozen Qwen evaluation manifest and keep the completed Gemini run under the ignored `research/data/` directory. The Gemini collector sends the original manifest prompts, while the Qwen runner adds a final-answer instruction. The replay uses the pinned BBEH answer keys and the same exact-match grading rule for both Gemini endpoints. Use the same format instructions across model families when designing an independent comparison.

```sh
python prospective-trial/gemini_replay.py --run research/data/bbeh/gemini-trial
```

This validates receipts and applies the frozen Qwen routing choices to the saved Gemini pair. It reports realized paired collection usage and counterfactual selected call estimates from the registered rates. Gemini endpoint performance, routing transfer, and actual provider invoices answer different questions.

## Plan a fixed-quota confirmation

Verify that the prompt manifests are disjoint with the split audit below before scoring the pilot. The sizing command accepts a scores-only pilot manifest and checks for overlapping IDs. Score the pilot with the single frozen learned router and collect paired binary grades. The score CSV has `prompt_id,task,candidate_score` columns. The grades JSON maps each pilot ID to an object with integer `reference` and `alternate` grades. From the repository root, screen within-task score predictability and compare candidate evaluation sizes.

```sh
python prospective-trial/pilot_sizing.py --pilot-scores pilot-scores.csv \
  --pilot-grades pilot-grades.json --development development.csv \
  --evaluation evaluation.csv --sizes 100 200 400 --quota 1/2
```

Each size applies per task. Use `--designs` for a JSON list of candidate task maps with explicit integer `n` and `alternate_calls` per task. The planner resamples whole paired prompts within task and compares the frozen ranking rule with expected uniform within-task random routing at the same integer quotas. The default planning targets are a +2 percentage-point effect, a 1.5-point interval half-width, and 80% power. Review the pilot signal and planning assumptions before freezing the evaluation design. Overlapping splits do not provide independent planning replicates.

## Audit split integrity and freeze the comparison

Run the cross-split audit on prompt manifests before finalizing a design. It records canonical exact matches and character-trigram similarity flags for review. Use `--archived arc` or `--archived bbeh` with `audit` to reconstruct the pinned local cohorts when their source data is staged.

```sh
python prospective-trial/split_audit.py audit \
  --split development=development.csv --split pilot=pilot.csv --split evaluation=evaluation.csv
```

The companion lock rejects overlapping IDs and exact normalized prompt matches. It records cross-split near matches for review, pins artifact hashes, and freezes each evaluation prompt’s endpoint selection. Use this plan structure with the actual versions, task names, sample sizes, and quotas. Each artifact path is relative to the plan. Replace the digest placeholders with the corresponding SHA-256 values.

```json
{
  "trial_id": "routing-confirmation-v1",
  "endpoint_versions": {"reference": "reference-revision", "alternate": "alternate-revision"},
  "grader_version": "grader-revision",
  "score_column": "candidate_score",
  "score_direction": "lower",
  "tasks": {"task_name": {"n": 400, "alternate_calls": 200}},
  "artifacts": {
    "ranker": {"path": "ranker.json", "sha256": "<ranker digest>"},
    "grader": {"path": "grader.py", "sha256": "<grader digest>"},
    "runner": {"path": "runner.py", "sha256": "<runner digest>"},
    "sampling": {"path": "sampling.json", "sha256": "<sampling digest>"}
  }
}
```

```sh
python prospective-trial/split_audit.py freeze confirmatory-plan.json confirmatory-lock.json \
  --split development=development.csv --split pilot=pilot.csv --split evaluation=evaluation.csv
python prospective-trial/split_audit.py check confirmatory-plan.json confirmatory-lock.json \
  --expected-sha256 REGISTERED_DIGEST \
  --split development=development.csv --split pilot=pilot.csv --split evaluation=evaluation.csv
```

Register the lock digest before dispatch. After collecting and grading both endpoints on every evaluation prompt, compute the learned policy’s gain over expected uniform within-task random routing at the same quotas. The command reports the exact random-allocation variance conditional on the fixed evaluation cohort. The pilot planner resamples paired prompts to estimate precision and power.

```sh
python prospective-trial/routing_comparison.py --lock confirmatory-lock.json \
  --lock-sha256 REGISTERED_DIGEST --manifest evaluation.csv --grades evaluation-grades.json
```

Use `--assignment incumbent` for a legacy multi-policy lock when `incumbent` identifies the historical policy you want to analyze.

## Register the legacy paired-audit design

1. Choose a named fresh source and eligibility rule with the necessary authorization. Record dates, source revisions, selection and exclusions. Check against the recoverable historical archives. The old v4 inventory could not be recovered, so disclose unknown overlap unless you can supply it. Use the human or semantic checks in [FRESHNESS.md](FRESHNESS.md) before locking. The tool checks normalized exact matches only.
2. Freeze a single candidate, incumbent, endpoint pair with exact versions, task weights, task loss margin, batch size, audit count per task, and exact offload fraction. Freeze judge instructions and runner configuration, including decoding, retry and failure policy. Use pilot outcomes separate from evaluation to design the audit. The sample planner shows scenario-dependent pass rates, not a deployment guarantee. Freeze one audit size and make one primary decision.
3. Set two budgets if testing costs. `budget_micros` is a per-policy replay cap. `collection_budget_micros` covers the actual paired shadow trial. Provide validated endpoint reservations and `collection_overhead_reserve_micros` for routing, scoring, retry or other expenses as applicable. Providers must independently enforce actual authorization and limits.

### Freeze the legacy cohort

Prepare `plan.json` with the fields shown by the demo. Set `synthetic=false` for real data. `artifacts` maps names to paths relative to the plan. Supply the actual frozen ranking code and metadata, runner configuration, judge and sampling materials, and pricing rules if testing costs. The manifest includes `prompt_id,task,source_id,prompt,incumbent_score,candidate_score`. Smaller scores route to the alternate first. Generate scores with frozen rankers that cannot access fresh outcomes. When comparing costs, add the reserve columns documented in [SCHEMA.md](SCHEMA.md). Put one canonical normalized prompt hash per line in the historical index.

```sh
python trial.py freeze --plan plan.json --manifest manifest.csv \
  --history historical_hashes.txt --out frozen
```

Save the printed lock SHA-256 in a timestamped, access-controlled or immutable project record before gathering outcomes. Keep the cohort manifest and all hashed artifacts, verify them against the lock before dispatch, and retain evidence of the data cutoffs and scorer provenance. A local hash alone does not establish when a file was frozen. A production runner or authorized collector must enforce privacy, billing and timing. The script only creates records.

### Collect, blind and analyze the legacy audit

Collect both endpoint responses for every registered prompt without exposing audit membership to collectors. Record terminal receipts with the actual endpoint versions and digest of raw response (for successful requests). Treat terminal failures as incorrect and retain them in the denominator. The primary audit subset is fixed with outcome-independent random sampling without replacement. Transfer its prompt IDs to a separate evaluator. Shuffle and blind endpoint identities and model outputs for human judging. Retain the key and judge decisions separately before revealing the mapping. Assigning scores, meter readings, or changing audit rows after viewing comparative outcomes invalidates the protocol.

```sh
python trial.py analyze --lock frozen/lock.json --sha256 THE_REGISTERED_SHA256 \
  --receipts receipts.csv --scores scores.csv --costs ledger.csv
```

Omit `--costs` when the preregistration elects accuracy-only evaluation. The audit must score every selected disagreement exactly once. Complete receipts cover both endpoints on all rows. Changing the toolchain or registered endpoint versions and dropping failed rows stops analysis.

### Read the legacy audit decision

- **Accuracy:** Separate exact hypergeometric bounds on wins and losses provide simultaneous lower bounds for all task-level accuracy contrasts. Pooled gain uses the preset weights. The pooled lower bound must be strictly positive and every task lower bound must meet its loss margin. Task denominators are all registered prompts. This is inference over random audits of fixed paired outcomes. Exact batch selection creates dependence, so the primary analysis avoids IID prompt testing. The alternate IID estimator in `inference.py` is available only for a separately justified, frozen per-prompt design.
- **Money:** Both replayed bills and reservations must fit the preregistered per-policy cap, candidate replay cannot cost more than incumbent, and measured paired collection must fit its separate cap. Replayed policy charges, estimated reserves and actual trial costs are distinct. `hard_cap_enforced=false` is intentional. The tool validates submitted ledgers and cannot verify provider invoices or stop an API request.
- **Scope:** `evidence_passed` supports this batch-level decision conditional on executor integrity and the registered assumptions. It authorizes no deployment. Future-traffic claims need additional independently collected batches and preregistered batch-level inference.

See [SCHEMA.md](SCHEMA.md) for field definitions and [FRESHNESS.md](FRESHNESS.md) for independent launch risks and mitigation options.
