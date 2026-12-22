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

## Register the design

1. Choose a named fresh source and eligibility rule with the necessary authorization. Record dates, source revisions, selection and exclusions. Check against the recoverable historical archives. The old v4 inventory could not be recovered, so disclose unknown overlap unless you can supply it. Use the human or semantic checks in [FRESHNESS.md](FRESHNESS.md) before locking. The tool checks normalized exact matches only.
2. Freeze a single candidate, incumbent, endpoint pair with exact versions, task weights, task loss margin, batch size, audit count per task, and exact offload fraction. Freeze judge instructions and runner configuration, including decoding, retry and failure policy. Use pilot outcomes separate from evaluation to design the audit. The sample planner shows scenario-dependent pass rates, not a deployment guarantee. Freeze one audit size and make one primary decision.
3. Set two budgets if testing costs. `budget_micros` is a per-policy replay cap. `collection_budget_micros` covers the actual paired shadow trial. Provide validated endpoint reservations and `collection_overhead_reserve_micros` for routing, scoring, retry or other expenses as applicable. Providers must independently enforce actual authorization and limits.

## Freeze the cohort

Prepare `plan.json` with the fields shown by the demo. Set `synthetic=false` for real data. `artifacts` maps names to paths relative to the plan. Supply the actual frozen ranking code and metadata, runner configuration, judge and sampling materials, and pricing rules if testing costs. The manifest includes `prompt_id,task,source_id,prompt,incumbent_score,candidate_score`. Smaller scores route to the alternate first. Generate scores with frozen rankers that cannot access fresh outcomes. When comparing costs, add the reserve columns documented in [SCHEMA.md](SCHEMA.md). Put one canonical normalized prompt hash per line in the historical index.

```sh
python trial.py freeze --plan plan.json --manifest manifest.csv \
  --history historical_hashes.txt --out frozen
```

Save the printed lock SHA-256 in a timestamped, access-controlled or immutable project record before gathering outcomes. Keep the cohort manifest and all hashed artifacts, verify them against the lock before dispatch, and retain evidence of the data cutoffs and scorer provenance. A local hash alone does not establish when a file was frozen. A production runner or authorized collector must enforce privacy, billing and timing. The script only creates records.

## Collect, blind and analyze

Collect both endpoint responses for every registered prompt without exposing audit membership to collectors. Record terminal receipts with the actual endpoint versions and digest of raw response (for successful requests). Treat terminal failures as incorrect and retain them in the denominator. The primary audit subset is fixed with outcome-independent random sampling without replacement. Transfer its prompt IDs to a separate evaluator. Shuffle and blind endpoint identities and model outputs for human judging. Retain the key and judge decisions separately before revealing the mapping. Assigning scores, meter readings, or changing audit rows after viewing comparative outcomes invalidates the protocol.

```sh
python trial.py analyze --lock frozen/lock.json --sha256 THE_REGISTERED_SHA256 \
  --receipts receipts.csv --scores scores.csv --costs ledger.csv
```

Omit `--costs` when the preregistration elects accuracy-only evaluation. The audit must score every selected disagreement exactly once. Complete receipts cover both endpoints on all rows. Changing the toolchain or registered endpoint versions and dropping failed rows stops analysis.

## Read the decision

- **Accuracy:** Separate exact hypergeometric bounds on wins and losses provide simultaneous lower bounds for all task-level accuracy contrasts. Pooled gain uses the preset weights. The pooled lower bound must be strictly positive and every task lower bound must meet its loss margin. Task denominators are all registered prompts. This is inference over random audits of fixed paired outcomes. Exact batch selection creates dependence, so the primary analysis avoids IID prompt testing. The alternate IID estimator in `inference.py` is available only for a separately justified, frozen per-prompt design.
- **Money:** Both replayed bills and reservations must fit the preregistered per-policy cap, candidate replay cannot cost more than incumbent, and measured paired collection must fit its separate cap. Replayed policy charges, estimated reserves and actual trial costs are distinct. `hard_cap_enforced=false` is intentional. The tool validates submitted ledgers and cannot verify provider invoices or stop an API request.
- **Scope:** `evidence_passed` supports this batch-level decision conditional on executor integrity and the registered assumptions. It authorizes no deployment. Future-traffic claims need additional independently collected batches and preregistered batch-level inference.

See [SCHEMA.md](SCHEMA.md) for field definitions and [FRESHNESS.md](FRESHNESS.md) for independent launch risks and mitigation options.
