# Input schemas and accounting

## Registration

See the synthetic `plan.json` emitted by `demo.py`. All money fields are unsigned integer USD microdollars. A unit is $0.000001. Pin endpoints and release versions explicitly. Internal IDs must be unique, stable, opaque, and independent of the measured outcomes.

Each task has an exact manifest size `n`, fixed weight and registered maximum audit count `audit_n`. The realized audit count is the smaller of that count and the number of assignment disagreements. A nonempty disagreement group requires a nonzero audit count. The test selects exactly floor(offload_numerator × N / offload_denominator) alternate calls per policy. Task assignments may differ across policies.

The text overlap index contains one SHA-256 of normalized prompt text per line. Normalize using NFKC, case-folding and single whitespace. Treat it as an index of the archives actually checked, with its own provenance outside the hash list.

## Receipt and score files

- `receipts.csv`: `prompt_id,role,endpoint_version,status,response_sha256`. Exactly two records per prompt, with roles reference and alternate. A terminal `ok` row carries the SHA-256 of the stored raw response. A terminal `failure` row can use an empty hash and must be scored incorrect if audited. Store receipt IDs, raw responses, timestamps, attempted requests and failure logs separately. An HTTP retry belongs in the cost ledger, not as another terminal record.
- `scores.csv`: `prompt_id,reference_correct,alternate_correct`. Exactly one row per frozen audit ID. Values are 0 or 1. Other rows are not accepted. Use the frozen join key to map blinded judgments back to the endpoint roles.

## Monetary fields

When `compare_cost=true`, the manifest also requires `reserve_reference_micros,reserve_alternate_micros,reserve_routing_micros`. Optional `incremental_routing_policies` names arms with separately metered extra routing, requiring `reserve_routing_<policy>_micros` and `cost_routing_<policy>_micros`. Common routing overhead applies equally. Use conservative predispatch estimates under the actual retry policy. These quotes alone do not guarantee compliance.

Exactly one `ledger.csv` row is required per prompt, with `prompt_id` and the following fields. Enter an explicit zero only for a verified zero charge.

| Fields | Meaning |
|---|---|
| `cost_reference_micros`, `cost_alternate_micros` | Endpoint charges from paired generation that can be assigned to one policy's counterfactual selected response |
| `cost_reference_retry_micros`, `cost_alternate_retry_micros` | Charges for retries associated with each counterfactual selection |
| `cost_routing_micros` | Common measured or replay-attributed routing cost |
| `cost_audit_reference_micros`, `cost_audit_alternate_micros` | Actual paid endpoint charges for the paired experiment, including its retries |
| `cost_audit_overhead_micros` | Actual measured grading or audit overhead |
| `cost_trial_other_micros` | Separately metered actual trial costs outside the paired audit |

The counterfactual fields can describe the same recorded charges as the audit fields, but are never added to the actual paid total. A prospective run requiring costs must set `report_total_trial_spend=true`, declare `collection_budget_micros` and `collection_overhead_reserve_micros`, and reconcile these rows to provider and infrastructure receipts. Offload parity alone does not imply cost parity. For validation on multiple batches, preregister a new primary analysis instead of treating this batch rule as cumulative evidence.
