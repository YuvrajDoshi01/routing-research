"""Replay the completed Gemini BBEH pairs and frozen Qwen routing policy offline."""

import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path

import bbeh_replay as replay
import gemini_trial as gemini
import local_endpoint as endpoint
import local_trial as local


ROLES = {"reference": "pro", "alternate": "flash"}


def load_frozen_manifest(local_run, manifest):
    lock_path = local_run / "frozen/lock.json"
    registration = gemini.read_json(local_run / "evaluation-registration.json")
    lock_sha = endpoint.file_digest(lock_path)
    if lock_sha != registration["lock_sha256"]:
        raise ValueError("The Qwen lock differs from its evaluation registration")
    lock = gemini.read_json(lock_path)

    prompts, manifest_sha = gemini.read_manifest(manifest)
    if manifest_sha != lock["manifest_sha256"]:
        raise ValueError("The Gemini manifest differs from the frozen Qwen evaluation manifest")
    with manifest.open(encoding="utf-8", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    official_rows = local.load_cohort()["evaluation"]
    official = {row["prompt_id"]: row for row in official_rows}
    frozen = {row["prompt_id"]: row for row in manifest_rows}
    if len(prompts) != 160 or len(frozen) != 160 or set(frozen) != set(official):
        raise ValueError("Expected the same 160 pinned prompts in the Gemini manifest and Qwen cohort")
    if {prompt.prompt_id for prompt in prompts} != set(frozen):
        raise ValueError("Gemini prompt IDs differ from the frozen manifest")
    for prompt in prompts:
        raw = frozen[prompt.prompt_id]
        source = official[prompt.prompt_id]
        if (
            prompt.task != raw["task"]
            or raw["task"] != source["task"]
            or raw["prompt"] != source["prompt"]
            or prompt.text != raw["prompt"]
        ):
            raise ValueError(f"Gemini input differs from the pinned BBEH row for {prompt.prompt_id}")

    weights = {task: spec["weight"] for task, spec in lock["plan"]["tasks"].items()}
    if len(weights) != 2 or set(weights.values()) != {0.5} or any(
        sum(row["task"] == task for row in official_rows) != 80 for task in weights
    ):
        raise ValueError("Expected two fixed task strata with 80 prompts and weight 0.5 each")
    quota = lock["alternate_calls"]
    if quota != 80:
        raise ValueError("Expected the frozen global quota of 80 alternate calls")
    for arm in ("incumbent", "candidate"):
        scores = {key: float(row[arm + "_score"]) for key, row in frozen.items()}
        if any(not math.isfinite(value) for value in scores.values()):
            raise ValueError(f"Invalid frozen Qwen score for {arm}")
        if replay.select_quota(scores, quota) != lock["assignments"][arm]:
            raise ValueError(f"Frozen Qwen assignment differs from its scores for {arm}")
    return prompts, official_rows, manifest_sha, lock_sha, lock, weights


def checked_number(receipt, field, *, whole):
    value = receipt.get(field)
    if value is None:
        if receipt["status"] == "ok":
            raise ValueError(f"Successful receipt is missing {field}")
        return None
    expected = (int,) if whole else (int, float)
    if type(value) not in expected or value < 0 or not math.isfinite(value):
        raise ValueError(f"Invalid receipt field {field}")
    return value


def read_pairs(run, prompts, manifest_sha):
    plan = gemini.read_json(run / "plan.json")
    if plan["manifest_sha256"] != manifest_sha:
        raise ValueError("Gemini plan manifest digest mismatch")
    if plan["runner_sha256"] != endpoint.file_digest(Path(gemini.__file__)):
        raise ValueError("The Gemini collector differs from the registered runner")
    versions = plan["expected_model_versions"]
    if set(versions) != set(gemini.MODELS) or set(versions) != set(ROLES.values()):
        raise ValueError("The Gemini plan must register both endpoint versions")
    if any(not isinstance(value, str) or not value.strip() for value in versions.values()):
        raise ValueError("The Gemini endpoint versions must be explicit")
    estimate = plan["estimate"]
    output_limit = estimate["max_candidate_tokens_per_attempt"]
    attempts = estimate["generation_attempts_per_prompt_model"]
    expected_estimate = gemini.estimate(
        len(prompts), estimate["max_input_tokens_per_attempt"], output_limit, attempts
    )
    if estimate != expected_estimate:
        raise ValueError("The Gemini plan estimate differs from the registered settings")

    folder = run / "receipts"
    pairs, terminal = {}, []
    for prompt in prompts:
        pairs[prompt.prompt_id] = {}
        body = gemini.request_body(prompt, output_limit)
        for role, provider_role in ROLES.items():
            version = versions[provider_role]
            receipt = gemini.latest_attempt(folder, prompt, provider_role, body, version, estimate)
            if receipt is None:
                raise ValueError(f"No terminal Gemini receipt for {prompt.prompt_id}/{provider_role}")
            gemini.check_terminal(receipt)
            status = receipt["status"]
            if status not in ("ok", "failure"):
                raise ValueError("Expected a terminal Gemini receipt")
            observed = receipt.get("observed_model_version")
            if observed != version and (status == "ok" or observed is not None):
                raise ValueError(f"Unexpected Gemini model version for {prompt.prompt_id}/{provider_role}")
            output = receipt.get("model_output") or ""
            if not isinstance(output, str):
                raise ValueError("Gemini model output must be text")
            terminal.append(receipt)
            pairs[prompt.prompt_id][role] = {
                "status": status,
                "model_output": output,
                "prompt_tokens": checked_number(receipt, "prompt_tokens", whole=True),
                "completion_tokens": checked_number(receipt, "completion_tokens", whole=True),
                "thinking_tokens": checked_number(receipt, "thinking_tokens", whole=True),
                "total_tokens": checked_number(receipt, "total_tokens", whole=True),
                "estimated_cost_micros": checked_number(receipt, "estimated_cost_micros", whole=True),
                "latency_ms": checked_number(receipt, "latency_ms", whole=False),
            }

    summary = gemini.read_json(run / "summary.json")
    if summary["complete_pairs"] != len(prompts):
        raise ValueError("Gemini summary does not report a complete evaluation cohort")
    maximum = summary["maximum_estimated_micros"]
    budget = plan["approved_budget_micros"]
    if (
        type(budget) is not int
        or type(maximum) is not int
        or maximum != estimate["maximum_estimated_micros"]
        or not 0 <= maximum <= budget
    ):
        raise ValueError("Gemini generation estimate differs from the registered cap or summary")
    if len(terminal) != summary["terminal_generations"] or len(terminal) != 2 * len(prompts):
        raise ValueError("Validated terminal generations differ from the registered run summary")
    empty_generations = sum(receipt["status"] != "ok" for receipt in terminal)
    if empty_generations != summary["empty_generations"]:
        raise ValueError("Validated empty generations differ from the registered run summary")
    estimates = [checked_number(receipt, "estimated_cost_micros", whole=True) for receipt in terminal]
    known_cost = sum(cost for cost in estimates if cost is not None)
    if known_cost != summary["estimated_terminal_usage_micros"] or known_cost > maximum:
        raise ValueError("Persisted terminal usage cost differs from the registered run summary")

    return pairs, {
        "endpoint_versions": versions,
        "api_host": plan["api_host"],
        "api_version": plan["api_version"],
        "thinking_level": plan["thinking_level"],
        "approved_budget_micros": budget,
        "maximum_estimated_micros": maximum,
        "terminal_generations": len(terminal),
        "empty_generations": empty_generations,
        "known_paired_collection_estimated_cost_micros": known_cost,
        "paired_collection_receipts_without_cost_estimate": estimates.count(None),
    }


def sum_known(receipts, field):
    values = [receipt[field] for receipt in receipts]
    return sum(values) if all(value is not None for value in values) else None


def selection_report(selection, rows, grades, pairs, weights, replay_calls):
    report = replay.summarize(selection, rows, grades, replay_calls, weights)
    selected = [pairs[key][role] for key, role in selection.items()]
    fields = ("prompt_tokens", "completion_tokens", "thinking_tokens")
    report["selected_usage"] = {field: sum_known(selected, field) for field in fields}
    report["selected_tokens"] = sum_known(selected, "total_tokens")
    report["selected_usage"]["total_tokens"] = report["selected_tokens"]
    report["selected_receipt_estimated_api_cost_micros"] = sum_known(selected, "estimated_cost_micros")
    report["selected_terminal_failures"] = sum(call["status"] == "failure" for call in selected)
    if any(call["latency_ms"] is None for call in selected):
        report["selected_endpoint_latency_ms"] = None
    return report


def relative_results(report, reference):
    accuracy = reference["weighted_accuracy_pct"]
    estimate = reference["selected_receipt_estimated_api_cost_micros"]
    routed_estimate = report["selected_receipt_estimated_api_cost_micros"]
    tokens, routed_tokens = reference["selected_tokens"], report["selected_tokens"]
    return {
        "accuracy_retention_pct": 100 * report["weighted_accuracy_pct"] / accuracy if accuracy else None,
        "selected_estimated_cost_delta_micros": (
            routed_estimate - estimate if routed_estimate is not None and estimate is not None else None
        ),
        "selected_estimated_cost_savings_pct": (
            100 * (estimate - routed_estimate) / estimate if estimate and routed_estimate is not None else None
        ),
        "selected_token_delta": (
            routed_tokens - tokens if routed_tokens is not None and tokens is not None else None
        ),
        "selected_token_savings_pct": (
            100 * (tokens - routed_tokens) / tokens if tokens and routed_tokens is not None else None
        ),
    }


def analyze(run, local_run, manifest):
    prompts, rows, manifest_sha, lock_sha, lock, weights = load_frozen_manifest(local_run, manifest)
    pairs, collection = read_pairs(run, prompts, manifest_sha)
    grades = local.grade(rows, pairs)
    quota = lock["alternate_calls"]
    all_calls = [call for pair in pairs.values() for call in pair.values()]
    complete_tokens = all(call["total_tokens"] is not None for call in all_calls)
    complete_latency = all(call["latency_ms"] is not None for call in all_calls)
    complete_cost = all(call["estimated_cost_micros"] is not None for call in all_calls)
    # Placeholders support the shared accuracy helpers. Missing measures are masked in the
    # result. When token usage is incomplete, the oracle uses IDs to break accuracy ties.
    calls = {
        key: {
            role: {"tokens": call["total_tokens"] if complete_tokens else 0,
                   "latency_ms": call["latency_ms"] if call["latency_ms"] is not None else 0.0}
            for role, call in pair.items()
        }
        for key, pair in pairs.items()
    }
    baseline = dict.fromkeys(pairs, "reference")
    selections = {
        "always_pro": baseline,
        "frozen_qwen_signed_transfer": lock["assignments"]["incumbent"],
        "frozen_qwen_gross_transfer": lock["assignments"]["candidate"],
        "quota_accuracy_oracle": replay.weighted_oracle(rows, grades, calls, weights, quota),
        "unrestricted_accuracy_oracle": replay.weighted_oracle(rows, grades, calls, weights),
    }
    policies = {
        name: selection_report(selection, rows, grades, pairs, weights, calls)
        for name, selection in selections.items()
    }
    for policy in policies.values():
        policy.update(relative_results(policy, policies["always_pro"]))

    random = replay.expected_random(rows, grades, calls, weights, quota)
    random["selected_endpoint_latency_order_statistics"] = (
        replay.random_latency(calls, quota) if complete_latency else None
    )
    if not complete_tokens:
        random["expected_selected_tokens"] = None
        random["expected_selected_tokens_exact_fraction"] = None
    p = Fraction(quota, len(rows))
    expected_random_cost = (
        sum((1 - p) * pair["reference"]["estimated_cost_micros"]
            + p * pair["alternate"]["estimated_cost_micros"] for pair in pairs.values())
        if complete_cost else None
    )
    random["expected_selected_receipt_estimated_api_cost_micros"] = (
        float(expected_random_cost) if expected_random_cost is not None else None
    )
    random["expected_selected_receipt_estimated_api_cost_exact_fraction_micros"] = (
        str(expected_random_cost) if expected_random_cost is not None else None
    )
    random.update(relative_results({
        "weighted_accuracy_pct": random["expected_weighted_accuracy_pct"],
        "selected_receipt_estimated_api_cost_micros": (
            float(expected_random_cost) if expected_random_cost is not None else None
        ),
        "selected_tokens": random["expected_selected_tokens"],
    }, policies["always_pro"]))

    paired = {
        f"{name}_vs_always_pro": replay.pairs_for(selection, baseline, rows, grades, weights)
        for name, selection in selections.items() if name != "always_pro"
    }
    paired["gross_transfer_vs_signed_transfer"] = replay.pairs_for(
        selections["frozen_qwen_gross_transfer"], selections["frozen_qwen_signed_transfer"],
        rows, grades, weights
    )
    return {
        "gemini_manifest_sha256": manifest_sha,
        "frozen_qwen_lock_sha256": lock_sha,
        "bootstrap": {"seed": replay.SEED, "draws": replay.BOOTSTRAP_DRAWS},
        "collection": collection,
        "global_alternate_quota": quota,
        "policies": policies,
        "paired_comparisons": paired,
        "uniform_exact_quota_random": random,
        "grading": (
            "Pinned BBEH targets and the original prompt text are verified against the local cohort. "
            "The registered Gemini request renderer is used for provenance validation. As in the Qwen "
            "trial, grading trims outer whitespace and requires an exact uppercase Boolean option or "
            "an ASCII signed integer equal to the arithmetic target. Terminal failures score incorrect."
        ),
        "scope": (
            "Fixed-cohort replay of saved Gemini pairs. Transfer policies reuse frozen Qwen assignments "
            "without fitting on Gemini outcomes. Oracles use the evaluation grades. McNemar and paired "
            "stratified bootstrap are conditional on these pairs and selections. Selected costs are "
            "counterfactual receipt estimates at the registered API rates. Paired collection costs use "
            "validated terminal receipt estimates. Charges for throttled attempts and provider-invoiced "
            "amounts are outside this accounting. Reported total tokens include thinking."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed Gemini run directory")
    parser.add_argument("--local-run", type=Path, default=local.OUTPUT, help="Frozen Qwen run directory")
    parser.add_argument("--manifest", type=Path, help="Gemini input CSV, defaulting to the frozen Qwen manifest")
    args = parser.parse_args()
    manifest = args.manifest or args.local_run / "evaluation-manifest.csv"
    print(json.dumps(analyze(args.run, args.local_run, manifest), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
