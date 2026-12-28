"""Replay registered ARC-Challenge quotas over saved paired local receipts."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import math
from pathlib import Path

import arc_trial
import bbeh_replay as stats
import local_endpoint as endpoint
import routing_comparison as ranking

DEFAULT_RUN = endpoint.ROOT / "research/data/arc-challenge/trial"
TASK = "arc_challenge"
EVALUATION_SIZE = 200
QUOTAS = (10, 25, 50, 75, 90)
PRIMARY_QUOTA = 50


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Registration and receipt timestamps must include the timezone")
    return parsed


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = {row["prompt_id"] for row in rows}
    if len(ids) != EVALUATION_SIZE or len(rows) != EVALUATION_SIZE:
        raise ValueError("Expected 200 unique evaluation prompts")
    if {row["task"] for row in rows} != {TASK}:
        raise ValueError("Unexpected ARC evaluation task")
    for row in rows:
        for policy in stats.POLICIES:
            field = f"{policy}_score"
            row[field] = float(row[field])
            if not math.isfinite(row[field]):
                raise ValueError(f"Nonfinite frozen {policy} score")
    return rows


def load_locks(folder, registration, manifest, rows):
    if set(registration["quotas"]) != {str(percent) for percent in QUOTAS}:
        raise ValueError("Registration must contain every planned quota")
    manifest_digest = endpoint.file_digest(manifest)
    locked = {}
    for percent in QUOTAS:
        directory = folder / "frozen" / str(percent)
        expected = registration["quotas"][str(percent)]
        lock_path = directory / "lock.json"
        if (endpoint.file_digest(lock_path) != expected["lock_sha256"]
                or endpoint.file_digest(directory / "audit_ids.csv") != expected["audit_ids_sha256"]):
            raise ValueError(f"Frozen lock or audit digest mismatch for quota {percent}")
        lock = stats.read_json(lock_path)
        quota = EVALUATION_SIZE * percent // 100
        if (lock["manifest_sha256"] != manifest_digest
                or lock["alternate_calls"] != quota or expected["alternate_calls"] != quota):
            raise ValueError(f"Frozen manifest or offload count changed for quota {percent}")
        tasks = lock["plan"]["tasks"]
        if set(tasks) != {TASK} or tasks[TASK]["n"] != EVALUATION_SIZE or tasks[TASK]["weight"] != 1:
            raise ValueError(f"Unexpected task size or weight for quota {percent}")
        if set(lock["assignments"]) != set(stats.POLICIES):
            raise ValueError(f"Unexpected policies for quota {percent}")
        for policy in stats.POLICIES:
            scores = {row["prompt_id"]: row[f"{policy}_score"] for row in rows}
            if stats.select_quota(scores, quota) != lock["assignments"][policy]:
                raise ValueError(f"Frozen policy assignments and scores differ for quota {percent}")
        locked[percent] = lock
    return locked


def read_eval_outcomes(folder, rows, registration, lock, grades):
    registered_at = timestamp(registration["registered_utc"])
    calls = {}
    missing_usage = set()
    for row in rows:
        key = row["prompt_id"]
        calls[key] = {}
        for role in stats.ROLES:
            reservation_path, receipt_path = endpoint.call_paths(folder / "calls", key, role)
            reservation = stats.read_json(reservation_path)
            receipt = stats.read_json(receipt_path)
            if ((receipt["prompt_id"], receipt["role"], receipt["stage"]) != (key, role, "evaluation")
                    or any(receipt.get(field) != val for field, val in reservation.items())
                    or reservation["endpoint_version"] != lock["plan"]["endpoints"][role]
                    or timestamp(reservation["reserved_utc"]) <= registered_at
                    or timestamp(receipt["resolved_utc"]) < timestamp(reservation["reserved_utc"])
                    or type(receipt["cost_micros"]) is not int or receipt["cost_micros"] != 0):
                raise ValueError(f"Invalid zero-API-spend reservation or receipt for {key}/{role}")
            raw = bytes.fromhex(receipt["raw_response_hex"])
            if endpoint.digest(raw) != receipt["response_sha256"]:
                raise ValueError(f"Response digest mismatch for {key}/{role}")

            status = receipt["status"]
            latency = receipt["latency_ms"]
            if status not in ("ok", "failure") or (status == "failure" and grades[key][role]):
                raise ValueError(f"Invalid endpoint status or grade for {key}/{role}")
            if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
                raise ValueError(f"Invalid elapsed latency for {key}/{role}")

            counts = (receipt["prompt_tokens"], receipt["completion_tokens"])
            if receipt["usage_available"] is True:
                if any(type(count) is not int or count < 0 for count in counts):
                    raise ValueError(f"Invalid measured token usage for {key}/{role}")
                tokens = sum(counts)
            elif receipt["usage_available"] is False and counts == (None, None) and status == "failure":
                missing_usage.add((key, role))
                # The shared replay helpers require numbers. Any total that uses
                # this placeholder is withheld, and oracle ties ignore all tokens.
                tokens = 0
            else:
                raise ValueError(f"Inconsistent token usage fields for {key}/{role}")
            calls[key][role] = {"tokens": tokens, "latency_ms": latency}
    return calls, missing_usage


def endpoint_outcomes(grades):
    counts = Counter((pair["reference"], pair["alternate"]) for pair in grades.values())
    return {
        "both_correct": counts[1, 1],
        "reference_only": counts[1, 0],
        "alternate_only": counts[0, 1],
        "both_incorrect": counts[0, 0],
    }


def endpoint_resources(result, reference):
    def change(value, baseline):
        return 100 * (value - baseline) / baseline if value is not None and baseline else None

    return {
        "selected_tokens_change_pct": change(result["selected_tokens"], reference["selected_tokens"]),
        "selected_endpoint_latency_ms_change_pct": {
            rank: change(ms, reference["selected_endpoint_latency_ms"][rank])
            for rank, ms in result["selected_endpoint_latency_ms"].items()
        },
        "accuracy_retention_pct": (
            100 * result["correct"] / reference["correct"] if reference["correct"] else None
        ),
        "api_charges_micros": 0,
        "api_cost_savings_pct": None,
    }


def frontier(points, resources):
    """Maximize correct answers and minimize all specified resource measures."""
    objectives = {
        name: (-row["correct"], *(measure(row) for measure in resources))
        for name, row in points.items()
    }
    return [
        name for name, own in objectives.items()
        if not any(
            contender != own and all(value <= limit for value, limit in zip(contender, own))
            for contender in objectives.values()
        )
    ]


def replay(folder):
    manifest = folder / "evaluation-manifest.csv"
    rows = read_manifest(manifest)
    registration = stats.read_json(folder / "evaluation-registration.json")
    locks = load_locks(folder, registration, manifest, rows)
    keys = [row["prompt_id"] for row in rows]
    grades = stats.read_json(folder / "evaluation-paired-grades.json")
    stats.validate_grades(grades, keys)
    calls, missing_usage = read_eval_outcomes(folder, rows, registration, locks[PRIMARY_QUOTA], grades)
    weights = {TASK: 1}
    development = arc_trial.load_cohort()[0]["development"]
    dev_grades = stats.read_json(folder / "development-grades.json")
    dev_ids = {row["prompt_id"] for row in development}
    stats.validate_grades(dev_grades, dev_ids)
    rankers_path = folder / "rankers.json"
    ranker_digest = endpoint.file_digest(rankers_path)
    if any(lock["artifacts"]["rankers"]["sha256"] != ranker_digest for lock in locks.values()):
        raise ValueError("Frozen ARC ranker digest mismatch")
    if set(stats.read_json(rankers_path)[TASK]["development_prompt_ids"]) != dev_ids:
        raise ValueError("Frozen ARC ranker development IDs differ from the pinned cohort")
    development_gains = ranking.development_task_gains(development, dev_grades)
    sw_scores = ranking.routellm_scores(development, dev_grades, rows)
    ranking_results = []

    def summarize_selection(selection):
        result = stats.summarize(selection, rows, grades, calls, weights)
        if any(slot in missing_usage for slot in selection.items()):
            result["selected_tokens"] = None
        return result

    def summarize_random(quota):
        result = stats.expected_random(rows, grades, calls, weights, quota)
        if missing_usage:
            result["expected_selected_tokens"] = None
            result["expected_selected_tokens_exact_fraction"] = None
        result["selected_endpoint_latency_order_statistics"] = stats.random_latency(calls, quota)
        return result

    # Select by accuracy alone whenever any endpoint usage is unknown.
    oracle_calls = calls if not missing_usage else {
        key: {role: {"tokens": 0} for role in stats.ROLES} for key in keys
    }
    reference = dict.fromkeys(keys, "reference")
    alternate = dict.fromkeys(keys, "alternate")
    baseline = summarize_selection(reference)
    all_alternate = summarize_selection(alternate)
    points = {"always_reference": baseline, "always_alternate": all_alternate}
    unrestricted_oracle = stats.weighted_oracle(rows, grades, oracle_calls, weights)
    quota_results = {}

    for percent, lock in locks.items():
        quota = lock["alternate_calls"]
        ranking_results.append(
            ranking.quota_comparison(rows, grades, weights, lock["assignments"], development_gains, sw_scores)
        )
        signed, gross = (lock["assignments"][policy] for policy in ("incumbent", "candidate"))
        policies = {}
        for name, selection in (("signed", signed), ("gross", gross)):
            result = summarize_selection(selection)
            points[f"{percent}% {name}"] = result
            policies[name] = {
                **result, **endpoint_resources(result, baseline),
                "vs_always_reference": stats.pairs_for(selection, reference, rows, grades, weights),
            }
        oracle = stats.weighted_oracle(rows, grades, oracle_calls, weights, quota)
        ceiling = summarize_selection(oracle)
        quota_results[str(percent)] = {
            "primary_quota": percent == PRIMARY_QUOTA,
            "alternate_calls": quota,
            "policies": policies,
            "assignment_disagreements": sum(signed[key] != gross[key] for key in keys),
            "gross_vs_signed": stats.pairs_for(gross, signed, rows, grades, weights),
            "uniform_random": summarize_random(quota),
            "quota_accuracy_oracle": {
                **ceiling,
                "headroom_over_signed_pp": 100 * (ceiling["correct"] - policies["signed"]["correct"]) / len(rows),
                "headroom_over_gross_pp": 100 * (ceiling["correct"] - policies["gross"]["correct"]) / len(rows),
            },
        }

    def p50(row):
        return row["selected_endpoint_latency_ms"]["p50"]

    def p95(row):
        return row["selected_endpoint_latency_ms"]["p95"]

    def tokens(row):
        return row["selected_tokens"]

    return {
        "scope": (
            "Fixed-cohort paired replay using measured local endpoint receipts. Only the 50% quota is "
            "primary. Other quota comparisons are exploratory. Exact McNemar tests and pointwise "
            "paired bootstrap intervals hold the registered selections fixed and do not quantify "
            "generalization to a new quota assignment or evaluation batch. The oracle uses evaluation "
            "outcomes. Random routing values are exact over uniform fixed-quota assignments."
        ),
        "evaluation_prompts": len(rows),
        "measured_evaluation_calls": sum(len(pair) for pair in calls.values()),
        "paired_endpoint_correctness": endpoint_outcomes(grades),
        "bootstrap": {"draws": stats.BOOTSTRAP_DRAWS, "seed": stats.SEED},
        "ranking_comparison": ranking.comparison_report(ranking_results, development_gains),
        "always_reference": baseline,
        "always_alternate": {
            **all_alternate, **endpoint_resources(all_alternate, baseline),
            "vs_always_reference": stats.pairs_for(alternate, reference, rows, grades, weights),
        },
        "unrestricted_accuracy_oracle": summarize_selection(unrestricted_oracle),
        "quotas": quota_results,
        **({"token_coverage": {
            "evaluation_calls_missing_usage": len(missing_usage),
            "note": (
                "A terminal failure scores as incorrect. Its measured elapsed latency is retained. "
                "Token totals with missing usage and token frontiers are withheld. Oracle selection "
                "breaks accuracy ties without token usage."
            ),
        }} if missing_usage else {}),
        "pareto_frontiers": {
            "eligible_policies": list(points),
            "accuracy_vs_tokens": None if missing_usage else frontier(points, (tokens,)),
            "accuracy_vs_p50": frontier(points, (p50,)),
            "accuracy_vs_p95": frontier(points, (p95,)),
            "accuracy_vs_tokens_p50_p95": None if missing_usage else frontier(points, (tokens, p50, p95)),
        },
        "api_charges_micros": 0,
        "api_cost_savings_pct": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    print(json.dumps(replay(args.run), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
