"""Replay previously collected BBEH pairs without making endpoint requests."""

import argparse
import csv
from fractions import Fraction
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import local_endpoint as endpoint
import local_trial as trial
import routing_comparison as ranking


ROLES = ("reference", "alternate")
POLICIES = ("incumbent", "candidate")
SEED = 20261222
BOOTSTRAP_DRAWS = 20_000
TOKEN_PENALTY = 0.1  # Gross-risk units per 1,000 predicted additional tokens.


def read_json(path):
    return json.loads(path.read_bytes())


def outcomes(folder, rows, stage):
    calls = {}
    for row in rows:
        key = row["prompt_id"]
        calls[key] = {}
        for role in ROLES:
            _, path = endpoint.call_paths(folder / "calls", key, role)
            call = read_json(path)
            if (call["prompt_id"], call["role"], call["stage"]) != (key, role, stage):
                raise ValueError(f"Receipt identity mismatch for {key}/{role}")
            if endpoint.digest(bytes.fromhex(call["raw_response_hex"])) != call["response_sha256"]:
                raise ValueError(f"Response digest mismatch for {key}/{role}")
            if call["status"] != "ok" or not call["usage_available"]:
                raise ValueError(f"Replay requires measured usage for {key}/{role}")
            for field in ("prompt_tokens", "completion_tokens"):
                if type(call[field]) is not int or call[field] < 0:
                    raise ValueError(f"Invalid token usage for {key}/{role}")
            latency = call["latency_ms"]
            if not math.isfinite(latency) or latency < 0:
                raise ValueError(f"Invalid latency for {key}/{role}")
            calls[key][role] = {
                "tokens": call["prompt_tokens"] + call["completion_tokens"],
                "latency_ms": latency,
            }
    return calls


def validate_grades(grades, keys):
    if set(grades) != set(keys):
        raise ValueError("Grade IDs differ from the cohort")
    for pair in grades.values():
        if set(pair) != set(ROLES) or any(type(x) is not int or x not in (0, 1) for x in pair.values()):
            raise ValueError("Expected two integer binary grades per prompt")


def nearest_rank(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def summarize(selection, rows, grades, calls, weights):
    counts = {task: {"rows": 0, "correct": 0, "alternate_calls": 0} for task in weights}
    latencies, tokens = [], 0
    for row in rows:
        key = row["prompt_id"]
        role = selection[key]
        group = counts[row["task"]]
        group["rows"] += 1
        group["correct"] += grades[key][role]
        group["alternate_calls"] += role == "alternate"
        tokens += calls[key][role]["tokens"]
        latencies.append(calls[key][role]["latency_ms"])
    accuracy = sum(weights[task] * counts[task]["correct"] / counts[task]["rows"] for task in weights)
    return {
        "weighted_accuracy_pct": 100 * accuracy,
        "correct": sum(group["correct"] for group in counts.values()),
        "alternate_calls": sum(group["alternate_calls"] for group in counts.values()),
        "selected_tokens": tokens,
        "selected_endpoint_latency_ms": {
            "p50": nearest_rank(latencies, Fraction(1, 2)),
            "p95": nearest_rank(latencies, Fraction(95, 100)),
        },
        "per_task": counts,
    }


def pairs_for(selection, baseline, rows, grades, weights):
    differences = {task: [] for task in weights}
    for row in rows:
        key = row["prompt_id"]
        delta = grades[key][selection[key]] - grades[key][baseline[key]]
        differences[row["task"]].append(delta)
    wins = sum(group.count(1) for group in differences.values())
    losses = sum(group.count(-1) for group in differences.values())
    disagree = wins + losses
    exact_mcnemar = min(
        1.0,
        (2 * sum(math.comb(disagree, k) for k in range(min(wins, losses) + 1))) / (2 ** disagree),
    )
    rng = np.random.default_rng(SEED)
    bootstrap = np.zeros(BOOTSTRAP_DRAWS)
    gain = 0.0
    for task in sorted(weights):
        delta = np.asarray(differences[task])
        gain += weights[task] * float(delta.mean())
        indices = rng.integers(len(delta), size=(BOOTSTRAP_DRAWS, len(delta)))
        bootstrap += weights[task] * delta[indices].mean(axis=1)
    return {
        "weighted_gain_pp": 100 * gain,
        "wins": wins,
        "losses": losses,
        "ties": len(rows) - disagree,
        "mcnemar_exact_two_sided_p": exact_mcnemar,
        "task_stratified_paired_bootstrap_central_95_pp": np.quantile(
            100 * bootstrap, (0.025, 0.975)
        ).tolist(),
    }


def expected_random(rows, grades, calls, weights, quota, task_quotas=None):
    groups = {task: [row["prompt_id"] for row in rows if row["task"] == task] for task in weights}
    correct, tokens = Fraction(0), Fraction(0)
    weighted = 0.0
    for task, keys in groups.items():
        p = Fraction(quota, len(rows)) if task_quotas is None else Fraction(task_quotas[task], len(keys))
        expected_correct = sum(
            (1 - p) * grades[key]["reference"] + p * grades[key]["alternate"] for key in keys
        )
        correct += expected_correct
        weighted += weights[task] * float(expected_correct / len(keys))
        tokens += sum(
            (1 - p) * calls[key]["reference"]["tokens"] + p * calls[key]["alternate"]["tokens"]
            for key in keys
        )
    return {
        "expected_correct": float(correct),
        "expected_weighted_accuracy_pct": 100 * weighted,
        "expected_selected_tokens": float(tokens),
        "expected_correct_exact_fraction": str(correct),
        "expected_selected_tokens_exact_fraction": str(tokens),
    }


def random_latency(calls, quota):
    """Get the exact latency order-statistic distributions under a uniform global quota."""
    keys = list(calls)
    n = len(keys)
    denominator = math.comb(n, quota)
    choose = [[math.comb(m, k) for k in range(m + 1)] for m in range(n + 1)]
    latency_events = sorted(
        (calls[key][role]["latency_ms"], key, role) for key in keys for role in ROLES
    )
    observed = {key: set() for key in keys}
    alt_only = ref_only = both = 0
    ranks = {"p50": math.ceil(n * Fraction(1, 2)), "p95": math.ceil(n * Fraction(95, 100))}
    previous = dict.fromkeys(ranks, 0)
    expected = dict.fromkeys(ranks, 0.0)
    quantiles = {name: {} for name in ranks}
    cuts = {
        "assignment_p2_5": Fraction(1, 40),
        "assignment_median": Fraction(1, 2),
        "assignment_p97_5": Fraction(39, 40),
    }

    for value, events in groupby(latency_events, key=lambda entry: entry[0]):
        for _, key, role in events:
            state = observed[key]
            if state:
                if role == "reference":
                    alt_only -= 1
                else:
                    ref_only -= 1
                both += 1
            elif role == "alternate":
                alt_only += 1
            else:
                ref_only += 1
            state.add(role)

        remaining = n - alt_only - ref_only
        selected_counts = [0] * (n + 1)
        for x in range(max(0, quota - ref_only - remaining), min(alt_only, quota) + 1):
            for y in range(max(0, quota - x - remaining), min(ref_only, quota - x) + 1):
                selected_le_threshold = both + x + ref_only - y
                selected_counts[selected_le_threshold] += (
                    choose[alt_only][x] * choose[ref_only][y] * choose[remaining][quota - x - y]
                )
        for name, rank in ranks.items():
            cumulative = sum(selected_counts[rank:])
            expected[name] += value * ((cumulative - previous[name]) / denominator)
            previous[name] = cumulative
            for label, cut in cuts.items():
                if cumulative * cut.denominator >= denominator * cut.numerator:
                    quantiles[name].setdefault(label, value)

    if any(count != denominator for count in previous.values()):
        raise AssertionError("Exact latency distribution did not reach probability one")
    return {name: {"expected_ms": expected[name], **quantiles[name]} for name in ranks}


def select_quota(scores, quota):
    alternate = set(sorted(scores, key=lambda key: (scores[key], key))[:quota])
    return {key: ("alternate" if key in alternate else "reference") for key in scores}


def role_gain(key, grades):
    return grades[key]["alternate"] - grades[key]["reference"]


def token_delta(key, calls):
    return calls[key]["alternate"]["tokens"] - calls[key]["reference"]["tokens"]


def weighted_oracle(rows, grades, calls, weights, quota=None):
    counts = {task: sum(row["task"] == task for row in rows) for task in weights}
    values = {
        row["prompt_id"]: (
            -Fraction(str(weights[row["task"]])) * role_gain(row["prompt_id"], grades) / counts[row["task"]],
            token_delta(row["prompt_id"], calls),
        )
        for row in rows
    }
    if quota is not None:
        return select_quota(values, quota)
    return {key: ("alternate" if score < (0, 0) else "reference") for key, score in values.items()}


def correlations(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def policy_diagnostics(rows, rankers, quota):
    scores = {arm: [row[arm + "_score"] for row in rows] for arm in POLICIES}
    tasks = [row["task"] for row in rows]
    arithmetic = [int(task == "multistep_arithmetic") for task in tasks]
    lengths = [len(row["prompt"]) for row in rows]
    result = {"score_vectors_equal": scores["incumbent"] == scores["candidate"], "per_task": {}, "pooled": {}}
    for task, artifact in rankers.items():
        a, b = (artifact["rankers"][arm] for arm in POLICIES)
        positions = [i for i, observed in enumerate(tasks) if observed == task]
        result["per_task"][task] = {
            "coefficient_count": len(a["coefficients"]),
            "coefficients_equal": a["coefficients"] == b["coefficients"],
            "intercepts_equal": a["intercept"] == b["intercept"],
            "unique_scores": {arm: len({scores[arm][i] for i in positions}) for arm in POLICIES},
            "score_length_spearman": {
                arm: correlations([scores[arm][i] for i in positions], [lengths[i] for i in positions])
                for arm in POLICIES
            },
        }
    for arm in POLICIES:
        ordered = sorted(scores[arm])
        result["pooled"][arm] = {
            "score_length_spearman": correlations(scores[arm], lengths),
            "score_arithmetic_task_indicator_spearman": correlations(scores[arm], arithmetic),
            "score_tied_at_quota_boundary": ordered[quota - 1] == ordered[quota],
        }
    return result


def development_labels(rows, grades):
    result = {}
    for task in sorted({row["task"] for row in rows}):
        counts = dict(both_wrong=0, both_correct=0, reference_only=0, alternate_only=0)
        for row in rows:
            if row["task"] != task:
                continue
            grade = grades[row["prompt_id"]]
            state = (grade["reference"], grade["alternate"])
            label = {(0, 0): "both_wrong", (1, 1): "both_correct", (1, 0): "reference_only",
                     (0, 1): "alternate_only"}[state]
            counts[label] += 1
        result[task] = counts
    return result


def token_penalty_policy(development, dev_calls, rows, quota):
    """Fit token-delta models using development receipts and input length only."""
    models = {}
    for task in sorted({row["task"] for row in development}):
        group = [row for row in development if row["task"] == task]
        lengths = np.array([len(row["prompt"]) for row in group], dtype=float)
        deltas = np.array([token_delta(row["prompt_id"], dev_calls) for row in group], dtype=float)
        centered = lengths - lengths.mean()
        denominator = float(centered @ centered)
        models[task] = {
            "center_chars": float(lengths.mean()),
            "mean_alternate_minus_reference_tokens": float(deltas.mean()),
            "slope_tokens_per_char": float(centered @ (deltas - deltas.mean())) / denominator if denominator else 0.0,
        }
    adjusted = {}
    for row in rows:
        model = models[row["task"]]
        predicted = model["mean_alternate_minus_reference_tokens"] + model["slope_tokens_per_char"] * (
            len(row["prompt"]) - model["center_chars"]
        )
        adjusted[row["prompt_id"]] = row["candidate_score"] + TOKEN_PENALTY * predicted / 1000
    return select_quota(adjusted, quota), models


def replay(folder):
    lock_path = folder / "frozen/lock.json"
    registration = read_json(folder / "evaluation-registration.json")
    if endpoint.file_digest(lock_path) != registration["lock_sha256"]:
        raise ValueError("Frozen lock digest mismatch")
    lock = read_json(lock_path)
    manifest = folder / "evaluation-manifest.csv"
    if endpoint.file_digest(manifest) != lock["manifest_sha256"]:
        raise ValueError("Frozen evaluation manifest digest mismatch")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 160 or len({row["prompt_id"] for row in rows}) != 160:
        raise ValueError("Expected 160 unique evaluation prompts")
    weights = {task: spec["weight"] for task, spec in lock["plan"]["tasks"].items()}
    if set(weights) != {row["task"] for row in rows} or any(
        sum(row["task"] == task for row in rows) != 80 for task in weights
    ):
        raise ValueError("Expected two task strata with 80 prompts each")
    keys = {row["prompt_id"] for row in rows}
    quota = lock["alternate_calls"]
    if quota != 80:
        raise ValueError("Expected the registered global 80-call alternate quota")
    for row in rows:
        for arm in POLICIES:
            field = arm + "_score"
            row[field] = float(row[field])
            if not math.isfinite(row[field]):
                raise ValueError("Frozen evaluation score must be finite")
    assignments = lock["assignments"]
    for arm in POLICIES:
        expected = select_quota({row["prompt_id"]: row[arm + "_score"] for row in rows}, quota)
        if assignments[arm] != expected:
            raise ValueError(f"Frozen assignments differ from recorded scores for {arm}")
    rankers = read_json(folder / "rankers.json")
    if endpoint.file_digest(folder / "rankers.json") != lock["artifacts"]["rankers"]["sha256"]:
        raise ValueError("Frozen ranker artifact digest mismatch")

    development = trial.load_cohort()["development"]
    dev_grades = read_json(folder / "development-grades.json")
    validate_grades(dev_grades, [row["prompt_id"] for row in development])
    for task, artifact in rankers.items():
        if set(artifact["development_prompt_ids"]) != {
            row["prompt_id"] for row in development if row["task"] == task
        }:
            raise ValueError(f"Frozen ranker development IDs differ from the pinned cohort for {task}")
    dev_calls = outcomes(folder, development, "development")
    redesigned, regression = token_penalty_policy(development, dev_calls, rows, quota)

    grades = read_json(folder / "evaluation-paired-grades.json")
    validate_grades(grades, keys)
    calls = outcomes(folder, rows, "evaluation")
    development_gains = ranking.development_task_gains(development, dev_grades)
    ranking_result = ranking.quota_comparison(
        rows, grades, weights, assignments, development_gains,
        ranking.routellm_scores(development, dev_grades, rows),
    )
    selections = {
        "always_reference": dict.fromkeys(keys, "reference"),
        **assignments,
        "quota_accuracy_oracle": weighted_oracle(rows, grades, calls, weights, quota),
        "unrestricted_accuracy_oracle": weighted_oracle(rows, grades, calls, weights),
        "development_token_penalty": redesigned,
    }
    results = {name: summarize(selection, rows, grades, calls, weights) for name, selection in selections.items()}
    matched_quotas = {task: group["alternate_calls"] for task, group in results["incumbent"]["per_task"].items()}
    comparisons = {
        f"{name}_vs_always_reference": pairs_for(selection, selections["always_reference"], rows, grades, weights)
        for name, selection in selections.items() if name != "always_reference"
    }
    comparisons["candidate_vs_incumbent"] = pairs_for(
        selections["candidate"], selections["incumbent"], rows, grades, weights
    )
    return {
        "registered_lock_sha256": registration["lock_sha256"],
        "scope": (
            "Retrospective fixed-cohort analysis of saved paired outcomes. The oracles use evaluation "
            "outcomes. McNemar and the task-stratified paired bootstrap are conditional diagnostics. "
            "The bootstrap resamples prompt pairs within tasks with the recorded selections held fixed. "
            "Random latency ranges describe quota assignments for these measured endpoint latencies. "
            "Results do not establish performance across new batches."
        ),
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": SEED},
        "ranking_comparison": ranking.comparison_report([ranking_result], development_gains),
        "policies": results,
        "comparisons": comparisons,
        "uniform_exact_global_quota": {
            **expected_random(rows, grades, calls, weights, quota),
            "selected_endpoint_latency_order_statistics": random_latency(calls, quota),
        },
        "task_count_matched_random": {
            **expected_random(rows, grades, calls, weights, quota, matched_quotas),
            "alternate_calls_by_task": matched_quotas,
        },
        "development_label_counts": development_labels(development, dev_grades),
        "frozen_policy_diagnostics": policy_diagnostics(rows, rankers, quota),
        "development_token_penalty": {
            "fixed_penalty_risk_units_per_1000_tokens": TOKEN_PENALTY,
            "fit": "Separate per-task ordinary least squares on development prompt character length.",
            "task_models": regression,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=trial.OUTPUT, help="Directory containing the completed trial")
    args = parser.parse_args()
    print(json.dumps(replay(args.run), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
