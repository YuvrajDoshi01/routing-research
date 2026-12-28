"""Fixed-cohort, quota-matched comparisons using saved paired correctness."""

import argparse
from fractions import Fraction
import json
from math import isclose, isfinite, sqrt
from pathlib import Path


ROLES = ("reference", "alternate")
ROUTELLM_METHOD = {
    "name": "RouteLLM similarity-weighted ranking adaptation",
    "paper": "https://arxiv.org/html/2406.18665v4#S4.SS2.SSS0.Px1",
    "implementation": "https://github.com/lm-sys/RouteLLM/blob/main/routellm/routers/routers.py",
    "description": (
        "Two-endpoint Bradley–Terry win probability fitted by weighted maximum likelihood on "
        "discordant development grade pairs within each task. Cosine similarities from local "
        "development-fitted character TF-IDF replace API embeddings. The published implementation's "
        "exponential weights use the largest similarity for the query. Equal grades supply no "
        "directional preference. A task with no discordant pairs receives a constant score."
    ),
}


def task_groups(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["task"], []).append(row["prompt_id"])
    return groups


def task_quotas(groups, selection):
    return {
        task: sum(selection[key] == "alternate" for key in keys)
        for task, keys in groups.items()
    }


def select_by_task(groups, quotas, scores):
    """Assign the lowest scores within each task, breaking ties by prompt ID."""
    selected = {
        key
        for task, keys in groups.items()
        for key in sorted(keys, key=lambda key: (scores[key], key))[:quotas[task]]
    }
    return {
        key: ("alternate" if key in selected else "reference")
        for keys in groups.values() for key in keys
    }


def gain(pair):
    return pair["alternate"] - pair["reference"]


def accuracy_fields(correct, accuracy, variance):
    return {
        "expected_correct": float(correct),
        "expected_correct_exact_fraction": str(correct),
        "accuracy": float(accuracy),
        "accuracy_exact_fraction": str(accuracy),
        "allocation_variance": float(variance),
        "allocation_variance_exact_fraction": str(variance),
        "allocation_sd": sqrt(variance),
    }


def uniform_summary(groups, grades, weights, quotas):
    """Compute exact moments over independent uniform subsets of fixed task sizes."""
    per_task = {}
    total_correct = accuracy = variance = Fraction(0)
    for task, keys in groups.items():
        n, k = len(keys), quotas[task]
        deltas = [gain(grades[key]) for key in keys]
        mean_delta = Fraction(sum(deltas), n)
        correct = sum(grades[key]["reference"] for key in keys) + k * mean_delta
        population_variance = Fraction(sum(delta ** 2 for delta in deltas), n) - mean_delta ** 2
        # Variance of the sampled sum under simple random sampling without replacement.
        task_variance = (
            Fraction(k * (n - k), n - 1) * population_variance / n ** 2 if n > 1 else Fraction(0)
        )
        weight = Fraction(str(weights[task]))
        total_correct += correct
        accuracy += weight * correct / n
        variance += weight ** 2 * task_variance
        per_task[task] = {
            "rows": n,
            "alternate_calls": k,
            **accuracy_fields(correct, correct / n, task_variance),
        }
    return {
        **accuracy_fields(total_correct, accuracy, variance),
        "alternate_calls_by_task": quotas,
        "per_task": per_task,
    }


def selection_summary(groups, grades, weights, selection):
    quotas = task_quotas(groups, selection)
    per_task = {}
    accuracy = Fraction(0)
    for task, keys in groups.items():
        correct = sum(grades[key][selection[key]] for key in keys)
        task_accuracy = Fraction(correct, len(keys))
        accuracy += Fraction(str(weights[task])) * task_accuracy
        per_task[task] = {
            "rows": len(keys),
            "correct": correct,
            "alternate_calls": quotas[task],
            "accuracy": float(task_accuracy),
        }
    return {
        "accuracy": float(accuracy),
        "accuracy_exact_fraction": str(accuracy),
        "correct": sum(row["correct"] for row in per_task.values()),
        "alternate_calls_by_task": quotas,
        "per_task": per_task,
    }


def matched_random(rows, grades, weights, selection):
    """Compare any validated frozen prompt-to-role selection with its random baseline.

    Pass manifest rows containing prompt_id and task, paired binary grades keyed by
    prompt ID, registered task weights, and one policy's lock assignment mapping.
    """
    groups = task_groups(rows)
    keys = {key for group in groups.values() for key in group}
    if (not keys or len(rows) != len(keys) or set(weights) != set(groups)
            or keys != set(grades) or keys != set(selection) or set(selection.values()) - set(ROLES)):
        raise ValueError("Rows, paired grades, weights, and frozen selection must agree")
    if any(set(pair) != set(ROLES) or any(type(grade) is not int or grade not in (0, 1)
                                        for grade in pair.values()) for pair in grades.values()):
        raise ValueError("Expected two integer binary grades per prompt")
    if (any(not isfinite(weight) or weight <= 0 for weight in weights.values())
            or not isclose(sum(weights.values()), 1.0, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Registered task weights must be positive and sum to one")
    return _matched_random(groups, grades, weights, selection)


def _matched_random(groups, grades, weights, selection):
    observed = selection_summary(groups, grades, weights, selection)
    random = uniform_summary(groups, grades, weights, observed["alternate_calls_by_task"])
    return {
        "selection": observed,
        "matched_random": random,
        "gain_over_matched_random_pp": float(
            100 * (Fraction(observed["accuracy_exact_fraction"]) - Fraction(random["accuracy_exact_fraction"]))
        ),
        "per_task_gain_over_matched_random_pp": {
            task: float(100 * (
                Fraction(row["correct"], row["rows"])
                - Fraction(random["per_task"][task]["accuracy_exact_fraction"])
            ))
            for task, row in observed["per_task"].items()
        },
    }


def development_task_gains(development, grades):
    return {
        task: Fraction(sum(gain(grades[key]) for key in keys), len(keys))
        for task, keys in task_groups(development).items()
    }


def task_only_quotas(groups, weights, development_gains, quota):
    """Maximize predicted weighted accuracy using task means and a global quota."""
    order = sorted(groups, key=lambda task: (
        -Fraction(str(weights[task])) * development_gains[task] / len(groups[task]), task
    ))
    quotas = {}
    for task in order:
        quotas[task] = min(len(groups[task]), quota)
        quota -= quotas[task]
    return quotas


def routellm_scores(development, grades, evaluation):
    """Return reference win scores using the local two-endpoint SW adaptation."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    scores = {}
    for task in task_groups(evaluation):
        train = [row for row in development if row["task"] == task]
        test = [row for row in evaluation if row["task"] == task]
        deltas = np.array([gain(grades[row["prompt_id"]]) for row in train])
        reference_wins, discordant = deltas < 0, deltas != 0
        if not discordant.any():
            scores.update(dict.fromkeys((row["prompt_id"] for row in test), 0.5))
            continue
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=50000)
        train_design = vectorizer.fit_transform([row["prompt"] for row in train])
        test_design = vectorizer.transform([row["prompt"] for row in test])
        # TF-IDF rows have unit norm when nonzero, so dot products are cosine similarities.
        similarities = (test_design @ train_design.T).toarray()
        maxima = similarities.max(axis=1, keepdims=True)
        scaled = np.divide(similarities, maxima, out=np.zeros_like(similarities), where=maxima > 0)
        weights = 10.0 ** (1 + scaled)
        # With two endpoints, the weighted BT fit is the weighted reference win fraction.
        totals = weights[:, discordant].sum(axis=1)
        probabilities = (weights[:, reference_wins].sum(axis=1) / totals).tolist()
        scores.update((row["prompt_id"], probability) for row, probability in zip(test, probabilities))
    return scores


def quota_comparison(rows, grades, weights, assignments, development_gains, sw_scores):
    """Reuse frozen selections and compare rankers at common task counts."""
    groups = task_groups(rows)
    frozen = {"signed": assignments["incumbent"], "gross": assignments["candidate"]}
    allocations = {name: task_quotas(groups, selection) for name, selection in frozen.items()}
    scores = {
        name: {row["prompt_id"]: row[field] for row in rows}
        for name, field in (("signed", "incumbent_score"), ("gross", "candidate_score"))
    }
    crossed = {
        allocation: {
            ranking: selection_summary(
                groups, grades, weights,
                frozen[ranking] if allocation == ranking else select_by_task(groups, quotas, ranking_scores),
            )
            for ranking, ranking_scores in scores.items()
        }
        for allocation, quotas in allocations.items()
    }
    historical = {
        name: _matched_random(groups, grades, weights, selection) for name, selection in frozen.items()
    }
    matched_quotas = allocations["signed"]
    quota = sum(matched_quotas.values())
    task_only = uniform_summary(
        groups, grades, weights, task_only_quotas(groups, weights, development_gains, quota)
    )
    matched = {
        "task_only": task_only,
        "matched_random": historical["signed"]["matched_random"],
        **crossed["signed"],
        "routellm": selection_summary(
            groups, grades, weights, select_by_task(groups, matched_quotas, sw_scores)
        ),
        "quota_oracle": selection_summary(
            groups, grades, weights,
            select_by_task(groups, matched_quotas, {key: -gain(pair) for key, pair in grades.items()}),
        ),
    }
    return {
        "points": [
            {"quota": quota, "quota_share": quota / len(rows), "policy": name, "accuracy": row["accuracy"]}
            for name, row in matched.items()
        ],
        "details": {
            "quota": quota,
            "matched_alternate_calls_by_task": matched_quotas,
            "comparison_policies": matched,
            "crossed_accuracy_by_quota_source_then_ranking": crossed,
            "frozen_policies_with_own_matched_random": historical,
        },
    }


def comparison_report(comparisons, development_gains):
    return {
        "scope": (
            "Retrospective comparisons on saved paired outcomes. Headline signed, gross, RouteLLM "
            "adaptation, random and hindsight oracle share the frozen signed router's task counts. "
            "Task-only uses the same total call count with its own development-derived task counts "
            "and uniform within-task assignment. Crossed cells preserve both original allocations "
            "and both fixed within-task orderings. Allocation variance measures rerandomizing this "
            "fixed batch independently within each task."
        ),
        "task_only_development_alternate_minus_reference_correctness_exact_fraction": {
            task: str(mean_gain) for task, mean_gain in development_gains.items()
        },
        "routellm_method": ROUTELLM_METHOD,
        "points": [point for report in comparisons for point in report["points"]],
        "details_by_quota": {str(report["details"]["quota"]): report["details"] for report in comparisons},
    }


def main():
    import local_endpoint
    import trial

    parser = argparse.ArgumentParser(description="Replay any saved frozen policy against matched random routing.")
    parser.add_argument("--lock", required=True, type=Path, help="Frozen lock JSON")
    parser.add_argument("--lock-sha256", required=True, help="Independently registered SHA-256 of the lock")
    parser.add_argument("--assignment", help="Policy key for a historical multi-policy lock")
    parser.add_argument("--manifest", required=True, type=Path, help="Frozen prompt manifest CSV")
    parser.add_argument("--grades", required=True, type=Path, help="Complete paired binary grades JSON")
    args = parser.parse_args()

    lock_bytes = args.lock.read_bytes()
    if local_endpoint.digest(lock_bytes) != args.lock_sha256:
        raise ValueError("Frozen lock SHA-256 differs from the registered digest")
    lock = json.loads(lock_bytes)
    manifest_digest = lock["manifest_sha256"]
    replication = isinstance(manifest_digest, dict)
    if replication:
        if lock.get("schema_version") != 1:
            raise ValueError("Unsupported replication lock schema")
        if args.assignment is not None:
            parser.error("The replication lock contains one policy. Omit --assignment.")
        manifest_digest = manifest_digest["evaluation"]
        tasks = lock["tasks"]
        selection = lock["assignments"]
        weights = dict.fromkeys(tasks, Fraction(1, len(tasks)))
    else:
        if args.assignment is None:
            parser.error("Pass --assignment for a historical multi-policy lock.")
        if args.assignment not in lock["assignments"]:
            parser.error(f"Unknown frozen assignment {args.assignment!r}")
        tasks = lock["plan"]["tasks"]
        selection = lock["assignments"][args.assignment]
        weights = {task: spec["weight"] for task, spec in tasks.items()}

    if local_endpoint.file_digest(args.manifest) != manifest_digest:
        raise ValueError("Frozen manifest digest mismatch")
    rows = trial.read_rows(args.manifest)
    trial.indexed(rows)
    if {task: len(keys) for task, keys in task_groups(rows).items()} != {
        task: spec["n"] for task, spec in tasks.items()
    }:
        raise ValueError("Manifest task counts differ from the frozen plan")
    grades = json.loads(args.grades.read_bytes())
    result = matched_random(rows, grades, weights, selection)
    quotas = result["selection"]["alternate_calls_by_task"]
    if replication:
        if quotas != {task: spec["alternate_calls"] for task, spec in tasks.items()}:
            raise ValueError("Selection's per-task alternate-call counts differ from the frozen quotas")
    elif sum(quotas.values()) != lock["alternate_calls"]:
        raise ValueError("Selection's alternate-call count differs from the frozen quota")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
