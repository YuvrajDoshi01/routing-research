"""Descriptive metrics for a fixed cohort of paired local endpoint calls."""

from collections import defaultdict
from math import ceil, isfinite

_ROLES = ("reference", "alternate")
_POLICIES = ("incumbent", "candidate")


def _keys(mapping, expected, label):
    if set(mapping) != set(expected):
        raise ValueError(f"{label} keys do not match expected keys")


def _measure(value, label, *, integer=False):
    if value is None:
        return None
    types = (int,) if integer else (int, float)
    if type(value) not in types or not isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative measurement or None")
    return value


def _latency(values):
    present = sorted(value for value in values if value is not None)

    def percentile(q):
        return present[ceil(q * len(present)) - 1] if present else None

    return {
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "measured_calls": len(present),
        "expected_calls": len(values),
        "percentile_method": "nearest rank, ceil(q * measured count)",
    }


def _total(values):
    present = [value for value in values if value is not None]
    return {
        "measured_total": sum(present) if present else None,
        "total": sum(present) if len(present) == len(values) else None,
        "measured_calls": len(present),
        "expected_calls": len(values),
    }


def _relative_savings(selected, reference):
    if selected is None or reference is None or reference <= 0:
        return None
    return (reference - selected) / reference


def _usage(call):
    prompt = call.get("prompt_tokens")
    completion = call.get("completion_tokens")
    if prompt is None or completion is None:
        return None
    return prompt + completion


def _resources(selected):
    failed = [call for call in selected if call["status"] == "failure"]
    latency = _latency([call.get("latency_ms") for call in selected])
    latency["measured_failed_calls"] = sum(
        call.get("latency_ms") is not None for call in failed
    )
    return {
        "calls": len(selected),
        "failures": len(failed),
        "endpoint_latency": latency,
        "tokens": _total([_usage(call) for call in selected]),
        "prompt_tokens": _total([call.get("prompt_tokens") for call in selected]),
        "completion_tokens": _total(
            [call.get("completion_tokens") for call in selected]
        ),
        "cost_micros": _total([call.get("cost_micros") for call in selected]),
    }


def _fixed(value):
    return {"point": value, "lower": value, "upper": value}


def summarize(calls, grades, assignments, tasks, *, routing_ms=None, alpha=0.05):
    """Summarize a complete paired cohort and each frozen policy replay."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if not tasks:
        raise ValueError("the fixed trial cohort must contain at least one prompt")
    _keys(calls, tasks, "calls")
    _keys(grades, tasks, "grades")
    _keys(assignments, _POLICIES, "assignments")
    choices = {"reference": dict.fromkeys(tasks, "reference"), **assignments}
    for policy, choices_for_policy in choices.items():
        _keys(choices_for_policy, tasks, f"{policy} assignments")
        if any(role not in _ROLES for role in choices_for_policy.values()):
            raise ValueError(f"{policy} contains an invalid endpoint role")

    grouped = defaultdict(list)
    for prompt_id, task in tasks.items():
        grouped[task].append(prompt_id)
        _keys(calls[prompt_id], _ROLES, f"{prompt_id} calls")
        _keys(grades[prompt_id], _ROLES, f"{prompt_id} grades")
        for role in _ROLES:
            label = f"{prompt_id}/{role}"
            call = calls[prompt_id][role]
            grade = grades[prompt_id][role]
            if call["status"] not in ("ok", "failure"):
                raise ValueError(f"{label} has an invalid call status")
            if type(grade) is not int or grade not in (0, 1):
                raise ValueError(f"{label} grade must be integer zero or one")
            if call["status"] == "failure" and grade:
                raise ValueError(f"{label} failed call cannot receive a passing grade")
            _measure(call.get("latency_ms"), f"{label} latency_ms")
            for field in ("prompt_tokens", "completion_tokens", "cost_micros"):
                _measure(call.get(field), f"{label} {field}", integer=True)

    if routing_ms is not None:
        _keys(routing_ms, tasks, "routing time")
        for prompt_id, value in routing_ms.items():
            _measure(value, f"{prompt_id} routing time")

    def grade_for(policy, prompt_id):
        return grades[prompt_id][choices[policy][prompt_id]]

    def scope(prompt_ids, task_groups):
        def rate(policy):
            return sum(
                sum(grade_for(policy, prompt_id) for prompt_id in group) / len(group)
                for group in task_groups
            ) / len(task_groups)

        def paired(policy, comparator):
            grade_pairs = [
                (grade_for(comparator, prompt_id), grade_for(policy, prompt_id))
                for prompt_id in prompt_ids
            ]
            return {
                "losses": grade_pairs.count((1, 0)),
                "rescues": grade_pairs.count((0, 1)),
                "accuracy_contrast": _fixed(rate(policy) - rate(comparator)),
            }

        results = {}
        for policy, endpoints in choices.items():
            selected = [calls[prompt_id][endpoints[prompt_id]] for prompt_id in prompt_ids]
            results[policy] = {
                "successes": sum(grade_for(policy, prompt_id) for prompt_id in prompt_ids),
                "accuracy": rate(policy),
                "vs_reference": paired(policy, "reference"),
                **_resources(selected),
            }

        reference = results["reference"]
        for row in results.values():
            baseline = reference["accuracy"]
            row["retention_vs_reference"] = (
                _fixed(row["accuracy"] / baseline) if baseline > 0 else None
            )
            for field, savings in (
                ("tokens", "token_savings_vs_reference"),
                ("cost_micros", "cost_savings_vs_reference"),
            ):
                row[savings] = _relative_savings(
                    row[field]["total"], reference[field]["total"]
                )

        return {
            "prompts": len(prompt_ids),
            **results,
            "candidate_vs_incumbent": paired("candidate", "incumbent"),
            "actual_paired_calls": _resources(
                [calls[prompt_id][role] for prompt_id in prompt_ids for role in _ROLES]
            ),
            "routing_score_latency": (
                _latency([routing_ms[prompt_id] for prompt_id in prompt_ids])
                if routing_ms is not None
                else None
            ),
        }

    return {
        "scope": "Exact descriptive bounds for this fixed cohort only. "
        "No sampling uncertainty or generalization is estimated.",
        "accuracy_weighting": "Equal task weight, with equal prompt weight within task",
        "resource_accounting": "Policy rows replay one endpoint call per prompt. "
        "Actual paired calls include both endpoints for every prompt.",
        "overall": scope(list(tasks), list(grouped.values())),
        "by_task": {
            task: scope(prompt_ids, [prompt_ids])
            for task, prompt_ids in grouped.items()
        },
    }
