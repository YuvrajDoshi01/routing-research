"""Simultaneous paired lower bounds for two frozen routing policies."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
from math import comb, isclose, isfinite
from numbers import Integral
from pathlib import Path

from scipy.stats import beta, hypergeom


def _binary(value):
    if isinstance(value, str) and value in {"0", "1"}:
        return int(value)
    if isinstance(value, Integral) and value in {0, 1}:
        return int(value)
    raise ValueError(f"Expected a binary correctness flag, got {value!r}")


def _counts(records):
    counts, identifiers, id_presence = {}, set(), set()
    for record in records:
        task = record.get("task")
        if not isinstance(task, str) or not task or task.strip() != task:
            raise ValueError("Each record must have a nonempty, canonical task")
        have_id = "prompt_id" in record
        id_presence.add(have_id)
        if have_id:
            key = record["prompt_id"]
            if not isinstance(key, str) or not key or key.strip() != key or key in identifiers:
                raise ValueError("Present prompt IDs must be nonempty, canonical and unique")
            identifiers.add(key)
        candidate = _binary(record.get("candidate_correct"))
        incumbent = _binary(record.get("incumbent_correct"))
        result = counts.setdefault(task, Counter())
        result["audited"] += 1
        result["wins"] += candidate > incumbent
        result["losses"] += candidate < incumbent
    if len(id_presence) > 1:
        raise ValueError("Supply prompt IDs on every row or omit them on every row")
    return counts


def _validate(tasks, margin_pp, alpha, weights):
    if not tasks:
        raise ValueError("At least one task is required")
    if not isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    if not isfinite(margin_pp) or not 0 <= margin_pp <= 100:
        raise ValueError("margin_pp must be between 0 and 100")
    if weights is None:
        return {k: 1 / len(tasks) for k in tasks}
    if set(weights) != set(tasks):
        raise ValueError("Weights must list exactly all tasks in the target cohort")
    if any(not isfinite(v) or v <= 0 for v in weights.values()):
        raise ValueError("Every task weight must be finite and positive")
    if not isclose(sum(weights.values()), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Task weights must sum to one")
    return dict(weights)


def _result(group, weights, alpha, margin_pp, mode, scope):
    lower = sum(weights[k] * row["lower_pp"] for k, row in group.items())
    estimate = None
    if all(row["gain_pp"] is not None for row in group.values()):
        estimate = sum(weights[k] * row["gain_pp"] for k, row in group.items())
    noninferior = all(row["lower_pp"] >= -margin_pp for row in group.values())
    return dict(
        method=mode, scope=scope, family_alpha=alpha, margin_pp=margin_pp,
        task_weights=weights, task_results=group, pooled_gain_pp=estimate,
        pooled_lower_pp=lower, pooled_superior=lower > 0,
        all_tasks_noninferior=noninferior, approve=lower > 0 and noninferior,
    )


def analyze(records, *, margin_pp, alpha=0.05, weights=None):
    """IID-only lower bounds for paired correctness gains in percentage points."""
    counts = _counts(records)
    weights = _validate(counts, margin_pp, alpha, weights)
    tail = alpha / (2 * len(counts))
    out = {}
    for task, count in counts.items():
        n, w, l = (count[k] for k in ("audited", "wins", "losses"))
        win_lower = float(beta.ppf(tail, w, n - w + 1)) if w else 0.0
        loss_upper = float(beta.isf(tail, l + 1, n - l)) if l < n else 1.0
        out[task] = dict(
            audited=n, wins=w, losses=l, gain_pp=100 * (w - l) / n,
            win_probability_lower=win_lower, loss_probability_upper=loss_upper,
            lower_pp=100 * (win_lower - loss_upper),
        )
    return _result(
        out, weights, alpha, margin_pp, "paired_binomial_cp",
        "Requires IID pairs within task under a frozen per-prompt decision rule. "
        "Exact batch quota coupling requires finite-archive or block-level inference.",
    )


def _tail_above(x, population, successes, draws, tail, *, upper):
    """Compare the exact tail near a floating-point threshold."""
    value = (hypergeom.sf(x - 1, population, successes, draws) if upper
             else hypergeom.cdf(x, population, successes, draws))
    if abs(value - float(tail)) > 1e-12:
        return value > float(tail)
    lo, hi = max(0, draws - population + successes), min(draws, successes)
    lo, hi = (max(x, lo), hi) if upper else (lo, min(x, hi))
    numerator = sum(
        comb(successes, i) * comb(population - successes, draws - i)
        for i in range(lo, hi + 1)
    )
    return numerator * tail.denominator > comb(population, draws) * tail.numerator


def hypergeom_count_bounds(x, population, draws, tail):
    """Invert exact one-sided hypergeometric tails for a population count."""
    if not 0 <= x <= draws <= population or not 0 < tail < 1:
        raise ValueError("Invalid hypergeometric arguments")
    if not isinstance(tail, Fraction):
        tail = Fraction(str(tail))
    if draws == 0:
        return 0, population
    if draws == population:
        return x, x
    lo, hi = x, population - draws + x
    while lo < hi:
        mid = (lo + hi) // 2
        if _tail_above(x, population, mid, draws, tail, upper=True):
            hi = mid
        else:
            lo = mid + 1
    lower = lo
    lo, hi = x, population - draws + x
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _tail_above(x, population, mid, draws, tail, upper=False):
            lo = mid
        else:
            hi = mid - 1
    return lower, lo


def analyze_finite(records, *, populations, margin_pp, alpha=0.05, weights=None):
    """Audit a fixed cohort using uniform samples from assignment disagreements.

    Each task specifies total and disagreements and optionally the audited
    count. Agreement rows must reuse the same answer under both policies.
    The caller must verify the audit draw and membership against the frozen
    cohort. Selecting audit rows by outcomes voids these bounds.
    """
    counts = _counts(records)
    weights = _validate(populations, margin_pp, alpha, weights)
    if set(counts) - set(populations):
        raise ValueError("Audit rows contain a task outside the frozen populations")
    tail = Fraction(str(alpha)) / (2 * len(populations))
    out = {}
    for task, spec in populations.items():
        if not isinstance(task, str) or not task or task.strip() != task:
            raise ValueError("Each task must have a nonempty, canonical label")
        total, disagree = spec.get("total"), spec.get("disagreements")
        if any(type(v) is not int for v in (total, disagree)) or not 0 <= disagree <= total or not total:
            raise ValueError("Each task needs positive total and 0 <= disagreements <= total")
        count = counts.get(task, Counter())
        n, w, l = (count[k] for k in ("audited", "wins", "losses"))
        if n > disagree:
            raise ValueError("Audited counts exceed disagreement population")
        if "audited" in spec and (type(spec["audited"]) is not int or n != spec["audited"]):
            raise ValueError("Audited count differs from the frozen audit plan")
        win_lower = hypergeom_count_bounds(w, disagree, n, tail)[0]
        loss_upper = hypergeom_count_bounds(l, disagree, n, tail)[1]
        estimate = 100 * disagree * (w - l) / (n * total) if n else (
            0.0 if disagree == 0 else None
        )
        out[task] = dict(
            total=total, disagreements=disagree, audited=n, wins=w, losses=l,
            gain_pp=estimate, win_count_lower=win_lower, loss_count_upper=loss_upper,
            lower_pp=100 * (win_lower - loss_upper) / total,
        )
    return _result(
        out, weights, alpha, margin_pp, "finite_disagreement_hypergeometric",
        "Uniform samples without replacement in fixed task disagreement strata. "
        "Routing assignments and potential outcomes are fixed. Coverage is over the audit "
        "draw for this cohort. The bound does not generalize to new traffic or generations.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcomes_csv", type=Path)
    parser.add_argument("--margin-pp", type=float, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--populations", type=Path, help="Frozen finite-population JSON")
    parser.add_argument("--weights", type=Path, help="Predeclared JSON task weights")
    args = parser.parse_args()
    weights = json.loads(args.weights.read_text()) if args.weights else None
    with args.outcomes_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"task", "candidate_correct", "incumbent_correct"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Outcomes CSV lacks the required columns")
        records = list(reader)
    kwargs = dict(margin_pp=args.margin_pp, alpha=args.alpha, weights=weights)
    if args.populations:
        result = analyze_finite(
            records, populations=json.loads(args.populations.read_text()), **kwargs
        )
    else:
        result = analyze(records, **kwargs)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
