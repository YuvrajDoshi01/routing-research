"""Plan a new fixed-quota study from already collected paired pilot outcomes."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.stats import spearmanr

from local_endpoint import file_digest
from split_audit import archived_cohort
from trial import indexed, read_rows


class PilotPair(NamedTuple):
    score: float
    prompt_id: str
    reference: int
    alternate: int

    @property
    def alternate_advantage(self):
        return self.alternate - self.reference


def pilot_groups(scores, grades, development, evaluation, score_column, score_direction="lower"):
    if score_direction not in ("higher", "lower"):
        raise ValueError("Score direction must be higher or lower")
    direction = -1 if score_direction == "higher" else 1
    splits = [indexed(rows) for rows in (scores, development, evaluation)]
    if sum(map(len, splits)) != len(set().union(*splits)):
        raise ValueError("Pilot, development and evaluation prompt IDs must be disjoint")
    if not all(splits):
        raise ValueError("Supply nonempty pilot, development and evaluation manifests")
    pilot = splits[0]
    if set(pilot) != set(grades):
        raise ValueError("Paired grades must contain exactly the pilot prompt IDs")
    groups = {}
    for key, row in pilot.items():
        grade = grades[key]
        if not isinstance(grade, dict) or set(grade) != {"reference", "alternate"} or any(
            type(value) is not int or value not in (0, 1) for value in grade.values()
        ):
            raise ValueError(f"Pilot prompt {key} must have two binary endpoint grades")
        score = float(row[score_column])
        task = row["task"]
        if not math.isfinite(score) or not task or task.strip() != task:
            raise ValueError(f"Pilot prompt {key} must have a finite score and canonical task")
        groups.setdefault(task, []).append(PilotPair(direction * score, key, grade["reference"], grade["alternate"]))
    return {task: sorted(group) for task, group in sorted(groups.items())}


def signal(group):
    n = len(group)
    scores = [pair.score for pair in group]
    margins = [-pair.alternate_advantage for pair in group]
    counts = dict.fromkeys(("reference_only", "alternate_only", "both_correct", "both_wrong"), 0)
    outcome_names = (("both_wrong", "alternate_only"), ("reference_only", "both_correct"))
    for pair in group:
        counts[outcome_names[pair.reference][pair.alternate]] += 1
    counts["tied"] = counts["both_correct"] + counts["both_wrong"]
    discordant = counts["reference_only"] + counts["alternate_only"]
    outcomes = {name: {"count": count, "share": count / n} for name, count in counts.items()}
    correlation = None
    reason = None
    if n < 20 or discordant < 5:
        reason = "fewer than 20 paired prompts or 5 endpoint disagreements"
    elif len(set(scores)) < 2 or len(set(margins)) < 2:
        reason = "constant score or correctness margin"
    else:
        correlation = float(spearmanr(scores, margins).statistic)
    return dict(pilot_n=n, discordant_pairs=discordant, discordance_rate=discordant / n,
                paired_outcomes=outcomes, spearman_rho=correlation,
                status="insufficient" if reason else "estimated", reason=reason)


def paired_effect(counts, n, quota, alternate_advantage):
    preceding = counts.cumsum(axis=-1) - counts
    selected = np.minimum(counts, np.maximum(quota - preceding, 0))
    return ((selected - quota / n * counts) * alternate_advantage).sum(axis=-1) / n


def percentile_interval(estimates, alpha, axis=None):
    return np.quantile(estimates, [alpha / 2, 1 - alpha / 2], axis=axis)


def pilot_gate(groups, signals, design, alpha, bootstrap, seed, min_gain_pp):
    pooled_draws, pooled_gain = np.zeros(bootstrap), 0.0
    pilot_quotas = {}
    for index, (task, group) in enumerate(groups.items()):
        n = len(group)
        cfg = design[task]
        quota = n * cfg["alternate_calls"] // cfg["n"]
        pilot_quotas[task] = quota
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, n, quota, 0]))
        draws = rng.multinomial(n, np.full(n, 1 / n), size=bootstrap)
        advantages = np.array([pair.alternate_advantage for pair in group])
        pooled_gain += float(paired_effect(np.ones(n, dtype=int), n, quota, advantages)) / len(groups)
        pooled_draws += paired_effect(draws, n, quota, advantages) / len(groups)
    gain_pp = 100 * pooled_gain
    aligned = [task for task, group in groups.items() if 0 < pilot_quotas[task] < len(group)
               and (signals[task]["spearman_rho"] or 0) > 0]
    return {
        "pilot_alternate_calls": pilot_quotas, "positively_aligned_tasks": aligned,
        "matched_pilot_gain_pp": gain_pp, "matched_pilot_interval_pp": (100 * percentile_interval(
            pooled_draws, alpha)).tolist(),
        "passes": all(signal["status"] == "estimated" for signal in signals.values())
        and bool(aligned) and gain_pp >= min_gain_pp,
    }


def simulate_design(groups, design, alpha, draws, bootstrap, seed, target_effect_pp):
    pooled, resampled = np.zeros(draws), np.zeros((draws, bootstrap))
    for index, (task, group) in enumerate(groups.items()):
        n, quota = design[task]["n"], design[task]["alternate_calls"]
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, n, quota, 1]))
        advantages = np.array([pair.alternate_advantage for pair in group])
        # Multiplicities rerank the resampled pairs in score and prompt-ID order.
        sampled = rng.multinomial(n, np.full(len(group), 1 / len(group)), size=draws)
        pooled += paired_effect(sampled, n, quota, advantages) / len(groups)
        for replicate, sample in enumerate(sampled):
            boot = rng.multinomial(n, sample / n, size=bootstrap)
            resampled[replicate] += paired_effect(boot, n, quota, advantages) / len(groups)

    lower, upper = 100 * percentile_interval(resampled, alpha, axis=1)
    mean_gain_pp = 100 * float(pooled.mean())
    power = float(np.mean(lower + (target_effect_pp - mean_gain_pp) > 0))
    return {
        "mean_simulated_gain_pp": mean_gain_pp,
        "median_simulated_half_width_pp": float(np.median((upper - lower) / 2)),
        "simulated_power_at_target": power,
    }


def sensitivity_analysis(groups, design, alpha, draws, bootstrap, seed, target_effect_pp, repeats):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    results = []
    for _ in range(repeats):
        resampled_groups = {task: [group[index] for index in sorted(rng.integers(len(group), size=len(group)))]
                            for task, group in groups.items()}
        simulation_seed = int(rng.integers(2**32))
        results.append(simulate_design(resampled_groups, design, alpha, draws, bootstrap,
                                       simulation_seed, target_effect_pp))
    return results


def plan_sizes(groups, designs, *, target_effect_pp=2.0, half_width_pp=1.5, min_power=0.80,
               alpha=0.05, draws=2000, bootstrap=400, seed=20261228, sensitivity_repeats=0):
    if not groups or not designs:
        raise ValueError("Supply at least one pilot task and one search design")
    if not (math.isfinite(target_effect_pp) and 0 < target_effect_pp <= 100
            and math.isfinite(half_width_pp) and 0 < half_width_pp <= 100
            and 0 < min_power <= 1 and 0 < alpha < 1):
        raise ValueError("Invalid superiority, precision, power or alpha target")
    if (any(type(value) is not int or value < 2 for value in (draws, bootstrap))
            or any(type(value) is not int or value < 0 for value in (seed, sensitivity_repeats))):
        raise ValueError("Require at least two draws and bootstrap replicates, and a nonnegative seed and repeat count")
    if any(not group for group in groups.values()):
        raise ValueError("Each pilot task must contain paired prompts")
    prompt_ids = [pair.prompt_id for group in groups.values() for pair in group]
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("Each pilot prompt ID must be unique across tasks")
    groups = {task: sorted(group) for task, group in sorted(groups.items())}
    for design in designs:
        if set(design) != set(groups):
            raise ValueError("Every design must specify every pilot task")
        for cell in design.values():
            n, quota = cell["n"], cell["alternate_calls"]
            if type(n) is not int or type(quota) is not int or not 0 < quota < n:
                raise ValueError("Each design needs integer n and an interior integer alternate quota")
    ordered = sorted(designs, key=lambda design: (
        sum(cell["n"] for cell in design.values()),
        tuple((design[task]["n"], design[task]["alternate_calls"]) for task in groups),
    ))
    signals = {task: signal(groups[task]) for task in groups}
    sufficient = all(value["status"] == "estimated" for value in signals.values())
    results = []
    for design in ordered:
        result = {"tasks": design, "total_n": sum(cell["n"] for cell in design.values()),
                  "pilot_gate": pilot_gate(groups, signals, design, alpha, bootstrap, seed, target_effect_pp)}
        if sufficient:
            simulated = simulate_design(groups, design, alpha, draws, bootstrap, seed, target_effect_pp)
            result.update(simulated, meets_targets=simulated["median_simulated_half_width_pp"] <= half_width_pp
                          and simulated["simulated_power_at_target"] >= min_power)
        results.append(result)

    winner = next((result for result in results if result.get("meets_targets")), None)
    eligible = next((result for result in results if result.get("meets_targets") and result["pilot_gate"]["passes"]),
                    None)
    status = "eligible" if eligible else "pilot_gate_failed" if winner else (
        "no_design_met_targets" if sufficient else "insufficient_pilot"
    )
    sensitivity = None
    if sufficient and sensitivity_repeats:
        design = (eligible or winner or results[-1])["tasks"]
        sensitivity = {"tasks": design, "repeats": sensitivity_analysis(
            groups, design, alpha, draws, bootstrap, seed, target_effect_pp, sensitivity_repeats)}
    return {
        "status": status, "score_orientation": "Spearman rho correlates the score in routing order "
        "(raw for lower, negated for higher) with reference minus alternate correctness. "
        "Positive rho means scores that favor the alternate tend to identify prompts "
        "where the alternate is more often correct than the reference.",
        "task_signal": signals, "candidates": results, "smallest_candidate_meeting_sizing_targets": winner,
        "smallest_candidate_passing_all_gates": eligible, "pilot_resampling_sensitivity": sensitivity,
        "planning_assumptions": {
            "method": "Simulate evaluation by resampling complete paired prompts within tasks. "
            "Within each simulated evaluation, resample paired prompts again for a percentile interval. "
            "Rerank the sampled prompts and apply exact integer task quotas in both stages. "
            "Pool with equal task weights. "
            "Estimate power by shifting each lower endpoint by the target effect minus the mean "
            "simulated effect and counting positive shifted endpoints.",
            "pilot_gate": "Round each proposed quota share down on the pilot. Require the matched "
            "pilot gain to reach the target effect and at least one positive within-task Spearman rho "
            "with a nontrivial pilot quota. Every task must have at least 20 paired prompts, "
            "at least 5 endpoint disagreements, and nonconstant scores and margins.",
            "paired_outcomes": "Shares use the number of unique paired prompts within each task. "
            "Both correct is a tied-best outcome and both wrong is a tie with neither endpoint correct. "
            "The observed pairs and their disagreement rates supply the empirical resampling "
            "distribution. Each unique prompt contributes one paired record.",
            "scope": "Candidates are limited to the supplied grid. Estimates condition on the fitted "
            "router and pilot distributions and do not guarantee achieved precision or power.",
            "target_effect_pp": target_effect_pp, "half_width_pp": half_width_pp,
            "min_power": min_power, "alpha": alpha, "draws": draws, "bootstrap": bootstrap, "seed": seed,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archived", choices=("bbeh", "arc"), help="Use the pinned local pilot and its cohort")
    source.add_argument("--pilot-scores", type=Path, help="CSV with prompt_id, task and the score column")
    parser.add_argument("--pilot-grades", type=Path, help="Paired pilot grades JSON, optionally wrapped with registered endpoint and grader identity")
    parser.add_argument("--development", type=Path, help="Development CSV with prompt_id")
    parser.add_argument("--evaluation", type=Path, help="Evaluation CSV with prompt_id")
    grid = parser.add_mutually_exclusive_group(required=True)
    grid.add_argument("--sizes", type=int, nargs="+", help="Candidate evaluation sizes per task")
    grid.add_argument("--designs", type=Path, help="JSON list of task maps with integer n and alternate_calls")
    parser.add_argument("--quota", type=Fraction, help="Common alternate fraction for --sizes, rounded down")
    parser.add_argument("--score-column", default="candidate_score")
    parser.add_argument("--score-direction", choices=("lower", "higher"), default="lower",
                        help="Which scores favor alternate routing (default lower)")
    parser.add_argument("--target-effect-pp", type=float, default=2.0, help="Planning effect in pp (default 2)")
    parser.add_argument("--half-width-pp", type=float, default=1.5, help="Largest CI half-width in pp (default 1.5)")
    parser.add_argument("--min-power", type=float, default=.80, help="Required planning power (default .80)")
    parser.add_argument("--alpha", type=float, default=.05, help="Two-sided CI error rate (default .05)")
    parser.add_argument("--draws", type=int, default=2000, help="Bootstrap replicates per design (default 2000)")
    parser.add_argument("--bootstrap", type=int, default=400,
                        help="Percentile bootstrap replicates per simulated evaluation (default 400)")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--sensitivity-repeats", type=int, default=0,
                        help="Repeat simulation on resampled pilot data for the selected or largest design")
    args = parser.parse_args()
    source_digests = None
    if args.archived:
        if any((args.pilot_grades, args.development, args.evaluation)):
            parser.error("Archived preset already pins grades and manifests")
        cohort, folder = archived_cohort(args.archived)
        tasks = {row["prompt_id"]: row["task"] for row in cohort["pilot"]}
        scores = json.loads((folder / "pilot-routing.json").read_text())["scores"]
        scores = [dict(row, task=tasks[row["prompt_id"]]) for row in scores]
        if {row["prompt_id"] for row in scores} != set(tasks):
            parser.error("Archived scores differ from the pinned pilot IDs")
        grades = json.loads((folder / "pilot-grades.json").read_text())
        development, evaluation = cohort["development"], cohort["evaluation"]
    else:
        if not all((args.pilot_grades, args.development, args.evaluation)):
            parser.error("Supply pilot grades plus development and evaluation manifests")
        manifest_paths = {"pilot": args.pilot_scores, "development": args.development, "evaluation": args.evaluation}
        source_digests = {name: file_digest(path) for name, path in manifest_paths.items()}
        scores, development, evaluation = map(read_rows, manifest_paths.values())
        if source_digests != {name: file_digest(path) for name, path in manifest_paths.items()}:
            parser.error("A source manifest changed while it was being read")
        grade_bytes = args.pilot_grades.read_bytes()
        grades = json.loads(grade_bytes)
        if isinstance(grades.get("manifest_sha256"), str):
            grades = grades["grades"]
        source_digests["pilot_grades"] = hashlib.sha256(grade_bytes).hexdigest()
    groups = pilot_groups(scores, grades, development, evaluation, args.score_column, args.score_direction)
    if args.sizes:
        if args.quota is None or not 0 < args.quota < 1:
            parser.error("--sizes requires --quota strictly between 0 and 1")
        designs = [{task: {"n": n, "alternate_calls": math.floor(n * args.quota)}
                    for task in groups} for n in sorted(set(args.sizes))]
    else:
        if args.quota is not None:
            parser.error("--designs already supplies integer alternate quotas")
        designs = json.loads(args.designs.read_text())
    report = plan_sizes(groups, designs, target_effect_pp=args.target_effect_pp, half_width_pp=args.half_width_pp,
                        min_power=args.min_power, alpha=args.alpha, draws=args.draws, bootstrap=args.bootstrap,
                        seed=args.seed, sensitivity_repeats=args.sensitivity_repeats)
    report.update(score_column=args.score_column, score_direction=args.score_direction)
    if source_digests is not None:
        report["pilot_inputs_sha256"] = source_digests
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
