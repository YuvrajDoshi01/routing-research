"""Audit split manifests and freeze a new learned-router versus uniform-routing design."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import io
import itertools
import json
import math
from pathlib import Path
import re

from local_endpoint import encode, file_digest, save_once
from routing_comparison import (
    HEADLINE_RULES, HEADLINE_SCHEMA_VERSION, HEADLINE_SCORE_COLUMNS, HEADLINE_TOOLCHAIN, ROUTELLM_METHOD,
    development_rank_scores, development_task_gains, grade_identity, identified_grades, select_by_task,
    task_groups, task_only_quotas,
)
from trial import canonicalize, digest, indexed

DEFAULT_THRESHOLD = 0.90
METHOD = "NFKC, casefold and collapse whitespace; Jaccard similarity of character trigram sets"
SHA256 = re.compile(r"[0-9a-f]{64}")


def archived_cohort(name):
    if name == "bbeh":
        import local_trial

        return local_trial.load_cohort(), local_trial.OUTPUT
    if name == "arc":
        import arc_trial

        cohort, _, _ = arc_trial.load_cohort()
        return cohort, arc_trial.OUTPUT
    raise ValueError(f"Unknown archived cohort: {name}")


def trigrams(text):
    return {text[index:index + 3] for index in range(len(text) - 2)} or {text}


def audit_splits(splits, *, threshold=DEFAULT_THRESHOLD, text_column="prompt"):
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Near-duplicate threshold must be greater than zero and at most one")
    if len(splits) < 2 or any(not rows for rows in splits.values()):
        raise ValueError("At least two nonempty split manifests are required")
    by_id = defaultdict(list)
    by_text = defaultdict(list)
    for name, rows in sorted(splits.items()):
        if not name or name != name.strip():
            raise ValueError("Split names must be nonempty and canonical")
        for key, row in sorted(indexed(rows).items()):
            reference = {"split": name, "prompt_id": key}
            text = canonicalize(row[text_column])
            if not text:
                raise ValueError(f"Missing prompt text in {name}/{key}")
            by_id[key].append(reference)
            by_text[text].append(reference)

    id_overlaps = [items for _, items in sorted(by_id.items()) if len(items) > 1]
    exact = [{"normalized_sha256": digest(text.encode()), "matches": items}
             for text, items in sorted(by_text.items()) if len(items) > 1]
    vocabularies = [(trigrams(text), items) for text, items in sorted(by_text.items())]
    near = []
    for (left, left_refs), (right, right_refs) in itertools.combinations(vocabularies, 2):
        if min(len(left), len(right)) / max(len(left), len(right)) < threshold:
            continue
        if all(a["split"] == b["split"] for a in left_refs for b in right_refs):
            continue
        overlap = len(left & right)
        similarity = overlap / (len(left) + len(right) - overlap)
        if similarity >= threshold:
            near.append({"left": left_refs, "right": right_refs, "similarity": similarity})
    return {
        "method": METHOD, "threshold": threshold, "text_column": text_column,
        "counts": {name: len(rows) for name, rows in sorted(splits.items())},
        "id_overlaps": id_overlaps, "exact_duplicates": exact, "near_duplicates": near,
    }



def parse_manifest(raw, name):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Expected distinct CSV headers in {name}")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Invalid number of CSV fields in {name}")
    return rows


def read_manifests(paths):
    splits, hashes = {}, {}
    for name, path in sorted(paths.items()):
        raw = Path(path).read_bytes()
        splits[name] = parse_manifest(raw, name)
        hashes[name] = digest(raw)
    return splits, hashes


def registered_task_counts(groups, tasks):
    if not tasks or set(groups) != set(tasks):
        raise ValueError("Evaluation tasks differ from the plan")
    sizes = {}
    for task, cfg in sorted(tasks.items()):
        n, quota = cfg["n"], cfg["alternate_calls"]
        if type(n) is not int or n != len(groups[task]) or type(quota) is not int or not 0 < quota < n:
            raise ValueError(f"Evaluation for {task} must match its integer n and interior quota")
        sizes[task] = {"n": n, "alternate_calls": quota}
    return sizes


def register_assignments(rows, tasks, score_column, score_direction):
    if score_direction not in ("higher", "lower"):
        raise ValueError("Score direction must be higher or lower")
    direction = -1 if score_direction == "higher" else 1
    grouped = defaultdict(list)
    for row in rows:
        score = float(row[score_column])
        if not math.isfinite(score):
            raise ValueError("Evaluation scores must be finite")
        grouped[row["task"]].append((direction * score, row["prompt_id"]))
    sizes = registered_task_counts(grouped, tasks)
    assignments = {}
    for task, cfg in sizes.items():
        quota = cfg["alternate_calls"]
        ordered = sorted(grouped[task])
        assignments.update({key: "alternate" if index < quota else "reference"
                            for index, (_, key) in enumerate(ordered)})
    return sizes, assignments


def checked_artifacts(plan_path, entries):
    if not {"ranker", "grader", "runner", "sampling"}.issubset(entries):
        raise ValueError("Pin ranker, grader, runner and sampling artifacts")
    folder = plan_path.resolve().parent
    for name, pin in sorted(entries.items()):
        relative = Path(pin["path"])
        path = (folder / relative).resolve()
        checksum = pin["sha256"]
        if (relative.is_absolute() or not path.is_relative_to(folder)
                or not isinstance(checksum, str) or not SHA256.fullmatch(checksum)
                or not path.is_file() or file_digest(path) != checksum):
            raise ValueError(f"Invalid or changed {name} artifact: {pin['path']}")
    return entries



def canonical_identifiers(values):
    if any(not isinstance(value, str) or not value or value.strip() != value for value in values):
        raise ValueError("Trial, grader, endpoint, score, task and design identifiers must be nonempty and canonical")


def split_summary(audit, counts):
    return {field: audit[field] for field in ("method", "threshold", "text_column", "counts", "near_duplicates")} | {
        "match_counts": counts
    }



def artifact_bytes(plan_path, artifacts, name):
    pin = artifacts[name]
    raw = (plan_path.resolve().parent / pin["path"]).read_bytes()
    if digest(raw) != pin["sha256"]:
        raise ValueError(f"Changed {name} artifact")
    return raw


def headline_inputs(plan_path, plan, paths, *, threshold, text_column, extra_artifacts=()):
    if type(plan.get("schema_version")) is not int or plan["schema_version"] != HEADLINE_SCHEMA_VERSION:
        raise ValueError("The fresh headline protocol requires schema_version 2")
    versions, endpoint_hashes = plan["endpoint_versions"], plan["endpoint_sha256"]
    if (set(versions) != {"reference", "alternate"} or len(set(versions.values())) != 2
            or set(endpoint_hashes) != set(versions) or len(set(endpoint_hashes.values())) != 2
            or any(not isinstance(value, str) or not SHA256.fullmatch(value) for value in endpoint_hashes.values())):
        raise ValueError("Pin distinct endpoint versions and SHA-256 digests for both roles")
    canonical_identifiers((plan["trial_id"], plan["grader_version"], *versions.values()))
    artifacts = checked_artifacts(plan_path, plan["artifacts"])
    required = {"development_grades", *extra_artifacts}
    if not required.issubset(artifacts):
        raise ValueError(f"Pin fresh headline artifacts: {sorted(required - artifacts.keys())}")
    if text_column != "prompt":
        raise ValueError("Fresh headline manifests use the prompt text column")
    splits, manifest_hashes = read_manifests(paths)
    for name, rows in splits.items():
        fields = set(rows[0]) if rows else set()
        required_columns = {"prompt_id", "task", "prompt"}
        if not required_columns.issubset(fields) or fields - required_columns - {"source_id"}:
            raise ValueError(f"{name} must be a prompt-only manifest with prompt_id, task, prompt and optional source_id")
        canonical_identifiers(row["task"] for row in rows)
    audit = audit_splits(splits, threshold=threshold, text_column=text_column)
    counts = {field: len(audit[field]) for field in ("id_overlaps", "exact_duplicates", "near_duplicates")}
    if counts["id_overlaps"] or counts["exact_duplicates"]:
        raise ValueError(f"Resolve duplicate IDs and exact prompt matches before freezing: {counts}")
    development = splits["development"]
    dev_tasks = set(task_groups(development))
    if any(set(task_groups(rows)) != dev_tasks for rows in splits.values()):
        raise ValueError("Fresh headline splits must contain the same tasks")
    dev_grades = identified_grades(
        development, json.loads(artifact_bytes(plan_path, artifacts, "development_grades")),
        grade_identity(plan, manifest_hashes["development"]),
    )
    return splits, manifest_hashes, audit, counts, dev_grades


def scored_pilot_csv(development, grades, pilot):
    scores = development_rank_scores(development, grades, pilot)
    result = io.StringIO(newline="")
    fields = [field for field in ("prompt_id", "task", "prompt", "source_id") if field in pilot[0]]
    writer = csv.DictWriter(result, fieldnames=[*fields, *HEADLINE_SCORE_COLUMNS.values()], lineterminator="\n")
    writer.writeheader()
    for row in pilot:
        writer.writerow(row | {column: scores[policy][row["prompt_id"]]
                               for policy, column in HEADLINE_SCORE_COLUMNS.items()})
    return result.getvalue().encode()


def registered_inference(cfg):
    if set(cfg) != {"seed", "repetitions", "alpha", "smallest_worthwhile_gain_pp"}:
        raise ValueError("Register the primary bootstrap seed, repetitions, alpha and smallest worthwhile gain")
    if (type(cfg["seed"]) is not int or cfg["seed"] < 0
            or type(cfg["repetitions"]) is not int or cfg["repetitions"] < 2):
        raise ValueError("Use a nonnegative bootstrap seed and at least two repetitions")
    alpha, minimum = cfg["alpha"], cfg["smallest_worthwhile_gain_pp"]
    if (type(alpha) not in (int, float) or type(minimum) not in (int, float)
            or not 0 < alpha < 1 or not 0 < minimum <= 100):
        raise ValueError("Register an alpha between zero and one and a positive worthwhile gain in percentage points")
    return cfg


def validate_pilot_report(plan_path, plan, splits, manifest_hashes, dev_grades, primary_tasks, inference):
    from pilot_sizing import pilot_groups, plan_sizes

    artifacts = plan["artifacts"]
    report = json.loads(artifact_bytes(plan_path, artifacts, "pilot_report"))
    pilot_grade_bytes = artifact_bytes(plan_path, artifacts, "pilot_grades")
    pilot_grades = identified_grades(
        splits["pilot"], json.loads(pilot_grade_bytes), grade_identity(plan, manifest_hashes["pilot"]),
    )
    pilot_scores = scored_pilot_csv(splits["development"], dev_grades, splits["pilot"])
    expected_hashes = manifest_hashes | {"pilot": digest(pilot_scores), "pilot_grades": digest(pilot_grade_bytes)}
    if (report.get("pilot_inputs_sha256") != expected_hashes
            or report.get("score_column") != HEADLINE_SCORE_COLUMNS["signed"] or report.get("score_direction") != "lower"):
        raise ValueError("Pilot sizing must use the frozen splits, development-fit signed scores and pinned paired grades")
    assumptions = report.get("planning_assumptions", {})
    if (assumptions.get("alpha") != inference["alpha"]
            or assumptions.get("target_effect_pp") != inference["smallest_worthwhile_gain_pp"]):
        raise ValueError("Pilot sizing alpha and target gain must match the registered primary inference")
    if report.get("status") != "eligible" or not any(
        candidate.get("tasks") == primary_tasks and candidate.get("meets_targets") is True
        and candidate.get("pilot_gate", {}).get("passes") is True for candidate in report.get("candidates", [])
    ):
        raise ValueError("The primary design must pass both the disjoint pilot signal gate and the sizing targets")
    groups = pilot_groups(
        parse_manifest(pilot_scores, "scored pilot"), pilot_grades, splits["development"], splits["evaluation"],
        HEADLINE_SCORE_COLUMNS["signed"], "lower",
    )
    config_fields = ("alpha", "target_effect_pp", "half_width_pp", "min_power", "draws", "bootstrap", "seed")
    replay = plan_sizes(groups, [primary_tasks], **{key: assumptions[key] for key in config_fields})
    if replay["status"] != "eligible":
        raise ValueError("Recomputed primary design must pass both the disjoint pilot signal gate and the sizing targets")


def build_headline_lock(plan_path, raw_plan, plan, paths, *, threshold, text_column):
    if set(paths) != {"development", "pilot", "evaluation"}:
        raise ValueError("Fresh headline freeze requires exactly the development, pilot and evaluation manifests")
    splits, manifest_hashes, audit, counts, dev_grades = headline_inputs(
        plan_path, plan, paths, threshold=threshold, text_column=text_column,
        extra_artifacts=("pilot_report", "pilot_grades"),
    )
    development, evaluation = splits["development"], splits["evaluation"]
    groups = task_groups(evaluation)
    weights = dict.fromkeys(groups, Fraction(1, len(groups)))
    gains = development_task_gains(development, dev_grades)
    design_specs = plan["designs"]
    canonical_identifiers(design_specs)
    primary_design = plan["primary_design"]
    if primary_design not in design_specs:
        raise ValueError("The preregistration must identify one primary design")
    inference = registered_inference(plan["primary_inference"])
    specs = {name: registered_task_counts(groups, tasks) for name, tasks in design_specs.items()}
    totals = {name: sum(cell["alternate_calls"] for cell in tasks.values()) for name, tasks in specs.items()}
    if len(set(totals.values())) != len(totals):
        raise ValueError("Register a distinct total alternate-call quota per design")
    validate_pilot_report(plan_path, plan, splits, manifest_hashes, dev_grades, specs[primary_design], inference)
    scores = development_rank_scores(development, dev_grades, evaluation)
    designs = {}
    for name, tasks in sorted(specs.items()):
        quotas = {task: cell["alternate_calls"] for task, cell in tasks.items()}
        designs[name] = {
            "tasks": tasks,
            "assignments": {policy: select_by_task(groups, quotas, policy_scores)
                            for policy, policy_scores in scores.items()},
            "task_only_quotas": task_only_quotas(groups, weights, gains, totals[name]),
        }
    return {
        "schema_version": HEADLINE_SCHEMA_VERSION, "trial_id": plan["trial_id"], "plan_sha256": digest(raw_plan),
        "toolchain_sha256": {name: file_digest(Path(__file__).with_name(name)) for name in HEADLINE_TOOLCHAIN},
        "manifest_sha256": manifest_hashes, "artifacts": plan["artifacts"],
        "split_audit": split_summary(audit, counts),
        "endpoint_versions": plan["endpoint_versions"], "endpoint_sha256": plan["endpoint_sha256"],
        "grader_version": plan["grader_version"],
        "comparison": "Signed ridge versus expected uniform random within task at the primary design.",
        "score_direction": "lower", "score_tie_break": "ascending prompt_id",
        "routellm_method": ROUTELLM_METHOD,
        "development_task_alternate_minus_reference_correctness_exact_fraction": {
            task: str(value) for task, value in gains.items()
        },
        "scores": scores, "baseline_rules": HEADLINE_RULES, "designs": designs,
        "primary_design": primary_design, "primary_inference": inference,
    }


def build_lock(plan_path, paths, *, threshold=DEFAULT_THRESHOLD, text_column="prompt"):
    if not {"development", "pilot", "evaluation"}.issubset(paths):
        raise ValueError("Freeze requires development, pilot and evaluation manifests")
    plan_path = Path(plan_path)
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    if plan.get("schema_version") == HEADLINE_SCHEMA_VERSION:
        return build_headline_lock(plan_path, raw_plan, plan, paths, threshold=threshold, text_column=text_column)
    if plan.get("schema_version", 1) != 1:
        raise ValueError("Unsupported preregistration schema version")
    versions = plan["endpoint_versions"]
    if set(versions) != {"reference", "alternate"} or versions["reference"] == versions["alternate"]:
        raise ValueError("Pin distinct reference and alternate endpoint versions")
    canonical_identifiers((plan["trial_id"], plan["grader_version"], *versions.values(), plan["score_column"]))
    artifacts = checked_artifacts(plan_path, plan["artifacts"])
    splits, manifest_hashes = read_manifests(paths)
    audit = audit_splits(splits, threshold=threshold, text_column=text_column)
    counts = {field: len(audit[field]) for field in ("id_overlaps", "exact_duplicates", "near_duplicates")}
    if counts["id_overlaps"] or counts["exact_duplicates"]:
        raise ValueError(f"Resolve duplicate IDs or exact prompt matches before freezing: {counts}")
    score_direction = plan.get("score_direction", "lower")
    tasks, assignments = register_assignments(splits["evaluation"], plan["tasks"], plan["score_column"],
                                              score_direction)
    return {
        "schema_version": 1, "trial_id": plan["trial_id"], "plan_sha256": digest(raw_plan),
        "toolchain_sha256": {name: file_digest(Path(__file__).with_name(name))
                             for name in ("split_audit.py", "trial.py")},
        "manifest_sha256": manifest_hashes, "artifacts": artifacts,
        "split_audit": split_summary(audit, counts),
        "endpoint_versions": versions, "grader_version": plan["grader_version"],
        "score_column": plan["score_column"], "score_direction": score_direction,
        "score_tie_break": "ascending prompt_id",
        "tasks": tasks, "assignments": assignments,
        "comparison": "One learned ranking versus expected uniform random routing within each task. "
                      "Both use the same registered integer alternate quotas.",
    }


def verify_lock(lock_path, expected_sha256, plan_path, paths):
    raw = Path(lock_path).read_bytes()
    if not SHA256.fullmatch(expected_sha256) or digest(raw) != expected_sha256:
        raise ValueError("Lock SHA-256 differs from the registered digest")
    lock = json.loads(raw)
    audit = lock["split_audit"]
    expected = build_lock(plan_path, paths, threshold=audit["threshold"], text_column=audit["text_column"])
    if raw != encode(expected):
        raise ValueError("Registered plan, manifests, versions, artifacts or assignments changed")
    return expected


def named_paths(values):
    fields = [value.split("=", 1) for value in values]
    if any(len(field) != 2 or not all(field) for field in fields):
        raise ValueError("Use NAME=CSV for each --split")
    paths = {name: Path(path) for name, path in fields}
    if len(paths) != len(fields):
        raise ValueError("Split names must be distinct")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Report duplicate IDs, exact normalized matches and cross-split near matches")
    source = audit.add_mutually_exclusive_group(required=True)
    source.add_argument("--split", action="append", metavar="NAME=CSV", help="Repeat for each manifest")
    source.add_argument("--archived", choices=("bbeh", "arc"), help="Audit a pinned archived local cohort")
    pilot = commands.add_parser("score-pilot", help="Fit development-only rankings and write a scored pilot CSV")
    pilot.add_argument("plan", type=Path)
    pilot.add_argument("output", type=Path)
    pilot.add_argument("--split", action="append", required=True, metavar="NAME=CSV")
    freeze = commands.add_parser("freeze", help="Write a fresh pre-dispatch lock without overwriting")
    check = commands.add_parser("check", help="Recompute and validate the locked inputs before dispatch")
    for command in (freeze, check):
        command.add_argument("plan", type=Path)
        command.add_argument("lock", type=Path)
        command.add_argument("--split", action="append", required=True, metavar="NAME=CSV")
    check.add_argument("--expected-sha256", required=True, help="Digest printed by freeze")
    for command in (audit, freeze, pilot):
        command.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                             help="Flag cross-split trigram Jaccard similarity at or above this value (default .90)")
        command.add_argument("--text-column", default="prompt", help="Manifest column used for duplicate screening")
    args = parser.parse_args()
    if args.command == "audit":
        splits = archived_cohort(args.archived)[0] if args.archived else read_manifests(named_paths(args.split))[0]
        print(encode(audit_splits(splits, threshold=args.threshold, text_column=args.text_column)).decode(), end="")
    else:
        paths = named_paths(args.split)
        if args.command == "score-pilot":
            if not {"development", "pilot"}.issubset(paths) or set(paths) - {"development", "pilot", "evaluation"}:
                parser.error("score-pilot requires development and pilot manifests, with optional evaluation for screening")
            plan = json.loads(args.plan.read_bytes())
            splits, _, _, _, dev_grades = headline_inputs(
                args.plan, plan, paths, threshold=args.threshold, text_column=args.text_column,
            )
            scores = scored_pilot_csv(splits["development"], dev_grades, splits["pilot"])
            with args.output.open("xb") as stream:
                stream.write(scores)
        elif args.command == "freeze":
            lock = build_lock(args.plan, paths, threshold=args.threshold, text_column=args.text_column)
            save_once(args.lock, lock)
            print(digest(encode(lock)))
        else:
            verify_lock(args.lock, args.expected_sha256, args.plan, paths)
            print("Verified registered pre-dispatch inputs and frozen assignments.")


if __name__ == "__main__":
    main()
