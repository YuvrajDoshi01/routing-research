"""Audit split manifests and freeze a new learned-router versus uniform-routing design."""
import argparse
from collections import defaultdict
import csv
import io
import itertools
import json
import math
from pathlib import Path
import re

from local_endpoint import encode, file_digest, save_once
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


def read_manifests(paths):
    splits, hashes = {}, {}
    for name, path in sorted(paths.items()):
        raw = Path(path).read_bytes()
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Expected distinct CSV headers in {name}")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Invalid number of CSV fields in {name}")
        splits[name] = rows
        hashes[name] = digest(raw)
    return splits, hashes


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
    if not tasks or set(grouped) != set(tasks):
        raise ValueError("Evaluation tasks differ from the plan")
    assignments, sizes = {}, {}
    for task, cfg in sorted(tasks.items()):
        n, quota = cfg["n"], cfg["alternate_calls"]
        if type(n) is not int or n != len(grouped[task]) or type(quota) is not int or not 0 < quota < n:
            raise ValueError(f"Evaluation for {task} must match its integer n and interior quota")
        ordered = sorted(grouped[task])
        sizes[task] = {"n": n, "alternate_calls": quota}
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


def build_lock(plan_path, paths, *, threshold=DEFAULT_THRESHOLD, text_column="prompt"):
    if not {"development", "pilot", "evaluation"}.issubset(paths):
        raise ValueError("Freeze requires development, pilot and evaluation manifests")
    plan_path = Path(plan_path)
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    versions = plan["endpoint_versions"]
    if set(versions) != {"reference", "alternate"} or versions["reference"] == versions["alternate"]:
        raise ValueError("Pin distinct reference and alternate endpoint versions")
    for value in (plan["trial_id"], plan["grader_version"], *versions.values(), plan["score_column"]):
        if not isinstance(value, str) or not value or value.strip() != value:
            raise ValueError("Trial, grader, endpoint and score identifiers must be nonempty and canonical")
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
        "split_audit": {field: audit[field] for field in ("method", "threshold", "text_column", "counts",
                                                          "near_duplicates")} | {"match_counts": counts},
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
    freeze = commands.add_parser("freeze", help="Write a fresh pre-dispatch lock without overwriting")
    check = commands.add_parser("check", help="Recompute and validate the locked inputs before dispatch")
    for command in (freeze, check):
        command.add_argument("plan", type=Path)
        command.add_argument("lock", type=Path)
        command.add_argument("--split", action="append", required=True, metavar="NAME=CSV")
    check.add_argument("--expected-sha256", required=True, help="Digest printed by freeze")
    for command in (audit, freeze):
        command.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                             help="Flag cross-split trigram Jaccard similarity at or above this value (default .90)")
        command.add_argument("--text-column", default="prompt", help="Manifest column used for duplicate screening")
    args = parser.parse_args()
    if args.command == "audit":
        splits = archived_cohort(args.archived)[0] if args.archived else read_manifests(named_paths(args.split))[0]
        print(encode(audit_splits(splits, threshold=args.threshold, text_column=args.text_column)).decode(), end="")
    else:
        paths = named_paths(args.split)
        if args.command == "freeze":
            lock = build_lock(args.plan, paths, threshold=args.threshold, text_column=args.text_column)
            save_once(args.lock, lock)
            print(digest(encode(lock)))
        else:
            verify_lock(args.lock, args.expected_sha256, args.plan, paths)
            print("Verified registered pre-dispatch inputs and frozen assignments.")


if __name__ == "__main__":
    main()
