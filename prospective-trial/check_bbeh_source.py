"""Report eligibility and overlap for the pinned BBEH task sources offline."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from trial import canonicalize, digest


REVISION = "80d12ca916b7158f22293fcf3144f4d3d854d4be"
BOOLEAN_SHA256 = "49e763f10dbea048be56036c8cbf2a6d0bb735235e3806b50809a1addb57eee2"
ARITHMETIC_SHA256 = "47207086cd2afe74df9968172d24134c82af8c666144092f04e4c1ebad8cf3d2"
DEFAULT_HELDOUT = Path(__file__).resolve().parents[1] / "research/results/heldout_scores.csv"


def read_heldout_ids(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or rows.fieldnames.count("id") != 1:
            raise ValueError("Held-out CSV must have exactly one id column")
        identifiers = set()
        for row in rows:
            identifier = row["id"]
            if not identifier or re.fullmatch(r"[0-9a-f]{64}", identifier) is None:
                raise ValueError("Held-out CSV id values must be lowercase SHA-256 digests")
            identifiers.add(identifier)
    if not identifiers:
        raise ValueError("Held-out CSV must contain at least one id")
    return identifiers


def summarize_task(path, expected_sha256, target_pattern, heldout_ids):
    payload = path.read_bytes()
    if digest(payload) != expected_sha256:
        raise ValueError(f"{path.name} does not match the pinned BBEH SHA-256")
    rows = json.loads(payload)["examples"]
    normalized_counts = Counter()
    heldout_matches = 0
    for row in rows:
        prompt, target = row.get("input"), row.get("target")
        if not isinstance(prompt, str) or not isinstance(target, str):
            continue
        normalized = canonicalize(prompt)
        if not normalized or re.fullmatch(target_pattern, target) is None:
            continue
        normalized_counts[normalized] += 1
        heldout_matches += digest(prompt.encode("utf-8")) in heldout_ids

    eligible = sum(normalized_counts.values())
    summary = dict(
        source_sha256=expected_sha256,
        source_rows=len(rows),
        eligible_rows=eligible,
        normalized_distinct_inputs=len(normalized_counts),
        within_task_duplicate_rows=eligible - len(normalized_counts),
        exact_raw_heldout_matching_rows=heldout_matches,
    )
    return summary, normalized_counts


def check_sources(boolean_path, arithmetic_path, heldout_path):
    heldout_ids = read_heldout_ids(heldout_path)
    boolean, boolean_counts = summarize_task(
        boolean_path, BOOLEAN_SHA256, r"\([A-E]\)", heldout_ids
    )
    arithmetic, arithmetic_counts = summarize_task(
        arithmetic_path, ARITHMETIC_SHA256, r"[+-]?[0-9]+", heldout_ids
    )
    shared = boolean_counts.keys() & arithmetic_counts.keys()
    return dict(
        source_revision=REVISION,
        duplicate_scope=(
            "Eligible rows compared with trial.canonicalize. Within-task counts include "
            "each repeat after the first. Cross-task counts include all eligible rows "
            "whose normalized input appears in both tasks."
        ),
        heldout_overlap_scope=(
            "Exact SHA-256 of eligible original UTF-8 inputs against the id column of "
            "the supplied RouteLLM held-out scores CSV only."
        ),
        heldout_distinct_ids=len(heldout_ids),
        tasks=dict(boolean_expressions=boolean, multistep_arithmetic=arithmetic),
        combined=dict(
            normalized_distinct_inputs=len(boolean_counts.keys() | arithmetic_counts.keys()),
            cross_task_shared_normalized_inputs=len(shared),
            cross_task_duplicate_rows=sum(boolean_counts[key] + arithmetic_counts[key] for key in shared),
            exact_raw_heldout_matching_rows=(
                boolean["exact_raw_heldout_matching_rows"] + arithmetic["exact_raw_heldout_matching_rows"]
            ),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boolean", type=Path, required=True, help="Official BBEH Boolean Expressions JSON")
    parser.add_argument("--arithmetic", type=Path, required=True, help="Official BBEH Multistep Arithmetic JSON")
    parser.add_argument("--route-heldout", type=Path, default=DEFAULT_HELDOUT,
                        help="RouteLLM held-out score CSV with raw input hashes in its id column")
    args = parser.parse_args()
    try:
        report = check_sources(args.boolean, args.arithmetic, args.route_heldout)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
