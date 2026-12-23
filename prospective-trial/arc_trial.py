"""Run a gated, fixed-cohort ARC-Challenge experiment on pinned local Qwen endpoints."""

import argparse
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import unicodedata
import zipfile

import local_endpoint as endpoint
import local_trial as local
import trial


DATA = endpoint.ROOT / "research/data/arc-challenge"
ARCHIVE = DATA / "source/ARC-V1-Feb2018.zip"
ARCHIVE_SHA = "6d2d5ab50b2ceec6ba5f79c921be77cf2de712ea25a2b3f4fff3acc101cecfa0"
PROBE = DATA / "probe"
OUTPUT = DATA / "trial"
COHORT_PATH = DATA / "cohort.json"
TASK = "arc_challenge"
ROLES = ("reference", "alternate")
ARMS = ("incumbent", "candidate")
SIZES = {"probe": 20, "development": 160, "pilot": 40, "evaluation": 200}
QUOTAS = (10, 25, 50, 75, 90)
MAX_CALLS = 840
SEED = "arc-challenge-fixed-cohort-20261222-v1"
INSTRUCTION = (
    "Choose the best answer to the multiple-choice science question. "
    "Return only its single uppercase answer letter, with no explanation or punctuation.\n\n"
)
LETTERS = "ABCDE"


def json_file(path):
    return json.loads(path.read_bytes())


def csv_payload(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def immutable_bytes(path, value):
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        endpoint.sync_directory(path.parent)
    if path.read_bytes() != value:
        raise RuntimeError(f"Registered bytes differ at {path}")


def canonical_hash(text):
    return endpoint.digest(trial.canonicalize(text).encode())


def stem_group(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_public_history():
    source = local.payload(local.HISTORY, local.HISTORY_SHA)
    history = set(source.decode().splitlines())
    if not history or any(len(key) != 64 or set(key) - set("0123456789abcdef") for key in history):
        raise ValueError("Malformed registered canonical historical hashes")
    inventory = local.payload(local.INVENTORY, local.INVENTORY_SHA)
    reader = csv.DictReader(io.StringIO(inventory.decode(), newline=""))
    if reader.fieldnames != local.HEADER:
        raise ValueError("Unexpected registered BBEH inventory schema")
    bbeh = {row["prompt_sha256"] for row in reader}
    if len(bbeh) != 400:
        raise ValueError("Expected 400 unique canonical BBEH prompt IDs")
    return history | bbeh


def archive_rows():
    if endpoint.file_digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("Unexpected ARC archive checksum")
    with zipfile.ZipFile(ARCHIVE) as archive:
        rows = {}
        for split, expected in (("Train", 1119), ("Dev", 299), ("Test", 1172)):
            member = f"ARC-V1-Feb2018-2/ARC-Challenge/ARC-Challenge-{split}.jsonl"
            if archive.namelist().count(member) != 1:
                raise ValueError(f"Expected one official ARC-Challenge {split} file")
            rows[split] = [json.loads(line) for line in archive.read(member).splitlines() if line.strip()]
            if len(rows[split]) != expected:
                raise ValueError(f"Unexpected official ARC-Challenge {split} count")
    all_ids = [row["id"] for subset in rows.values() for row in subset]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate official ARC IDs")
    return rows


def render_row(row, stem, stem_hash, split):
    choices = row["question"]["choices"]
    if not 2 <= len(choices) <= len(LETTERS):
        return None
    labels = [choice["label"] for choice in choices]
    if len(set(labels)) != len(labels) or row["answerKey"] not in labels:
        return None
    options = [choice["text"].strip() for choice in choices]
    if not all(options):
        return None
    prompt = stem + "\n" + "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
    return {
        "prompt_id": stem_hash,
        "prompt_hash": canonical_hash(prompt),
        "task": TASK,
        "source_id": row["id"],
        "source_split": split,
        "prompt": prompt,
        "choices": len(options),
        "target": LETTERS[labels.index(row["answerKey"])],
    }


def source_order(rows, label):
    return sorted(rows, key=lambda row: (
        endpoint.digest(f"{SEED}:{label}:{row['prompt_id']}".encode()), row["prompt_id"]
    ))


def load_cohort():
    history = load_public_history()
    source = archive_rows()
    grouped = {}
    for split, records in source.items():
        grouped[split] = [(record, record["question"]["stem"].strip()) for record in records]
    stems = Counter(stem_group(stem) for records in grouped.values() for _, stem in records if stem)
    eligible = {}
    for split, records in grouped.items():
        eligible[split] = []
        for record, stem in records:
            if not stem:
                continue
            stem_hash = canonical_hash(stem)
            if stems[stem_group(stem)] != 1 or stem_hash in history:
                continue
            row = render_row(record, stem, stem_hash, split)
            if row is not None and row["prompt_hash"] not in history:
                eligible[split].append(row)

    validation = source_order(eligible["Dev"], "validation")
    cohort = {
        "probe": validation[:SIZES["probe"]],
        "development": source_order(eligible["Train"], "development")[:SIZES["development"]],
        "pilot": validation[SIZES["probe"]:SIZES["probe"] + SIZES["pilot"]],
        "evaluation": source_order(eligible["Test"], "evaluation")[:SIZES["evaluation"]],
    }
    selected = [row for rows in cohort.values() for row in rows]
    if {stage: len(rows) for stage, rows in cohort.items()} != SIZES:
        raise ValueError("The pinned ARC archive cannot support the registered cohort sizes")
    if (
        len({row["prompt_id"] for row in selected}) != len(selected)
        or len({row["prompt_hash"] for row in selected}) != len(selected)
        or len(selected) * len(ROLES) != MAX_CALLS
    ):
        raise ValueError("Selected ARC cohorts overlap or exceed the registered cap")
    return cohort, history, {split: len(rows) for split, rows in eligible.items()}


def cohort_record(cohort, eligible):
    return {
        "archive_sha256": ARCHIVE_SHA,
        "history_sha256": local.HISTORY_SHA,
        "bbeh_inventory_sha256": local.INVENTORY_SHA,
        "selection_seed": SEED,
        "selection_rule": (
            "Exclude repeated question stems normalized with NFKC, case folding and whitespace "
            "collapse across official splits, and canonical full-text hits in the historical and "
            "BBEH hashes. This full-text screen does not remove differently rendered stems in "
            "RouterBench. Order eligible rows by salted SHA-256 of the canonical stem hash. "
            "The first 20 validation rows are the probe and the next 40 are the disjoint pilot."
        ),
        "eligible_source_counts": eligible,
        "cohorts": {
            stage: [
                {key: row[key] for key in ("prompt_id", "prompt_hash", "source_id", "source_split", "choices")}
                for row in rows
            ] for stage, rows in cohort.items()
        },
    }


def collection_protocol(artifacts):
    return {
        "cohort_sha256": endpoint.file_digest(COHORT_PATH),
        "runner_code_sha256": endpoint.file_digest(Path(__file__)),
        "endpoint_code_sha256": endpoint.file_digest(Path(endpoint.__file__)),
        "runtime_artifact_sha256": artifacts,
        "endpoint_versions": {role: endpoint.version(role) for role in ROLES},
        "decoder": endpoint.DECODE,
        "server_flags": endpoint.FLAGS,
        "prompt_instruction": INSTRUCTION,
        "grading": (
            "After trimming outer whitespace, the output must be one uppercase letter corresponding "
            "to a presented choice. Terminal failures and token-limit truncations score incorrect."
        ),
        "stage_call_caps": {stage: len(ROLES) * count for stage, count in SIZES.items()},
        "max_generation_calls": MAX_CALLS,
        "retries": 0,
        "api_cost_cap_micros": 0,
    }


def messages(row):
    return [{"role": "user", "content": INSTRUCTION + row["prompt"]}]


def inspect_ledger(folder, cohorts):
    folder.mkdir(parents=True, exist_ok=True)
    endpoint.sync_directory(folder.parent)
    allowed = set()
    for stage, rows in cohorts.items():
        for row in rows:
            key = row["prompt_id"]
            for role in ROLES:
                allowed.update(endpoint.call_paths(folder, key, role))
                endpoint.existing_call(folder, key, role, stage, messages(row))
    expected_slots = 2 * len(ROLES) * sum(len(rows) for rows in cohorts.values())
    if len(allowed) != expected_slots or set(folder.glob("*.json")) - allowed:
        raise RuntimeError("Call ledger contains an unexpected reservation or terminal receipt")


def collect(folder, rows, stage):
    output = {row["prompt_id"]: {} for row in rows}
    for role in ROLES:
        pending = []
        for row in rows:
            key = row["prompt_id"]
            receipt = endpoint.existing_call(folder, key, role, stage, messages(row))
            if receipt is None:
                pending.append(row)
            else:
                output[key][role] = receipt
        if not pending:
            continue
        with endpoint.server(role) as (port, metadata):
            counts = [endpoint.preflight(port, messages(row)) for row in pending]
            for i, (row, count) in enumerate(zip(pending, counts, strict=True), 1):
                key = row["prompt_id"]
                output[key][role] = endpoint.generate_once(
                    folder, key, role, stage, messages(row), port, metadata, count
                )
                if i % 10 == 0 or i == len(pending):
                    print(f"{stage} {role}: {i}/{len(pending)} newly resolved", flush=True)
    if any(set(pair) != set(ROLES) for pair in output.values()):
        raise RuntimeError(f"Incomplete paired receipts for {stage}")
    for pair in output.values():
        for call in pair.values():
            if type(call["cost_micros"]) is not int or call["cost_micros"] != 0:
                raise RuntimeError("Local endpoint receipt violates the zero-dollar cap")
    return output


def existing_stage(folder, rows, stage):
    output = {}
    for row in rows:
        key = row["prompt_id"]
        output[key] = {}
        for role in ROLES:
            receipt = endpoint.existing_call(folder, key, role, stage, messages(row))
            if receipt is None:
                raise RuntimeError(f"Run --probe before the full trial. Missing {stage} receipt.")
            output[key][role] = receipt
    return output


def grade(rows, calls):
    grades = {}
    for row in rows:
        key = row["prompt_id"]
        grades[key] = {}
        for role, call in calls[key].items():
            answer = call["model_output"].strip()
            grades[key][role] = int(
                call["status"] == "ok" and call.get("finish_reason") != "length"
                and len(answer) == 1 and answer == row["target"]
            )
    return grades


def gate_result(grades):
    if len(grades) != SIZES["probe"]:
        raise RuntimeError("Expected twenty paired checkpoint probe grades")
    correct = {role: sum(pair[role] for pair in grades.values()) for role in ROLES}
    gap = correct["reference"] - correct["alternate"]
    return {
        "prompt_count": SIZES["probe"],
        "correct": correct,
        "reference_minus_alternate_correct": gap,
        "minimum_reference_correct": 10,
        "minimum_reference_minus_alternate_correct": 3,
        "passed": correct["reference"] >= 10 and gap >= 3,
    }


def fit_rankers(rows, grades):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    ids = [row["prompt_id"] for row in rows]
    pairs = [grades[key] for key in ids]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=50000)
    design = vectorizer.fit_transform([row["prompt"] for row in rows])
    targets = {
        "incumbent": [pair["reference"] - pair["alternate"] for pair in pairs],
        "candidate": [int(pair["reference"] > pair["alternate"]) for pair in pairs],
    }
    rankers = {arm: Ridge(alpha=1.0, solver="lsqr").fit(design, labels) for arm, labels in targets.items()}
    artifact = {
        TASK: {
            "development_prompt_ids": ids,
            "vectorizer": {
                "analyzer": "char", "ngram_range": [3, 5], "min_df": 2, "max_features": 50000,
                "lowercase": True, "norm": "l2",
                "vocabulary": {key: int(index) for key, index in vectorizer.vocabulary_.items()},
                "idf": vectorizer.idf_.tolist(),
            },
            "rankers": {arm: {
                "alpha": 1.0, "solver": "lsqr",
                "intercept": float(model.intercept_), "coefficients": model.coef_.tolist(),
            } for arm, model in rankers.items()},
        },
    }
    return vectorizer, rankers, artifact


def score_rows(rows, vectorizer, rankers):
    transformed = vectorizer.transform([row["prompt"] for row in rows])
    scores = {arm: rankers[arm].predict(transformed) for arm in ARMS}
    return [
        {key: row[key] for key in ("prompt_id", "task", "prompt", "source_id")}
        | {arm + "_score": float(scores[arm][i]) for arm in ARMS}
        for i, row in enumerate(rows)
    ]


def assignments(rows, percentage):
    count = len(rows) * percentage // 100
    selected = {
        arm: {row["prompt_id"] for row in sorted(
            rows, key=lambda row: (row[arm + "_score"], row["prompt_id"])
        )[:count]}
        for arm in ARMS
    }
    return {
        arm: {row["prompt_id"]: "alternate" if row["prompt_id"] in selected[arm] else "reference" for row in rows}
        for arm in ARMS
    }


def pilot_diagnostics(routes, grades):
    diagnostics = {}
    for percentage, arms in routes.items():
        deltas = [
            grades[key][arms["candidate"][key]] - grades[key][arms["incumbent"][key]]
            for key in grades if arms["candidate"][key] != arms["incumbent"][key]
        ]
        diagnostics[percentage] = {
            "disagreements": len(deltas), "candidate_wins": deltas.count(1),
            "candidate_losses": deltas.count(-1), "ties": deltas.count(0),
        }
    return diagnostics


def frozen_identity(lock):
    return {
        key: value for key, value in lock.items()
        if key not in ("audit_entropy", "audit_rows")
    }


def audit_set(rows):
    return {(row["prompt_id"], row["task"]) for row in rows}


def freeze_quotas(cohort, history, scored, rankers, pilot, spec, calls_dir):
    registration_path = OUTPUT / "evaluation-registration.json"
    if not registration_path.exists() and any(
        path.exists()
        for row in cohort["evaluation"] for role in ROLES
        for path in endpoint.call_paths(calls_dir, row["prompt_id"], role)
    ):
        raise RuntimeError("Evaluation calls already exist without a registration")

    local.immutable(OUTPUT / "rankers.json", rankers)
    local.immutable(OUTPUT / "judge.json", {"grading": spec["grading"], "archive_sha256": ARCHIVE_SHA})
    local.immutable(OUTPUT / "runner.json", spec)
    local.immutable(OUTPUT / "sampling.json", {
        "cohort_sha256": spec["cohort_sha256"], "pilot_diagnostics": pilot, "quota_percentages": QUOTAS,
        "rule": "Census of frozen incumbent/candidate disagreements at each registered quota.",
    })
    manifest = OUTPUT / "evaluation-manifest.csv"
    immutable_bytes(manifest, csv_payload(scored, list(scored[0])))
    history_path = OUTPUT / "freeze-history.txt"
    prior = {
        row[hash_field]
        for stage in ("probe", "development", "pilot") for row in cohort[stage]
        for hash_field in ("prompt_id", "prompt_hash")
    }
    immutable_bytes(history_path, ("\n".join(sorted(history | prior)) + "\n").encode())

    registered = json_file(registration_path) if registration_path.exists() else None
    records, locks = {}, {}
    for percentage in QUOTAS:
        label = str(percentage)
        plan = {
            "trial_id": f"arc-challenge-fixed-{percentage:02d}pct",
            "synthetic": False, "alpha": 0.05, "margin_pp": 1,
            "offload_numerator": percentage, "offload_denominator": 100, "compare_cost": False,
            "endpoints": spec["endpoint_versions"],
            "tasks": {TASK: {"n": SIZES["evaluation"], "audit_n": SIZES["evaluation"], "weight": 1.0}},
            "artifacts": {name: f"{name}.json" for name in ("rankers", "judge", "runner", "sampling")},
        }
        plan_path = OUTPUT / f"plan-{label}.json"
        local.immutable(plan_path, plan)
        expected = trial.freeze(plan_path, manifest, history_path)
        directory = OUTPUT / "frozen" / label
        lock_path, audit_path = directory / "lock.json", directory / "audit_ids.csv"
        if lock_path.exists() or audit_path.exists():
            if not lock_path.is_file() or not audit_path.is_file():
                raise RuntimeError(f"Incomplete lock at quota {label}")
            lock = json_file(lock_path)
            if (
                frozen_identity(lock) != frozen_identity(expected)
                or audit_set(lock["audit_rows"]) != audit_set(expected["audit_rows"])
                or trial.read_rows(audit_path) != lock["audit_rows"]
            ):
                raise RuntimeError(f"Persisted lock differs from registered inputs at quota {label}")
        else:
            if registered is not None:
                raise RuntimeError(f"Registered lock missing at quota {label}")
            trial.write_lock(directory, expected)
            for path in (lock_path, audit_path):
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
            endpoint.sync_directory(directory)
            endpoint.sync_directory(directory.parent)
            endpoint.sync_directory(OUTPUT)
            lock = expected
        population = lock["populations"][TASK]
        if lock["assignments"] != assignments(scored, percentage) or population["audited"] != population["disagreements"]:
            raise RuntimeError(f"Quota allocation or audit census differs at {label}")
        records[label] = {
            "lock_sha256": endpoint.file_digest(lock_path),
            "audit_ids_sha256": endpoint.file_digest(audit_path),
            "alternate_calls": lock["alternate_calls"],
        }
        locks[label] = lock_path, lock

    identity = {
        "manifest_sha256": endpoint.file_digest(manifest),
        "cohort_sha256": spec["cohort_sha256"], "quotas": records,
    }
    if registered is None:
        registered = dict(identity, registered_utc=endpoint.now())
        endpoint.save_once(registration_path, registered)
    elif any(registered.get(key) != value for key, value in identity.items()):
        raise RuntimeError("Evaluation registration differs from its frozen quota locks")
    return registered, locks


def finish(registered, locks, calls, grades, gate, pilot):
    receipts = [
        {key: receipt[key] for key in ("prompt_id", "role", "endpoint_version", "status", "response_sha256")}
        for pair in calls.values() for receipt in pair.values()
    ]
    local.immutable(OUTPUT / "evaluation-receipts.json", receipts)
    local.immutable(OUTPUT / "evaluation-paired-grades.json", grades)
    analyses = {}
    for label, (path, lock) in locks.items():
        scores = [
            {
                "prompt_id": row["prompt_id"],
                "reference_correct": grades[row["prompt_id"]]["reference"],
                "alternate_correct": grades[row["prompt_id"]]["alternate"],
            } for row in lock["audit_rows"]
        ]
        local.immutable(OUTPUT / f"evaluation-audit-scores-{label}.json", scores)
        analyses[label] = trial.analyze(path, registered["quotas"][label]["lock_sha256"], scores, receipts)

    paths = [*PROBE.glob("calls/*.terminal.json"), *OUTPUT.glob("calls/*.terminal.json")]
    terminal = [json_file(path) for path in paths]
    counts = Counter(receipt["stage"] for receipt in terminal)
    if counts != Counter({stage: 2 * count for stage, count in SIZES.items()}):
        raise RuntimeError("Terminal calls do not reconcile to the registered stage caps")
    if any(type(call["cost_micros"]) is not int or call["cost_micros"] != 0 for call in terminal):
        raise RuntimeError("A terminal receipt exceeds the zero-dollar cap")
    report = {
        "registration": registered, "probe_gate": gate, "pilot_diagnostics": pilot,
        "quota_analyses": analyses, "terminal_calls_by_stage": dict(counts),
        "terminal_failures_by_stage": {
            stage: sum(call["stage"] == stage and call["status"] == "failure" for call in terminal)
            for stage in SIZES
        },
        "estimated_api_cost_micros": 0,
        "scope": "Fixed ARC-Challenge evaluation cohort. Local hardware and electricity were unmetered.",
    }
    local.immutable(OUTPUT / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()

    cohort, history, eligible = load_cohort()
    artifacts = endpoint.verify_artifacts()
    if args.dry_run:
        print(json.dumps({
            "archive_sha256": ARCHIVE_SHA, "eligible_source_counts": eligible,
            "stage_call_caps": {stage: 2 * count for stage, count in SIZES.items()},
            "max_generation_calls": MAX_CALLS, "api_cost_cap_micros": 0, "generation_retries": 0,
            "quota_percentages": QUOTAS, "quota_alternate_calls": [2 * quota for quota in QUOTAS],
        }, indent=2, sort_keys=True))
        return

    with local.exclusive_run(DATA):
        local.immutable(COHORT_PATH, cohort_record(cohort, eligible))
        spec = collection_protocol(artifacts)
        local.immutable(DATA / "collection-protocol.json", spec)
        probe_calls_dir = PROBE / "calls"
        inspect_ledger(probe_calls_dir, {"probe": cohort["probe"]})
        if args.probe:
            probe_calls = collect(probe_calls_dir, cohort["probe"], "probe")
        else:
            probe_calls = existing_stage(probe_calls_dir, cohort["probe"], "probe")
        grades = grade(cohort["probe"], probe_calls)
        gate = gate_result(grades)
        local.immutable(PROBE / "paired-grades.json", grades)
        local.immutable(PROBE / "gate.json", gate)
        if args.probe:
            print(json.dumps(gate, indent=2, sort_keys=True), flush=True)
            return
        if not gate["passed"]:
            raise RuntimeError("Probe gate failed. Full-trial generations are blocked.")

        calls_dir = OUTPUT / "calls"
        inspect_ledger(calls_dir, {stage: rows for stage, rows in cohort.items() if stage != "probe"})
        development = collect(calls_dir, cohort["development"], "development")
        dev_grades = grade(cohort["development"], development)
        local.immutable(OUTPUT / "development-grades.json", dev_grades)
        vectorizer, fitted, rankers = fit_rankers(cohort["development"], dev_grades)

        pilot_scores = score_rows(cohort["pilot"], vectorizer, fitted)
        pilot_routes = {str(quota): assignments(pilot_scores, quota) for quota in QUOTAS}
        local.immutable(OUTPUT / "pilot-routing.json", {
            "scores": [{key: row[key] for key in ("prompt_id", "incumbent_score", "candidate_score")}
                       for row in pilot_scores],
            "assignments": pilot_routes,
        })
        pilot_calls = collect(calls_dir, cohort["pilot"], "pilot")
        pilot_grades = grade(cohort["pilot"], pilot_calls)
        local.immutable(OUTPUT / "pilot-grades.json", pilot_grades)
        pilot = pilot_diagnostics(pilot_routes, pilot_grades)
        local.immutable(OUTPUT / "pilot-diagnostics.json", pilot)

        scored = score_rows(cohort["evaluation"], vectorizer, fitted)
        registered, locks = freeze_quotas(cohort, history, scored, rankers, pilot, spec, calls_dir)
        evaluation = collect(calls_dir, cohort["evaluation"], "evaluation")
        evaluation_grades = grade(cohort["evaluation"], evaluation)
        finish(registered, locks, evaluation, evaluation_grades, gate, pilot)


if __name__ == "__main__":
    main()
