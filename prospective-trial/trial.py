"""Freeze one prospective fixed-call trial and analyze only its registered audit."""
import argparse
import csv
import hashlib
import json
import math
import re
import secrets
import unicodedata
from pathlib import Path


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def canonicalize(prompt):
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def read_rows(path):
    with Path(path).open(newline="", encoding="utf8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("CSV must contain distinct column names")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("CSV rows must have exactly the declared columns")
        return rows


def indexed(rows):
    by_id = {row["prompt_id"]: row for row in rows}
    if len(by_id) != len(rows) or any(
        not isinstance(key, str) or not key or key.strip() != key for key in by_id
    ):
        raise ValueError("Prompt IDs must be unique, nonempty and canonical")
    return by_id


def freeze(plan_path, manifest_path, previous_path, audit_entropy=None):
    import random

    plan_path, manifest_path, previous_path = map(Path, (plan_path, manifest_path, previous_path))
    plan = json.loads(plan_path.read_text())
    if not isinstance(plan.get("trial_id"), str) or not plan["trial_id"].strip():
        raise ValueError("Register a nonempty trial ID")
    if type(plan.get("synthetic", False)) is not bool:
        raise ValueError("synthetic must be a boolean")
    rows = read_rows(manifest_path)
    indexed(rows)
    tasks = plan["tasks"]
    if not tasks or any(type(t["n"]) is not int or t["n"] <= 0
                        or type(t["audit_n"]) is not int or t["audit_n"] < 0
                        for t in tasks.values()):
        raise ValueError("Every registered task needs positive n and nonnegative audit_n")
    if any(not task or task.strip() != task for task in tasks):
        raise ValueError("Task names must be nonempty and canonical")
    if not (0 < plan["alpha"] < 1 and 0 <= plan["margin_pp"] <= 100):
        raise ValueError("Invalid preregistered inference settings")
    if any(not math.isfinite(g["weight"]) or g["weight"] <= 0 for g in tasks.values()):
        raise ValueError("Each preregistered task weight must be positive")
    if not math.isclose(sum(g["weight"] for g in tasks.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Task weights must sum to one")
    if set(plan["endpoints"]) != {"reference", "alternate"}:
        raise ValueError("Register both endpoints explicitly")
    endpoint_ids = [plan["endpoints"][k] for k in ("reference", "alternate")]
    if (not all(isinstance(x, str) and x.strip() for x in endpoint_ids)
        or endpoint_ids[0] == endpoint_ids[1]):
        raise ValueError("Register two distinct, nonempty endpoint versions")
    if type(plan["compare_cost"]) is not bool:
        raise ValueError("compare_cost must be a boolean")
    artifacts = {}
    if not {"rankers", "judge", "runner", "sampling"}.issubset(plan["artifacts"]):
        raise ValueError("Freeze rankers, judge, runner and sampling materials")
    if plan["compare_cost"]:
        if "pricing" not in plan["artifacts"]:
            raise ValueError("Freeze the pricing and accounting rules")
        if plan.get("report_total_trial_spend") is not True:
            raise ValueError("Register separate actual trial spend for a monetary decision")
        for field in (
            "budget_micros", "collection_budget_micros", "collection_overhead_reserve_micros"
        ):
            value = plan.get(field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be nonnegative integer microdollars")
    for name, rel in plan["artifacts"].items():
        path = plan_path.parent / rel
        artifacts[name] = dict(path=rel, sha256=digest(path.read_bytes()))
    toolchain = {name: digest(Path(__file__).with_name(name).read_bytes())
                 for name in ("trial.py", "inference.py", "cost.py")}

    historical = set(previous_path.read_text().splitlines())
    if not historical or not all(re.fullmatch("[0-9a-f]{64}", h) for h in historical):
        raise ValueError("Supply a nonempty historical canonical prompt-hash inventory")
    digests = set()
    counts = dict.fromkeys(tasks, 0)
    for row in rows:
        if not row["source_id"].strip() or not row["prompt"].strip():
            raise ValueError("Each prompt needs text and a source identifier")
        h = digest(canonicalize(row["prompt"]).encode())
        if h in historical or h in digests:
            raise ValueError("Duplicate prompt within manifest or recoverable history")
        digests.add(h)
        row["prompt_hash"] = h
        if row["task"] not in tasks:
            raise ValueError("Unknown task in the manifest")
        counts[row["task"]] += 1
        for name in ("incumbent_score", "candidate_score"):
            if not math.isfinite(float(row[name])):
                raise ValueError("Routing scores must be finite")
    if any(counts[g] != t["n"] for g, t in tasks.items()):
        raise ValueError("The manifest does not match registered task sample sizes")
    p, q = plan["offload_numerator"], plan["offload_denominator"]
    if any(type(x) is not int for x in (p, q)) or not 0 <= p <= q or q <= 0:
        raise ValueError("An exact offload budget requires an integer fraction")
    budget = len(rows) * p // q
    assignments = {}
    for arm in ("incumbent", "candidate"):
        order = sorted(rows, key=lambda row: (float(row[arm + "_score"]), row["prompt_id"]))
        selected = {r["prompt_id"] for r in order[:budget]}
        assignments[arm] = {r["prompt_id"]: ("alternate" if r["prompt_id"] in selected
                                            else "reference") for r in rows}

    # Sample from the frozen disagreements. Export only opaque task/IDs to graders.
    if audit_entropy is not None and not plan.get("synthetic", False):
        raise ValueError("Explicit entropy is supported only for synthetic fixtures")
    entropy = audit_entropy if audit_entropy is not None else secrets.token_hex(32)
    rng = random.Random(entropy)
    sampled, populations = [], {}
    for task, cfg in sorted(tasks.items()):
        ids = sorted(r["prompt_id"] for r in rows if r["task"] == task
                     and assignments["incumbent"][r["prompt_id"]] != assignments["candidate"][r["prompt_id"]])
        m = min(cfg["audit_n"], len(ids))
        if ids and m == 0:
            raise ValueError("Register a nonzero audit for nonempty disagreement strata")
        sampled.extend(dict(prompt_id=i, task=task) for i in rng.sample(ids, m))
        populations[task] = {"total": cfg["n"], "disagreements": len(ids), "audited": m}
    for row in rows:
        del row["prompt"]
    package = dict(plan=plan, artifacts=artifacts, toolchain=toolchain, assignments=assignments,
                   populations=populations, audit_rows=sampled, rows=rows,
                   manifest_sha256=digest(manifest_path.read_bytes()),
                   source_index_sha256=digest(previous_path.read_bytes()),
                   alternate_calls=budget, audit_entropy=entropy)
    if plan["compare_cost"]:
        from cost import analyze_reserves
        limit = plan["collection_budget_micros"]
        overhead = plan["collection_overhead_reserve_micros"]
        package["reserve_check"] = analyze_reserves(rows, ledger_plan(plan, assignments))
        if any(p["reserved_budget_overrun_micros"] != 0
               for p in package["reserve_check"]["policies"].values()):
            raise ValueError("At least one frozen assignment exceeds the registered reservation cap")
        collection = overhead + sum(int(r["reserve_reference_micros"])
                                    + int(r["reserve_alternate_micros"]) for r in rows)
        if collection > limit:
            raise ValueError("Planned paired collection exceeds its separate cap")
        package["collection_reserve_micros"] = collection
    return package


def ledger_plan(plan, assignments):
    keys = ("budget_micros", "incremental_routing_policies", "report_total_trial_spend")
    return dict(assignments=assignments, **{k: plan[k] for k in keys if k in plan})


def receipt_check(lock, receipts):
    """Require registered version and terminal status for both paired outcomes."""
    plan = lock["plan"]
    # Collect both endpoint responses for every prompt before revealing the
    # audit subset to graders. Audit randomness must not affect generation.
    required_ids = set(indexed(lock["rows"]))
    required = {(prompt_id, role) for prompt_id in required_ids for role in plan["endpoints"]}
    pair_map = {(r["prompt_id"], r["role"]): r for r in receipts}
    if len(pair_map) != len(receipts) or set(pair_map) != required:
        raise ValueError("Receipts must match exactly the registered paired collection")
    for (_, role), row in pair_map.items():
        if row["endpoint_version"] != plan["endpoints"][role]:
            raise ValueError("Endpoint version changed during trial")
        if row["status"] not in ("ok", "failure"):
            raise ValueError("Receipts must have a registered terminal status")
        if row["status"] == "ok" and not re.fullmatch("[0-9a-f]{64}", row["response_sha256"]):
            raise ValueError("Successful endpoint receipts must hash the raw response")
    return pair_map


def analyze(lock_path, expected_sha256, endpoint_scores, receipts, cost_rows=None):
    from inference import analyze_finite

    payload = Path(lock_path).read_bytes()
    if digest(payload) != expected_sha256:
        raise ValueError("Lock does not match the preregistered SHA-256")
    lock = json.loads(payload)
    for name, frozen_hash in lock["toolchain"].items():
        if digest(Path(__file__).with_name(name).read_bytes()) != frozen_hash:
            raise ValueError("Analysis code differs from the frozen trial toolchain")
    plan = lock["plan"]
    expected = indexed(lock["audit_rows"])
    scores = indexed(endpoint_scores)
    paired_receipts = receipt_check(lock, receipts)
    if set(scores) != set(expected):
        raise ValueError("Audit must contain every registered disagreement exactly once")
    paired = []
    for key, x in scores.items():
        endpoint = {"reference": x["reference_correct"], "alternate": x["alternate_correct"]}
        if any(z not in ("0", "1", 0, 1) for z in endpoint.values()):
            raise ValueError("Correctness must be binary, with failures handled as preregistered")
        for role, value in endpoint.items():
            if paired_receipts[key,role]["status"] == "failure" and int(value) != 0:
                raise ValueError("Failed requests must be scored incorrect under this protocol")
        paired.append(dict(prompt_id=key, task=expected[key]["task"],
            candidate_correct=int(endpoint[lock["assignments"]["candidate"][key]]),
            incumbent_correct=int(endpoint[lock["assignments"]["incumbent"][key]])))
    stats = analyze_finite(paired, populations=lock["populations"],
                           margin_pp=plan["margin_pp"], alpha=plan["alpha"],
                           weights={g: t["weight"] for g, t in plan["tasks"].items()})
    result = dict(trial_id=plan["trial_id"], synthetic=bool(plan.get("synthetic", False)),
                  alternate_calls_per_policy=lock["alternate_calls"], accuracy=stats)
    if plan["compare_cost"]:
        from cost import analyze_costs
        if cost_rows is None:
            raise ValueError("No cost verdict without complete registered ledger")
        result["cost"] = analyze_costs(
            lock["rows"], cost_rows,
            ledger_plan(plan, lock["assignments"]),
        )
    elif cost_rows is not None:
        raise ValueError("Cost comparison was not preregistered")
    cost = result.get("cost")
    result["cost_gate_passed"] = (None if cost is None else
        cost["comparison"]["observed_candidate_minus_incumbent_micros"] <= 0 and
        cost["actual_trial_paid"]["total_micros"] <= plan["collection_budget_micros"] and
        all(p["reserved_budget_overrun_micros"] == 0 and p["observed_budget_overrun_micros"] == 0
            for p in cost["policies"].values()))
    result["decision"] = (
        "evidence_passed" if stats["approve"] and result["cost_gate_passed"] is not False
        else "retain_incumbent"
    )
    return result


def write_lock(folder, lock):
    folder.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(lock, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    created = []
    lock_path = folder / "lock.json"
    audit_path = folder / "audit_ids.csv"
    try:
        with lock_path.open("xb") as f:
            created.append(lock_path)
            f.write(payload)
        with audit_path.open("x", newline="") as f:
            created.append(audit_path)
            writer = csv.DictWriter(f, ["prompt_id", "task"])
            writer.writeheader()
            writer.writerows(lock["audit_rows"])
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    return digest(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("freeze")
    for field in ("plan", "manifest", "history", "out"):
        pre.add_argument("--" + field, type=Path, required=True)
    post = sub.add_parser("analyze")
    for field in ("lock", "scores", "receipts"):
        post.add_argument("--" + field, type=Path, required=True)
    post.add_argument("--sha256", required=True)
    post.add_argument("--costs", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        print(write_lock(args.out, freeze(args.plan, args.manifest, args.history)))
    else:
        print(json.dumps(analyze(args.lock, args.sha256, read_rows(args.scores), read_rows(args.receipts),
                                 read_rows(args.costs) if args.costs else None),
                         indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
