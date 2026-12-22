"""Generate and run a synthetic fixture. No requests or user data."""
import argparse
import csv
import json
from pathlib import Path

from cost import COST_COLUMNS
from trial import analyze, digest, freeze, write_lock


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def make_example(folder):
    folder.mkdir(parents=True, exist_ok=False)
    config = dict(trial_id="synthetic-smoke-test", synthetic=True, alpha=.05,
        tasks={g: dict(weight=.5,n=10,audit_n=10) for g in ("math", "science")},
        margin_pp=1, offload_numerator=1, offload_denominator=2, compare_cost=True,
        budget_micros=4500, collection_budget_micros=9200,
        collection_overhead_reserve_micros=100, incremental_routing_policies=["candidate"],
        report_total_trial_spend=True,
        endpoints=dict(reference="synthetic-reference-v1", alternate="synthetic-alternate-v1"))
    config["artifacts"] = {}
    for name in ["rankers", "judge", "runner", "sampling", "pricing"]:
        path = folder / (name + ".txt")
        path.write_text(f"Synthetic fixture {name}; no real endpoint.\n")
        config["artifacts"][name] = path.name
    (folder / "plan.json").write_text(json.dumps(config, indent=2))
    (folder / "historical_hashes.txt").write_text(digest(b"synthetic previous row") + "\n")
    rows = []
    for g in config["tasks"]:
        for i in range(10):
            rows.append(dict(prompt_id=f"{g}-{i:02}", task=g, source_id="synthetic",
                prompt=f"Synthetic {g} item {i}", incumbent_score=i, candidate_score=9-i,
                reserve_reference_micros=300, reserve_alternate_micros=125,
                reserve_routing_micros=3, reserve_routing_candidate_micros=2))
    write_csv(folder / "manifest.csv", rows)
    return rows


def run(folder):
    rows = make_example(folder)
    lock = freeze(folder / "plan.json", folder / "manifest.csv", folder / "historical_hashes.txt",
                  audit_entropy="fixed-for-synthetic-testing")
    frozen = folder / "frozen"
    h = write_lock(frozen, lock)
    scores, receipts, costs = [], [], []
    for row in rows:
        key = row["prompt_id"]
        alt = lock["assignments"]["candidate"][key] == "alternate"
        scores.append(dict(prompt_id=key, reference_correct=int(not alt), alternate_correct=int(alt)))
        for role, version in lock["plan"]["endpoints"].items():
            receipts.append(dict(prompt_id=key, role=role, endpoint_version=version, status="ok",
                                 response_sha256=digest((key+role).encode())))
        d = dict.fromkeys(COST_COLUMNS, 0)
        d.update(prompt_id=key, cost_reference_micros=260, cost_alternate_micros=100,
                 cost_routing_micros=2, cost_routing_candidate_micros=1,
                 cost_audit_reference_micros=260, cost_audit_alternate_micros=100,
                 cost_audit_overhead_micros=3, cost_trial_other_micros=0)
        if alt:  # The candidate selects the alternate on cheaper eligible rows.
            d["cost_alternate_micros"] = 80
            d["cost_audit_alternate_micros"] = 80
        costs.append(d)
    for filename, data in [("scores.csv", scores), ("receipts.csv", receipts), ("ledger.csv", costs)]:
        write_csv(folder / filename, data)
    result = analyze(frozen / "lock.json", h, scores, receipts, costs)
    (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (folder / "lock.sha256").write_text(h + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    result = run(p.parse_args().output)
    print(json.dumps({"synthetic": result["synthetic"], "decision": result["decision"],
                     "alternate_calls_per_policy": result["alternate_calls_per_policy"]}, indent=2))
