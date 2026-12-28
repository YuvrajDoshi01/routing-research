from contextlib import contextmanager
import csv
import http.client
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from grader import VERSION, grade

root = Path.cwd()
sys.path.insert(0, str(root / "prospective-trial"))
import local_endpoint as endpoint
from routing_comparison import grade_identity

out = Path(__file__).resolve().parent
source = out.parent
models = {model["role"]: model for model in json.loads((out / "models.json").read_bytes())}
endpoint.version = lambda role: models[role]["version"]
# One uppercase choice token sequence, followed by grammar termination.
endpoint.DECODE = dict(endpoint.DECODE, max_tokens=8, grammar="root ::= [A-J]")
roles = ("reference", "alternate")
plan_identity = {
    "endpoint_versions": {role: models[role]["version"] for role in roles},
    "endpoint_sha256": {role: models[role]["sha256"] for role in roles},
    "grader_version": VERSION,
    "artifacts": {"grader": {"sha256": endpoint.file_digest(out / "grader.py")}},
}
stages = ("development", "pilot")
rows = {stage: list(csv.DictReader((source / (stage + ".csv")).open(newline=""))) for stage in stages}
keys = {stage: json.loads((source / (stage + "-answer-key.json")).read_bytes()) for stage in stages}
ids = [row["prompt_id"] for stage in stages for row in rows[stage]]
if len(ids) != 220 or len(set(ids)) != len(ids) or any(
    set(keys[stage]) != {r["prompt_id"] for r in rows[stage]} for stage in stages
):
    raise ValueError("Wrong registered local cohort; expected 160 development and 60 pilot prompts")
calls = out / "calls"
calls.mkdir(exist_ok=True)
plan = {
    "study": "MMLU-Pro math/economics second local pair",
    "registered_utc": endpoint.now(),
    "phase": "development and pilot only",
    "generator_endpoint": "localhost chat completions",
    "model_artifacts": models,
    "server_sha256": endpoint.SERVER_SHA,
    "server_flags": endpoint.FLAGS,
    "decoding": endpoint.DECODE,
    "api_spend_cap_micros": 0,
    "max_generation_calls": 440,
    "retries": 0,
    "grader": plan_identity["grader_version"],
    "grader_sha256": plan_identity["artifacts"]["grader"]["sha256"],
    "runner_sha256": endpoint.file_digest(Path(__file__)),
    "manifests_sha256": {s: endpoint.file_digest(source/(s+".csv")) for s in stages},
    "answer_keys_sha256": {s: endpoint.file_digest(source/(s+"-answer-key.json")) for s in stages},
    "primary_pilot_quota_share": "1/2, round down per task",
    "target_effect_pp": 2,
    "target_median_interval_halfwidth_pp": 1.5,
    "min_approximate_power": 0.8,
}
if endpoint.file_digest(endpoint.SERVER) != endpoint.SERVER_SHA:
    raise ValueError("Changed llama.cpp server")
for role in roles:
    model = models[role]
    if endpoint.file_digest(Path(model["file"])) != model["sha256"]:
        raise ValueError(f"Changed {role} model checkpoint")
endpoint.save_once(out / "collection-plan.json", plan)

@contextmanager
def local_server(role):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [str(endpoint.SERVER), "--model", models[role]["file"], "--port", str(port), *endpoint.FLAGS]
    log_path = out / (role+"-server.log")
    with log_path.open("wb") as log:
        runner = subprocess.Popen(command, stdout=log, stderr=log, cwd=out)
        try:
            deadline = time.monotonic() + 120
            while runner.poll() is None and time.monotonic() < deadline:
                try:
                    if endpoint.checked_request(port, "/health").get("status") == "ok":
                        break
                except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(f"{role} server did not start. See {log_path}")
            props = endpoint.checked_request(port, "/props")
            offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log_path.read_text(errors="replace"))
            if props["default_generation_settings"]["n_ctx"] != 4096 or not offload or int(offload[1]) == 0:
                raise RuntimeError(f"{role} server settings or GPU offload could not be verified")
            metadata = dict(command=command, offloaded_layers=int(offload[1]),
                            chat_template_sha256=endpoint.digest(props["chat_template"].encode()))
            endpoint.save_once(out / (role+"-runtime.json"), metadata)
            yield port, metadata
        finally:
            if runner.poll() is None:
                runner.terminate()
                try:
                    runner.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    runner.kill()
                    runner.wait(timeout=10)

print("Registered no-API plan. Starting paired collection.", flush=True)
grades = {s: {p["prompt_id"]: {} for p in rows[s]} for s in stages}
summaries = {}
for role in roles:
    successes = 0
    with local_server(role) as (port, runtime):
        print(f"{role} server ready with {runtime['offloaded_layers']} GPU layers", flush=True)
        for stage in stages:
            stage_rows = rows[stage]
            stage_totals = {"calls": 0, "terminal_failures": 0, "valid_stop_letter": 0, "correct": 0}
            for number, row in enumerate(stage_rows, 1):
                key = row["prompt_id"]
                messages = [{"role":"user","content":row["prompt"]}]
                n = endpoint.preflight(port, messages)
                receipt = endpoint.generate_once(calls, key, role, stage, messages, port, runtime, n)
                outcome = grade(receipt, keys[stage][key])
                grades[stage][key][role] = outcome
                stage_totals["calls"] += 1
                stage_totals["correct"] += outcome
                stage_totals["terminal_failures"] += receipt["status"] != "ok"
                stage_totals["valid_stop_letter"] += bool(receipt["status"]=="ok"
                    and receipt.get("finish_reason")=="stop"
                    and re.fullmatch("[A-J]", receipt["model_output"].strip()))
                successes += receipt["status"] == "ok"
                if stage == "development" and number == 5 and not successes:
                    raise RuntimeError(f"{role} first five requests failed; halting this run for diagnosis")
                if number == 1 or number % 20 == 0:
                    print(f"{role} {stage} {number}/{len(stage_rows)} {stage_totals}",flush=True)
            summaries[f"{role}_{stage}"] = stage_totals
for stage in stages:
    artifact = grade_identity(plan_identity, plan["manifests_sha256"][stage]) | {"grades": grades[stage]}
    endpoint.save_once(out/(stage+"-grades.json"), artifact)
endpoint.save_once(out/"collection-summary.json", summaries)
print("Development and pilot complete.", flush=True)
