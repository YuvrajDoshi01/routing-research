"""Run the registered 80-call Qwen reserve pilot on localhost."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import http.client
import io
import json
import math
from pathlib import Path
import re
import time

import local_endpoint as endpoint
import local_trial as local


OUTPUT = local.DATA / "local-reasoning-pilot"
CONDITIONS = ("answer_only", "reasoning")
ROLES = ("reference", "alternate")
N_PER_TASK = 10
MAX_CALLS = 80
CONTEXT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 512
MAX_INPUT_TOKENS = CONTEXT_TOKENS - MAX_OUTPUT_TOKENS
DECODING = dict(endpoint.DECODE, max_tokens=MAX_OUTPUT_TOKENS)
REASONING_INSTRUCTION = (
    "Briefly explain your reasoning, then give a single final answer on the last line. "
    "Use exactly one FINAL: line. For a multiple-choice problem, write FINAL: (A) "
    "with the chosen uppercase option. For an arithmetic problem, write FINAL: -42 "
    "with the signed decimal integer. Do not add anything after the final answer.\n\n"
)
PATTERNS = {
    "boolean_expressions": r"\([A-E]\)",
    "multistep_arithmetic": r"[+-]?[0-9]+",
}


def load_reserve():
    previous = local.load_cohort()
    previous_ids = {row["prompt_id"] for rows in previous.values() for row in rows}
    if len(previous_ids) != 380:
        raise ValueError("Expected 380 unique prompts in the original trial")
    original_history = local.payload(local.HISTORY, local.HISTORY_SHA).decode().splitlines()
    history = set(original_history)
    if not history or any(re.fullmatch(r"[0-9a-f]{64}", key) is None for key in history):
        raise ValueError("Malformed canonical historical hash inventory")

    inventory = csv.DictReader(io.StringIO(
        local.payload(local.INVENTORY, local.INVENTORY_SHA).decode(), newline=""
    ))
    if inventory.fieldnames != local.HEADER:
        raise ValueError("Unexpected registered cohort header")
    inventory = list(inventory)
    if len(inventory) != 400 or len({row["prompt_sha256"] for row in inventory}) != 400:
        raise ValueError("Expected 400 distinct source rows in the inventory")
    original = [row for row in inventory if row["cohort"] != "reserve"]
    if {row["prompt_sha256"] for row in original} != previous_ids:
        raise ValueError("The inventory and original trial differ")
    used_families = {row["family_sha256"] for row in original}
    source_rows = {}
    for task, pin in local.SOURCES.items():
        source = local.payload(local.DATA / f"bbeh_{task}.json", pin)
        source_rows[task] = [(json.loads(match[1]), match[2]) for match in local.ROW.finditer(source)]
        if len(source_rows[task]) != 200:
            raise ValueError(f"Unexpected pinned source size for {task}")

    selected = []
    for row in inventory:
        if row["cohort"] != "reserve":
            continue
        task, key, family = (row[k] for k in ("task", "prompt_sha256", "family_sha256"))
        position = int(row["source_row"])
        if task not in PATTERNS or not 1 <= position <= len(source_rows[task]):
            raise ValueError("Invalid reserve task or source position")
        prompt, target = source_rows[task][position - 1]
        if endpoint.digest(local.canonicalize(prompt).encode()) != key:
            raise ValueError(f"Reserve prompt checksum mismatch for {key}")
        if re.fullmatch(r"[0-9a-f]{64}", family) is None:
            raise ValueError(f"Invalid reserve family digest for {key}")
        if key in history or key in previous_ids or family in used_families or family in history:
            raise ValueError(f"Reserve prompt overlaps a registered prior input or family: {key}")
        selected.append({
            "prompt_id": key, "task": task, "source_row": position, "family_sha256": family,
            "prompt": prompt, "target_json": target,
        })
    if Counter(row["task"] for row in selected) != Counter(dict.fromkeys(PATTERNS, N_PER_TASK)):
        raise ValueError("Expected exactly ten registered reserve prompts in each task")
    return selected


def request_body(row, condition):
    prefix = local.INSTRUCTION if condition == "answer_only" else REASONING_INSTRUCTION
    return dict(DECODING, messages=[{"role": "user", "content": prefix + row["prompt"]}])


def call_order(rows, role):
    by_task = [
        sorted((row for row in rows if row["task"] == task), key=lambda row: row["prompt_id"])
        for task in sorted(PATTERNS)
    ]
    for position, block in enumerate(zip(*by_task, strict=True)):
        first = (position + ROLES.index(role)) % len(CONDITIONS)
        for row in block:
            yield row, CONDITIONS[first]
            yield row, CONDITIONS[1 - first]


def protocol(rows, artifacts):
    return {
        "source_sha256": local.SOURCES,
        "inventory_sha256": local.INVENTORY_SHA,
        "history_sha256": local.HISTORY_SHA,
        "artifact_sha256": artifacts,
        "pilot_code_sha256": endpoint.file_digest(Path(__file__)),
        "endpoint_code_sha256": endpoint.file_digest(Path(endpoint.__file__)),
        "original_trial_code_sha256": endpoint.file_digest(Path(local.__file__)),
        "selected_rows": [
            {key: row[key] for key in ("prompt_id", "task", "source_row", "family_sha256")}
            for row in rows
        ],
        "conditions": {"answer_only": local.INSTRUCTION, "reasoning": REASONING_INSTRUCTION},
        "call_order": {role: [
            {"prompt_id": row["prompt_id"], "condition": condition}
            for row, condition in call_order(rows, role)
        ] for role in ROLES},
        "endpoint_versions": {role: endpoint.version(role) for role in ROLES},
        "server_flags": endpoint.FLAGS,
        "decoding": DECODING,
        "max_generation_calls": MAX_CALLS,
        "input_token_cap_per_call": MAX_INPUT_TOKENS,
        "completion_token_cap_per_call": MAX_OUTPUT_TOKENS,
        "total_input_token_cap": MAX_CALLS * MAX_INPUT_TOKENS,
        "total_completion_token_cap": MAX_CALLS * MAX_OUTPUT_TOKENS,
        "combined_token_cap": MAX_CALLS * CONTEXT_TOKENS,
        "api_cost_cap_micros": 0,
        "generation_retries": 0,
        "grading": (
            "Answer only requires an exact task answer after trimming. Reasoning requires preceding "
            "nonblank text and exactly one final answer line beginning FINAL: followed by one space. "
            "A terminal failure or token-limit truncation scores incorrect."
        ),
        "overlap_scope": (
            "Canonical prompt hashes screened against historical hashes and original trial prompt IDs. "
            "Reserve families screened against families assigned to the original 380 prompts."
        ),
    }


def expected_call(row, role, condition, body):
    return {
        "prompt_id": row["prompt_id"], "task": row["task"], "role": role, "condition": condition,
        "endpoint_version": endpoint.version(role), "request_sha256": endpoint.digest(endpoint.encode(body)),
    }


def receipt_paths(folder, row, role, condition):
    key = f"{row['prompt_id']}:{condition}"
    return endpoint.call_paths(folder, key, role)


def read_existing(folder, row, role, condition, body):
    started, terminal = receipt_paths(folder, row, role, condition)
    if not started.exists() and not terminal.exists():
        return None
    if not started.is_file() or not terminal.is_file():
        raise RuntimeError(f"Ambiguous call reservation: {row['prompt_id']}/{role}/{condition}")
    reservation = json.loads(started.read_bytes())
    record = json.loads(terminal.read_bytes())
    expected = expected_call(row, role, condition, body)
    if any(expected[key] != item.get(key) for item in (reservation, record) for key in expected):
        raise RuntimeError("Existing call does not match the registered request")
    raw = bytes.fromhex(record["raw_response_hex"])
    if endpoint.digest(raw) != record["response_sha256"]:
        raise RuntimeError("Existing response digest mismatch")
    if (
        type(record["cost_micros"]) is not int or record["cost_micros"] != 0
        or record["status"] not in ("ok", "failure")
    ):
        raise RuntimeError("Existing receipt has invalid status or cost")
    registered_tokens = reservation["preflight_input_tokens"]
    if (
        type(registered_tokens) is not int or not 0 < registered_tokens <= MAX_INPUT_TOKENS
        or record["preflight_input_tokens"] != registered_tokens
        or type(record["preflight_input_tokens"]) is not int
    ):
        raise RuntimeError("Existing receipt has invalid registered input tokens")
    latency = record["latency_ms"]
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
        raise RuntimeError("Existing receipt has invalid latency")

    prompt_tokens, completion_tokens = record["prompt_tokens"], record["completion_tokens"]
    if record["status"] == "ok" or prompt_tokens is not None or completion_tokens is not None:
        usage = json.loads(raw)["usage"]
        if (
            type(prompt_tokens) is not int or prompt_tokens != registered_tokens
            or type(completion_tokens) is not int or not 0 <= completion_tokens <= MAX_OUTPUT_TOKENS
            or type(usage["prompt_tokens"]) is not int or usage["prompt_tokens"] != prompt_tokens
            or type(usage["completion_tokens"]) is not int or usage["completion_tokens"] != completion_tokens
        ):
            raise RuntimeError("Existing receipt token usage differs from its raw response")
    if record["status"] == "ok":
        choice = json.loads(raw)["choices"][0]
        if (choice["message"]["content"], choice["finish_reason"]) != (
            record["model_output"], record["finish_reason"]
        ):
            raise RuntimeError("Existing receipt differs from its raw model output")
    return record


def preflight(port, body):
    rendered = endpoint.checked_request(port, "/apply-template", {"messages": body["messages"]})["prompt"]
    tokens = endpoint.checked_request(port, "/tokenize", {
        "content": rendered, "add_special": True, "parse_special": True,
    })["tokens"]
    if not 0 < len(tokens) <= MAX_INPUT_TOKENS:
        raise ValueError("A rendered reserve prompt exceeds the registered input cap")
    return len(tokens)


def dispatch(folder, row, role, condition, body, port, metadata, input_tokens):
    record = read_existing(folder, row, role, condition, body)
    if record is not None:
        return record
    if not 0 < input_tokens <= MAX_INPUT_TOKENS:
        raise ValueError("A rendered reserve prompt exceeds the registered input cap")

    started, terminal = receipt_paths(folder, row, role, condition)
    reservation = dict(
        expected_call(row, role, condition, body),
        reserved_utc=endpoint.now(), preflight_input_tokens=input_tokens, endpoint=metadata,
    )
    endpoint.save_once(started, reservation)
    raw = b""
    result = dict(
        reservation, status="failure", model_output="", finish_reason=None, cost_micros=0,
        prompt_tokens=None, completion_tokens=None,
    )
    begin = time.perf_counter_ns()
    try:
        status, raw = endpoint.http_request(port, "/v1/chat/completions", body, timeout=180)
        result["http_status"] = status
        if status != 200:
            raise ValueError(f"HTTP {status}")
        data = json.loads(raw)
        if data["system_fingerprint"] != endpoint.FINGERPRINT or len(data["choices"]) != 1:
            raise ValueError("Unexpected endpoint fingerprint or completion count")
        usage = data["usage"]
        prompt_tokens, completion_tokens = usage["prompt_tokens"], usage["completion_tokens"]
        if (
            type(prompt_tokens) is not int or prompt_tokens != input_tokens
            or type(completion_tokens) is not int or not 0 <= completion_tokens <= MAX_OUTPUT_TOKENS
        ):
            raise ValueError("Usage disagrees with the registered input or output cap")
        result.update(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        choice = data["choices"][0]
        output, finish = choice["message"]["content"], choice["finish_reason"]
        if not isinstance(output, str) or finish not in ("stop", "length"):
            raise ValueError("Invalid assistant content or completion reason")
        result.update(status="ok", model_output=output, finish_reason=finish)
    except (OSError, ValueError, TypeError, KeyError, IndexError, http.client.HTTPException) as exc:
        result["failure"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    result.update(
        latency_ms=(time.perf_counter_ns() - begin) / 1e6, resolved_utc=endpoint.now(),
        raw_response_hex=raw.hex(), response_sha256=endpoint.digest(raw),
    )
    endpoint.save_once(terminal, result)
    return result


def collect(folder, rows):
    folder.mkdir(exist_ok=True)
    endpoint.sync_directory(folder.parent)
    all_paths = set()
    calls = {}
    pending = {role: [] for role in ROLES}
    for role in ROLES:
        for row, condition in call_order(rows, role):
            key = (row["prompt_id"], role, condition)
            body = request_body(row, condition)
            all_paths.update(receipt_paths(folder, row, role, condition))
            existing = read_existing(folder, row, role, condition, body)
            if existing is None:
                pending[role].append((key, row, condition, body))
            else:
                calls[key] = existing
    if len(all_paths) != 2 * MAX_CALLS or set(folder.glob("*.json")) - all_paths:
        raise RuntimeError("Receipt ledger does not match the approved 80-call cohort")

    for role in ROLES:
        work = pending[role]
        if not work:
            continue
        with endpoint.server(role) as (port, metadata):
            counts = [preflight(port, body) for _, _, _, body in work]
            for index, ((key, row, condition, body), input_tokens) in enumerate(zip(work, counts), 1):
                calls[key] = dispatch(folder, row, role, condition, body, port, metadata, input_tokens)
                if index % 10 == 0 or index == len(work):
                    print(f"{role}: {index}/{len(work)} newly resolved", flush=True)
    if len(calls) != MAX_CALLS:
        raise RuntimeError("Expected exactly 80 terminal call receipts")
    return calls


def score(row, condition, call):
    pattern = PATTERNS[row["task"]]
    target = json.loads(row["target_json"])
    if not isinstance(target, str) or re.fullmatch(pattern, target) is None:
        raise ValueError(f"Unexpected official target format for {row['prompt_id']}")
    status_ok = call["status"] == "ok"
    truncated = call["finish_reason"] == "length"
    output = call["model_output"].strip()
    if condition == "reasoning":
        lines = output.splitlines()
        marker_lines = [i for i, line in enumerate(lines) if line.lstrip().startswith("FINAL:")]
        if len(lines) > 1 and marker_lines == [len(lines) - 1] and any(line.strip() for line in lines[:-1]):
            final = re.fullmatch(r"FINAL: (" + pattern + r")", lines[-1])
            answer = final[1] if final else ""
        else:
            answer = ""
    else:
        answer = output
    valid = status_ok and re.fullmatch(pattern, answer) is not None
    matches = valid and (answer == target if row["task"] == "boolean_expressions" else int(answer) == int(target))
    return {
        "correct": int(matches and not truncated),
        "invalid_format": bool(status_ok and not valid),
        "truncated": truncated,
        "terminal_failure": not status_ok,
    }


def summarize_group(entries, calls):
    latencies = sorted(call["latency_ms"] for call in calls)
    usage = [call for call in calls if call["prompt_tokens"] is not None and call["completion_tokens"] is not None]
    return {
        "attempts": len(entries),
        "correct": sum(item["correct"] for item in entries),
        "accuracy_pct": 100 * sum(item["correct"] for item in entries) / len(entries),
        "invalid_format": sum(item["invalid_format"] for item in entries),
        "truncated": sum(item["truncated"] for item in entries),
        "terminal_failures": sum(item["terminal_failure"] for item in entries),
        "usage_measured_calls": len(usage),
        "measured_prompt_tokens": sum(call["prompt_tokens"] for call in usage),
        "measured_completion_tokens": sum(call["completion_tokens"] for call in usage),
        "latency_ms": {
            "p50": latencies[math.ceil(len(latencies) * Fraction(1, 2)) - 1],
            "p95": latencies[math.ceil(len(latencies) * Fraction(95, 100)) - 1],
        },
    }


def report(rows, calls, protocol_sha):
    grades = {
        (row["prompt_id"], role, condition): score(row, condition, calls[row["prompt_id"], role, condition])
        for row in rows for role in ROLES for condition in CONDITIONS
    }
    groups = {task: [row["prompt_id"] for row in rows if row["task"] == task] for task in PATTERNS}
    groups["pooled"] = [row["prompt_id"] for row in rows]
    results = {}
    for task, keys in groups.items():
        measures, paired, complementarity = {}, {}, {}
        for role in ROLES:
            measures[role] = {}
            for condition in CONDITIONS:
                ids = [(key, role, condition) for key in keys]
                measures[role][condition] = summarize_group(
                    [grades[key] for key in ids], [calls[key] for key in ids]
                )
            differences = [
                grades[key, role, "reasoning"]["correct"] - grades[key, role, "answer_only"]["correct"]
                for key in keys
            ]
            paired[role] = {
                "reasoning_wins": differences.count(1), "reasoning_losses": differences.count(-1),
                "ties": differences.count(0), "reasoning_minus_answer_only_pp": 100 * sum(differences) / len(keys),
            }
        for condition in CONDITIONS:
            pairs = Counter((grades[key, "reference", condition]["correct"],
                             grades[key, "alternate", condition]["correct"]) for key in keys)
            complementarity[condition] = {
                "both_correct": pairs[1, 1], "both_wrong": pairs[0, 0],
                "reference_only_correct": pairs[1, 0], "alternate_only_correct": pairs[0, 1],
            }
        results[task] = {
            "by_model_and_condition": measures, "paired_reasoning_vs_answer_only": paired,
            "cross_model_complementarity": complementarity,
        }

    return {
        "protocol_sha256": protocol_sha,
        "generation_attempts": len(calls),
        "api_cost_micros": sum(call["cost_micros"] for call in calls.values()),
        "scope": "Descriptive pilot on the fixed 20 reserved prompts. Local electricity and hardware are unmetered.",
        "latency_scope": (
            "Conditions are counterbalanced within each task and checkpoint. Endpoint latency "
            "excludes server startup. Warm-up, thermal effects, and process restarts can still affect timing."
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate artifacts and print the protocol without a server")
    args = parser.parse_args()
    rows = load_reserve()
    spec = protocol(rows, endpoint.verify_artifacts())
    if args.dry_run:
        print(json.dumps({"output": str(OUTPUT), **spec}, indent=2, sort_keys=True))
        return

    with local.exclusive_run(OUTPUT):
        protocol_path = OUTPUT / "protocol.json"
        local.immutable(protocol_path, spec)
        calls = collect(OUTPUT / "calls", rows)
        result = report(rows, calls, endpoint.file_digest(protocol_path))
        local.immutable(OUTPUT / "report.json", result)
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
