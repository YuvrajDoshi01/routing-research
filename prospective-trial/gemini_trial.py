"""Collect paired Gemini Developer API responses after approving a cost estimate."""
import argparse
import base64
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from email.utils import parsedate_to_datetime
import fcntl
import http.client
import io
import json
import math
import os
from pathlib import Path
import time

from local_endpoint import digest, encode, now, save_once, sync_directory

HOST = "generativelanguage.googleapis.com"
API = "v1beta"
PRICING_URL = "https://aistudio.google.com/docs/pricing"
# USD per million tokens has the same numeric value as microdollars per token.
MODELS = {
    "pro": ("gemini-3.1-pro-preview", Decimal("2"), Decimal("12")),
    "flash": ("gemini-3.8-flash", Decimal("1.50"), Decimal("7.50")),
}
OUTPUT_LIMIT = 65_536
PRICE_INPUT_LIMIT = 200_000
MAX_RETRY_DELAY_SECONDS = 300


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    task: str
    text: str


def read_manifest(path):
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    fields = reader.fieldnames or []
    required = {"prompt_id", "task", "prompt"}
    if len(set(fields)) != len(fields) or not required.issubset(fields):
        raise ValueError("Manifest needs distinct prompt_id, task, and prompt columns")
    prompts = {}
    for row in reader:
        if None in row or any(not row[field] or not row[field].strip() for field in required):
            raise ValueError(f"Malformed manifest row {reader.line_num}")
        key = row["prompt_id"].strip()
        if key in prompts:
            raise ValueError(f"Duplicate prompt_id at manifest row {reader.line_num}")
        prompts[key] = Prompt(key, row["task"].strip(), row["prompt"])
    if not prompts:
        raise ValueError("Manifest has no prompts")
    return list(prompts.values()), digest(raw)


def cost_micros(role, input_tokens, billed_output_tokens):
    _, input_price, output_price = MODELS[role]
    return int((input_tokens * input_price + billed_output_tokens * output_price)
               .to_integral_value(rounding=ROUND_CEILING))


def estimate(prompt_count, max_input, max_output, attempts):
    if not 1 <= max_input <= PRICE_INPUT_LIMIT:
        raise ValueError(f"Input limit must be in [1, {PRICE_INPUT_LIMIT}]")
    if not 1 <= max_output <= OUTPUT_LIMIT:
        raise ValueError(f"Output limit must be in [1, {OUTPUT_LIMIT}]")
    if not 1 <= attempts <= 5:
        raise ValueError("Attempts must be in [1, 5], including the first request")
    # A documented combined cap has been exceeded in reported Flash requests.
    # Reserve the documented output limit as a separate thinking allowance.
    billed_output_reserve = max_output + OUTPUT_LIMIT
    reserves = {
        role: cost_micros(role, max_input, billed_output_reserve) for role in MODELS
    }
    return {
        "pricing_url": PRICING_URL,
        "pricing_snapshot_date": "2026-12-22",
        "pricing_assumption": "Standard text rates, with Flash's January 2027 increase",
        "models": {
            role: {"model_id": model, "input_micros_per_token": str(input_price),
                   "output_micros_per_token": str(output_price)}
            for role, (model, input_price, output_price) in MODELS.items()
        },
        "prompts": prompt_count,
        "generation_attempts_per_prompt_model": attempts,
        "maximum_generation_attempts": prompt_count * len(MODELS) * attempts,
        "max_input_tokens_per_attempt": max_input,
        "max_candidate_tokens_per_attempt": max_output,
        "reserved_thinking_tokens_per_attempt": OUTPUT_LIMIT,
        "reserved_billable_output_tokens_per_attempt": billed_output_reserve,
        "maximum_input_tokens": prompt_count * len(MODELS) * attempts * max_input,
        "reserved_billable_output_tokens": prompt_count * len(MODELS) * attempts * billed_output_reserve,
        "reserve_per_attempt_micros": reserves,
        "maximum_estimated_micros": prompt_count * attempts * sum(reserves.values()),
        "provider_hard_cap_enforced": False,
    }


def request_body(prompt, max_output):
    return {
        "contents": [{"role": "user", "parts": [{"text": prompt.text}]}],
        "generationConfig": {"maxOutputTokens": max_output,
                             "thinkingConfig": {"thinkingLevel": "LOW"}},
    }


def request(api_key, model, method, body):
    connection = http.client.HTTPSConnection(HOST, timeout=120)
    try:
        connection.request("POST", f"/{API}/models/{model}:{method}", encode(body), {
            "content-type": "application/json",
            "x-goog-api-key": api_key,
        })
        response = connection.getresponse()
        return response.status, response.getheader("Retry-After"), response.read()
    finally:
        connection.close()


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid provider {name}")
    return value


def retry_delay(header, raw, attempt_index):
    now_utc = datetime.now(timezone.utc)
    hints = [float(2 ** attempt_index)]
    if header:
        try:
            hints.append(float(header))
        except ValueError:
            try:
                hints.append((parsedate_to_datetime(header) - now_utc).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    try:
        details = json.loads(raw)["error"]["details"]
        for item in details:
            if item.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                delay = item.get("retryDelay")
                if isinstance(delay, str) and delay.endswith("s"):
                    hints.append(float(delay[:-1]))
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    delay = max(hint for hint in hints if math.isfinite(hint))
    return delay if delay <= MAX_RETRY_DELAY_SECONDS else None


def read_json(path):
    return json.loads(path.read_bytes())


def persist_config(path, config):
    if path.exists():
        if path.read_bytes() != encode(config):
            raise RuntimeError("Run configuration changed. Use its original options to resume.")
    else:
        save_once(path, config)


def artifact_prefix(prompt_id, role):
    return f"{digest(prompt_id.encode())}.{role}"


def checked_receipt(path, reservation, expected, index, plan):
    if not path.exists():
        raise RuntimeError(f"Unresolved generation reservation {path.name}. No request was resent.")
    receipt = read_json(path)
    raw = base64.b64decode(receipt["response_base64"], validate=True)
    if (reservation["attempt"] != index + 1
            or any(reservation.get(key) != value for key, value in expected.items())
            or any(receipt.get(key) != value for key, value in reservation.items())
            or receipt["response_sha256"] != digest(raw)):
        raise RuntimeError(f"Invalid receipt {path.name}")
    counted = integer(reservation["counted_input_tokens"], "counted_input_tokens")
    if counted > plan["max_input_tokens_per_attempt"]:
        raise RuntimeError(f"Input reservation exceeds the run cap: {path.name}")
    if receipt["http_status"] == 200 and "validation_error" not in receipt:
        observed = usage_receipt(expected["role"], raw, expected["expected_model_version"],
                                 counted, plan)
        if any(receipt.get(key) != value for key, value in observed.items()):
            raise RuntimeError(f"Receipt usage differs from the raw response: {path.name}")
    return receipt


def latest_attempt(folder, prompt, role, body, version, plan):
    prefix = artifact_prefix(prompt.prompt_id, role)
    expected = request_identity(prompt, role, body, version, plan)
    attempts = plan["generation_attempts_per_prompt_model"]
    latest = None
    seen_gap = False
    for index in range(attempts):
        root = folder / f"{prefix}.{index + 1:02d}"
        reservation_path = root.with_name(f"{root.name}.reservation.json")
        receipt_path = root.with_name(f"{root.name}.receipt.json")
        if not reservation_path.exists():
            if receipt_path.exists():
                raise RuntimeError(f"Receipt without reservation: {receipt_path.name}")
            seen_gap = True
            continue
        if seen_gap or (latest is not None and latest["http_status"] != 429):
            raise RuntimeError(f"Unexpected attempt reservation: {reservation_path.name}")
        latest = checked_receipt(receipt_path, read_json(reservation_path), expected, index, plan)
    return latest


def token_count(api_key, role, body):
    model = MODELS[role][0]
    payload = {"generateContentRequest": {"model": f"models/{model}", **body}}
    for index in range(3):
        status, retry_after, raw = request(api_key, model, "countTokens", payload)
        if status == 200:
            return integer(json.loads(raw)["totalTokens"], "totalTokens")
        if status != 429 or index == 2:
            break
        delay = retry_delay(retry_after, raw, index)
        if delay is None:
            break
        time.sleep(delay)
    raise RuntimeError(f"{role} countTokens returned HTTP {status}. Resume later.")


def usage_receipt(role, raw, version, input_tokens, plan):
    result = json.loads(raw)
    observed_version = result.get("modelVersion")
    if observed_version != version:
        raise ValueError(f"{role} modelVersion does not match the registered version")
    usage = result["usageMetadata"]
    prompt = integer(usage["promptTokenCount"], "promptTokenCount")
    candidate = integer(usage.get("candidatesTokenCount", 0), "candidatesTokenCount")
    thoughts = integer(usage.get("thoughtsTokenCount", 0), "thoughtsTokenCount")
    total = integer(usage["totalTokenCount"], "totalTokenCount")
    if prompt > plan["max_input_tokens_per_attempt"] or prompt != input_tokens:
        raise ValueError(f"{role} generated input differs from the counted request")
    if (candidate > plan["max_candidate_tokens_per_attempt"]
            or thoughts > plan["reserved_thinking_tokens_per_attempt"]
            or total != prompt + candidate + thoughts):
        raise ValueError(f"{role} usage is outside the reserved token model")
    if usage.get("toolUsePromptTokenCount", 0):
        raise ValueError(f"{role} produced unregistered tool token usage")
    candidates = result.get("candidates", [])
    if len(candidates) > 1:
        raise ValueError(f"{role} returned more than one response candidate")
    if usage.get("serviceTier", "unspecified").lower() not in {"standard", "unspecified"}:
        raise ValueError(f"{role} returned a nonstandard service tier")
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    output = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    return {
        "observed_model_version": observed_version,
        "prompt_tokens": prompt,
        "completion_tokens": candidate,
        "thinking_tokens": thoughts,
        "total_tokens": total,
        "estimated_cost_micros": cost_micros(role, prompt, candidate + thoughts),
        "model_output": output,
        "finish_reason": candidates[0].get("finishReason") if candidates else None,
        "status": "ok" if output.strip() else "failure",
    }


def request_identity(prompt, role, body, version, plan):
    return {
        "prompt_id": prompt.prompt_id, "task": prompt.task, "role": role,
        "model_id": MODELS[role][0], "expected_model_version": version,
        "request_body_sha256": digest(encode(body)),
        "reserved_micros": plan["reserve_per_attempt_micros"][role],
    }


def collect(prompt, role, body, counted, version, folder, plan, api_key, previous):
    prefix = artifact_prefix(prompt.prompt_id, role)
    attempts = plan["generation_attempts_per_prompt_model"]
    start = previous["attempt"] if previous else 0
    for index in range(start, attempts):
        if previous:
            retry_after = previous["retry_not_before_unix"]
            if retry_after is None:
                raise RuntimeError("Gemini asked for a retry beyond the bounded backoff window")
            time.sleep(max(0, retry_after - time.time()))
        root = f"{prefix}.{index + 1:02d}"
        reservation = {
            **request_identity(prompt, role, body, version, plan),
            "attempt": index + 1, "reserved_at": now(), "counted_input_tokens": counted,
        }
        save_once(folder / f"{root}.reservation.json", reservation)
        began = time.perf_counter_ns()
        try:
            status, retry_after, raw = request(api_key, MODELS[role][0], "generateContent", body)
        except (OSError, http.client.HTTPException):
            raise RuntimeError(f"Ambiguous generation outcome for {root}. No retry was sent.") from None
        received_at = time.time()
        receipt = {
            **reservation, "received_at": now(), "http_status": status,
            "latency_ms": (time.perf_counter_ns() - began) / 1_000_000,
            "response_sha256": digest(raw), "response_base64": base64.b64encode(raw).decode("ascii"),
            "estimated_cost_micros": None, "status": "failure",
        }
        if status == 429:
            delay = retry_delay(retry_after, raw, index)
            receipt["retry_not_before_unix"] = received_at + delay if delay is not None else None
        elif status == 200:
            try:
                receipt.update(usage_receipt(role, raw, version, counted, plan))
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                receipt["validation_error"] = str(exc)
        save_once(folder / f"{root}.receipt.json", receipt)
        if status == 429:
            previous = receipt
            continue
        return receipt
    raise RuntimeError("Gemini returned HTTP 429 for every reserved attempt")


def run(args, prompts, manifest_sha, plan):
    if any(not isinstance(value, str) or not value.strip()
           for value in (args.pro_version, args.flash_version)):
        raise ValueError("Execution requires --pro-version and --flash-version")
    if args.out is None or args.budget_micros is None:
        raise ValueError("Execution requires --out and an explicitly approved --budget-micros")
    if plan["maximum_estimated_micros"] > args.budget_micros:
        raise ValueError("Preflight estimate exceeds the approved microdollar cap")
    api_key = os.environ["GOOGLE_API_KEY"].strip()
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is empty")

    versions = {"pro": args.pro_version, "flash": args.flash_version}
    config = {
        "estimate": plan, "approved_budget_micros": args.budget_micros,
        "manifest_sha256": manifest_sha, "expected_model_versions": versions,
        "runner_sha256": digest(Path(__file__).read_bytes()),
        "api_host": HOST, "api_version": API, "thinking_level": "LOW",
    }
    args.out.mkdir(exist_ok=True)
    sync_directory(args.out.parent)
    with (args.out / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        persist_config(args.out / "plan.json", config)
        receipts = args.out / "receipts"
        receipts.mkdir(exist_ok=True)
        sync_directory(args.out)
        completed = []
        pending = []
        attempts = plan["generation_attempts_per_prompt_model"]
        for p in prompts:
            for role in MODELS:
                payload = request_body(p, args.max_output_tokens)
                prior = latest_attempt(receipts, p, role, payload, versions[role], plan)
                if prior is not None and prior["http_status"] != 429:
                    check_terminal(prior)
                    completed.append(prior)
                elif prior is not None and (prior["attempt"] >= attempts
                                             or prior["retry_not_before_unix"] is None):
                    raise RuntimeError("Reserved 429 attempts or backoff window exhausted")
                else:
                    pending.append((p, role, payload, prior))

        # Apply the input guard to the full remaining workload before generating.
        work = []
        for p, role, payload, prior in pending:
            count = token_count(api_key, role, payload)
            if count > args.max_input_tokens:
                raise RuntimeError(f"{role} prompt {p.prompt_id} exceeds the registered input cap")
            work.append((p, role, payload, count, prior))
        for p, role, payload, count, prior in work:
            receipt = collect(p, role, payload, count, versions[role], receipts, plan, api_key, prior)
            check_terminal(receipt)
            completed.append(receipt)
        summary = {
            "complete_pairs": len(completed) // 2,
            "terminal_generations": len(completed),
            "empty_generations": sum(r["status"] != "ok" for r in completed),
            "estimated_terminal_usage_micros": sum(r["estimated_cost_micros"] for r in completed),
            "maximum_estimated_micros": plan["maximum_estimated_micros"],
        }
        persist_config(args.out / "summary.json", summary)
    return summary


def check_terminal(receipt):
    if receipt["http_status"] != 200 or "validation_error" in receipt:
        message = receipt.get("validation_error", f"HTTP {receipt['http_status']}")
        raise RuntimeError(f"Terminal generation requires review: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Estimate locally without network or key")
    mode.add_argument("--execute", action="store_true", help="Collect with an explicitly approved cap")
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--budget-micros", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pro-version", help="Exact observed modelVersion registered for Pro")
    parser.add_argument("--flash-version", help="Exact observed modelVersion registered for Flash")
    args = parser.parse_args()
    try:
        prompts, sha = read_manifest(args.manifest)
        plan = estimate(len(prompts), args.max_input_tokens, args.max_output_tokens, args.attempts)
        result = {**plan, "manifest_sha256": sha} if args.dry_run else run(args, prompts, sha, plan)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
