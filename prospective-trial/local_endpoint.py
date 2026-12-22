"""Pinned local GPU endpoint and append-once dispatch."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'research/data/local-models'
SERVER = MODEL_DIR / 'llama-b13368-vulkan/llama-b13368/llama-server'
SERVER_SHA = '83e9fb9dc312deff07f9fc13b8d1d1bba6c0f4831e0120f48ce020832ab2b006'
ARCHIVE_SHA = 'cf3808175fe69d93f2b5283a9585638603cb61a7b4e6bb7e03fc2f8994ebddd5'
TEMPLATE_SHA = '4e9918361c284a93880606d182d64da6a9fe97cdc1f5c5a78c1c8840444246fc'
FINGERPRINT = 'b13368-7b923e60a'
MODELS = {'reference': ('1.5b', '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'),
          'alternate': ('0.5b', '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db')}
FLAGS = ('--host', '127.0.0.1', '--ctx-size', '4096', '--threads', '4', '--threads-batch', '4',
         '--device', 'Vulkan1', '--n-gpu-layers', '99', '--parallel', '1', '--offline', '--no-webui',
         '--jinja', '--log-verbosity', '4')
DECODE = dict(max_tokens=128, temperature=0, seed=20261222, top_k=1, top_p=1, min_p=0,
              n=1, stream=False, cache_prompt=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def model_path(role):
    return MODEL_DIR / f'qwen2.5-{MODELS[role][0]}-instruct-q4_k_m.gguf'


def version(role):
    return f'qwen2.5-{MODELS[role][0]}-q4_k_m:{MODELS[role][1]}:{FINGERPRINT}:Vulkan1'


def verify_artifacts():
    pins = {SERVER: SERVER_SHA, MODEL_DIR / 'llama-b13368-bin-ubuntu-vulkan-x64.tar.gz': ARCHIVE_SHA}
    pins.update({model_path(role): model[1] for role, model in MODELS.items()})
    for path, expected in pins.items():
        if file_digest(path) != expected:
            raise ValueError(f'Unexpected SHA-256 for {path}')
    return {str(path): checksum for path, checksum in pins.items()}


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_once(path, value):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.pending-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(encode(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def http_request(port, route, payload=None, timeout=12):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        if payload is None:
            connection.request('GET', route)
        else:
            connection.request('POST', route, encode(payload), {'Content-Type': 'application/json'})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def checked_request(port, route, payload=None):
    status, raw = http_request(port, route, payload)
    if status != 200:
        raise RuntimeError(f'{route} returned HTTP {status}')
    return json.loads(raw)


@contextmanager
def server(role):
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    command = [str(SERVER), '--model', str(model_path(role)), '--port', str(port), *FLAGS]
    with tempfile.TemporaryDirectory(prefix='routing-local-endpoint-') as scratch:
        log_path = Path(scratch) / 'startup.log'
        with log_path.open('wb') as log:
            runner = subprocess.Popen(command, stdout=log, stderr=log, cwd=scratch)
            try:
                deadline = time.monotonic() + 90
                while runner.poll() is None and time.monotonic() < deadline:
                    try:
                        if checked_request(port, '/health').get('status') == 'ok':
                            break
                    except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                        pass
                    time.sleep(.2)
                else:
                    raise RuntimeError(f'{role} server failed to start: {log_path.read_text(errors="replace")[-2000:]}')
                props = checked_request(port, '/props')
                offload = re.search(r'offloaded (\d+)/(\d+) layers to GPU', log_path.read_text(errors='replace'))
                if (digest(props['chat_template'].encode()) != TEMPLATE_SHA
                    or props['default_generation_settings']['n_ctx'] != 4096
                    or not offload or offload[1] != offload[2] or int(offload[1]) == 0):
                    raise RuntimeError(f'{role} startup differs from the pinned context, template or GPU configuration')
                yield port, dict(command=command, offloaded_layers=int(offload[1]), chat_template_sha256=TEMPLATE_SHA)
            finally:
                if runner.poll() is None:
                    runner.terminate()
                    try:
                        runner.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        runner.kill()
                        runner.wait(timeout=10)


def preflight(port, messages):
    rendered = checked_request(port, '/apply-template', {'messages': messages})['prompt']
    tokens = checked_request(port, '/tokenize', {'content': rendered, 'add_special': True, 'parse_special': True})['tokens']
    if not 0 < len(tokens) <= 3968:
        raise ValueError('Rendered prompt exceeds the registered token budget')
    return len(tokens)


def call_paths(folder, prompt_id, role):
    key = digest(prompt_id.encode())
    return folder / f'{key}.{role}.started.json', folder / f'{key}.{role}.terminal.json'


def existing_call(folder, prompt_id, role, stage, messages):
    started, terminal = call_paths(folder, prompt_id, role)
    if not started.exists() and not terminal.exists():
        return None
    if not started.is_file() or not terminal.is_file():
        raise RuntimeError(f'Ambiguous call for {prompt_id}/{role}; halt without resending')
    expected = dict(prompt_id=prompt_id, role=role, stage=stage, endpoint_version=version(role),
                    request_sha256=digest(encode(dict(DECODE, messages=messages))))
    result = json.loads(terminal.read_bytes())
    reservation = json.loads(started.read_bytes())
    if any(result.get(k) != v or reservation.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f'Call configuration mismatch for {prompt_id}/{role}')
    if result.get('status') not in ('ok', 'failure') or digest(bytes.fromhex(result['raw_response_hex'])) != result['response_sha256']:
        raise RuntimeError(f'Terminal receipt mismatch for {prompt_id}/{role}')
    if result['status'] == 'ok':
        choice = json.loads(bytes.fromhex(result['raw_response_hex']))['choices'][0]
        if choice['message']['content'] != result['model_output']:
            raise RuntimeError(f'Parsed output mismatch for {prompt_id}/{role}')
    return result


def generate_once(folder, prompt_id, role, stage, messages, port, metadata, input_tokens):
    if not 0 < input_tokens <= 3968:
        raise ValueError('Rendered prompt exceeds the registered token budget')
    old = existing_call(folder, prompt_id, role, stage, messages)
    if old is not None:
        return old
    started, terminal = call_paths(folder, prompt_id, role)
    payload = dict(DECODE, messages=messages)
    reservation = dict(prompt_id=prompt_id, role=role, stage=stage, endpoint_version=version(role),
                       request_sha256=digest(encode(payload)), reserved_utc=now(), endpoint=metadata,
                       preflight_input_tokens=input_tokens)
    save_once(started, reservation)
    raw = b''
    result = dict(reservation, status='failure', model_output='', usage_available=False,
                  prompt_tokens=None, completion_tokens=None, cost_micros=0)
    begin = time.perf_counter_ns()
    try:
        status, raw = http_request(port, '/v1/chat/completions', payload, timeout=180)
        result['http_status'] = status
        if status != 200:
            raise ValueError(f'HTTP {status}')
        data = json.loads(raw)
        if data['system_fingerprint'] != FINGERPRINT or len(data['choices']) != 1:
            raise ValueError('Unexpected fingerprint or number of choices')
        usage = data['usage']
        prompt_tokens, completion_tokens = usage['prompt_tokens'], usage['completion_tokens']
        if (type(prompt_tokens) is not int or prompt_tokens != input_tokens
            or type(completion_tokens) is not int or not 0 <= completion_tokens <= 128):
            raise ValueError('Usage disagrees with preflight or completion limit')
        result.update(usage_available=True, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        choice = data['choices'][0]
        output, finish = choice['message']['content'], choice['finish_reason']
        if not isinstance(output, str) or finish not in ('stop', 'length'):
            raise ValueError('Invalid assistant content or completion reason')
        result.update(status='ok', model_output=output, finish_reason=finish)
    except (OSError, ValueError, TypeError, KeyError, IndexError, http.client.HTTPException) as error:
        result['failure'] = str(error) if type(error) is ValueError else type(error).__name__
    result.update(latency_ms=(time.perf_counter_ns() - begin) / 1e6, resolved_utc=now(),
                  raw_response_hex=raw.hex(), response_sha256=digest(raw))
    save_once(terminal, result)
    return result
