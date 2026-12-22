"""Offline development, pilot and confirmatory trial on pinned Qwen endpoints."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import re
import time

import local_endpoint as endpoint
from trial import canonicalize

DATA = endpoint.ROOT / 'research/data/bbeh'
OUTPUT = DATA / 'local-trial-20261222'
INVENTORY = Path(__file__).with_name('cohort-inventory.csv')
HISTORY = DATA / 'historical-prompt-hashes.txt'
INVENTORY_SHA = 'cb4a68fe8a07277353b26ede57b3c55efc9f1f9b935bab11002d0ecfc8e49d46'
HISTORY_SHA = 'd3335955aa920765ff71090fe5dc301e08ee9f4877be129636d817328f0dad15'
SOURCES = {'boolean_expressions': '49e763f10dbea048be56036c8cbf2a6d0bb735235e3806b50809a1addb57eee2',
           'multistep_arithmetic': '47207086cd2afe74df9968172d24134c82af8c666144092f04e4c1ebad8cf3d2'}
SIZES = {'development': 80, 'pilot': 30, 'evaluation': 80}
ROLES = ('reference', 'alternate')
MAX_CALLS = 760
ROW = re.compile(rb'"input"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"target"\s*:\s*("(?:[^"\\]|\\.)*")')
HEADER = ['task', 'source_row', 'prompt_sha256', 'family_sha256', 'cohort']
INSTRUCTION = ('Return only the final answer. For a multiple-choice problem, return the uppercase '
               'answer option in parentheses, such as (A). For an arithmetic problem, return only '
               'the signed decimal integer.\n\n')


def payload(path, expected):
    data = path.read_bytes()
    if endpoint.digest(data) != expected:
        raise ValueError(f'SHA-256 mismatch for {path}')
    return data


def load_cohort():
    sources = {}
    for task, checksum in SOURCES.items():
        data = payload(DATA / f'bbeh_{task}.json', checksum)
        rows = [(json.loads(match[1]), match[2]) for match in ROW.finditer(data)]
        if len(rows) != 200:
            raise ValueError(f'Unexpected official row count for {task}')
        sources[task] = rows
    history = set(payload(HISTORY, HISTORY_SHA).decode().splitlines())
    if not history or not all(re.fullmatch(r'[0-9a-f]{64}', key) for key in history):
        raise ValueError('Malformed canonical history inventory')
    inventory = csv.DictReader(io.StringIO(payload(INVENTORY, INVENTORY_SHA).decode(), newline=''))
    if inventory.fieldnames != HEADER:
        raise ValueError('Unexpected cohort CSV header')
    selected = {stage: [] for stage in SIZES}
    seen, families = set(), {}
    counts = Counter()
    for row in inventory:
        task, prompt_id, family, split = (row[k] for k in ('task', 'prompt_sha256', 'family_sha256', 'cohort'))
        if task not in sources or split not in (*SIZES, 'reserve') or prompt_id in seen:
            raise ValueError('Duplicate or unknown task, prompt or split in cohort')
        seen.add(prompt_id)
        position = int(row['source_row'])
        options = [(index, prompt, target) for index in (position - 1, position)
                   if 0 <= index < len(sources[task]) for prompt, target in [sources[task][index]]
                   if endpoint.digest(canonicalize(prompt).encode()) == prompt_id]
        if len(options) != 1 or not re.fullmatch(r'[0-9a-f]{64}', family):
            raise ValueError(f'Cohort source row or family hash is unverified for {task}/{position}')
        index, prompt, target_json = options[0]
        if split == 'reserve':
            continue
        if prompt_id in history or families.setdefault(family, split) != split:
            raise ValueError('Selected cohort overlaps history or crosses prompt families')
        selected[split].append(dict(prompt_id=prompt_id, task=task, prompt=prompt,
                                    source_id=f'bbeh/{task}/{index + 1}', target_json=target_json))
        counts[split, task] += 1
    if len(seen) != 400 or counts != Counter({(s, t): n for s, n in SIZES.items() for t in SOURCES}):
        raise ValueError('Cohort counts differ from the registered 400-source, 380-selected design')
    return selected


def messages(row):
    return [{'role': 'user', 'content': INSTRUCTION + row['prompt']}]


def immutable(path, content):
    if path.exists():
        if path.read_bytes() != endpoint.encode(content):
            raise RuntimeError(f'Registered artifact differs on resume: {path.name}')
    else:
        endpoint.save_once(path, content)


@contextmanager
def exclusive_run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    endpoint.sync_directory(folder.parent)
    with (folder / '.exclusive').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def initialize(folder, cohort, artifacts):
    immutable(folder / 'collection-protocol.json', {
        'cohort_sha256': INVENTORY_SHA, 'history_sha256': HISTORY_SHA, 'source_sha256': SOURCES,
        'endpoint_code_sha256': endpoint.file_digest(Path(endpoint.__file__)),
        'artifact_sha256': artifacts, 'stage_sizes_per_task': SIZES, 'max_generation_calls': MAX_CALLS,
        'decoding': endpoint.DECODE, 'server_flags': endpoint.FLAGS, 'instruction': INSTRUCTION,
        'api_spend_cap_micros': 0, 'retry_count': 0,
    })
    calls = folder / 'calls'
    calls.mkdir(exist_ok=True)
    endpoint.sync_directory(folder)
    allowed = set()
    for stage, rows in cohort.items():
        for row in rows:
            for role in ROLES:
                allowed.update(endpoint.call_paths(calls, row['prompt_id'], role))
                endpoint.existing_call(calls, row['prompt_id'], role, stage, messages(row))
    if len(allowed) != 2 * MAX_CALLS or set(calls.glob('*.json')) - allowed:
        raise RuntimeError('Call ledger violates the approved cohort and cap')
    return calls


def collect(calls_dir, rows, stage):
    output = {row['prompt_id']: {} for row in rows}
    for role in ROLES:
        pending = []
        for row in rows:
            key = row['prompt_id']
            existing = endpoint.existing_call(calls_dir, key, role, stage, messages(row))
            if existing is None:
                pending.append(row)
            else:
                output[key][role] = existing
        if not pending:
            continue
        with endpoint.server(role) as (port, metadata):
            counts = [endpoint.preflight(port, messages(row)) for row in pending]
            for index, (row, tokens) in enumerate(zip(pending, counts), 1):
                key = row['prompt_id']
                output[key][role] = endpoint.generate_once(
                    calls_dir, key, role, stage, messages(row), port, metadata, tokens)
                if index % 10 == 0 or index == len(pending):
                    print(f'{stage} {role}: {index}/{len(pending)} newly resolved', flush=True)
    return output


def grade(rows, calls):
    grades = {}
    for row in rows:
        key = row['prompt_id']
        truth = json.loads(row['target_json'])
        boolean = row['task'] == 'boolean_expressions'
        pattern = r'\([A-E]\)' if boolean else r'[+-]?[0-9]+'
        if re.fullmatch(pattern, truth) is None:
            raise ValueError(f'Official target does not match the grading contract for {key}')
        pair = {}
        for role, call in calls[key].items():
            answer = call['model_output'].strip()
            valid = call['status'] == 'ok' and re.fullmatch(pattern, answer) is not None
            pair[role] = int(bool(valid and (answer == truth if boolean else int(answer) == int(truth))))
        grades[key] = pair
    return grades


def fit_rankers(rows, grades):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    models, artifact = {}, {}
    for task in SOURCES:
        group = [row for row in rows if row['task'] == task]
        pairs = [grades[row['prompt_id']] for row in group]
        vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2, max_features=50000)
        design = vectorizer.fit_transform([row['prompt'] for row in group])
        labels = {'incumbent': [g['reference'] - g['alternate'] for g in pairs],
                  'candidate': [int(g['reference'] > g['alternate']) for g in pairs]}
        rankers = {arm: Ridge(alpha=1.0, solver='lsqr').fit(design, target)
                   for arm, target in labels.items()}
        models[task] = vectorizer, rankers
        artifact[task] = {
            'development_prompt_ids': [row['prompt_id'] for row in group],
            'vectorizer': {'analyzer': 'char', 'ngram_range': [3, 5], 'min_df': 2, 'max_features': 50000,
                           'lowercase': True, 'norm': 'l2',
                           'vocabulary': {k: int(v) for k, v in vectorizer.vocabulary_.items()},
                           'idf': vectorizer.idf_.tolist()},
            'rankers': {arm: {'alpha': 1.0, 'solver': 'lsqr', 'intercept': float(model.intercept_),
                              'coefficients': model.coef_.tolist()}
                        for arm, model in rankers.items()},
        }
    return models, artifact


def score_rows(rows, models):
    manifest, elapsed_ms = [], {}
    for row in rows:
        vectorizer, rankers = models[row['task']]
        start = time.perf_counter_ns()
        features = vectorizer.transform([row['prompt']])
        scores = {arm + '_score': float(model.predict(features)[0]) for arm, model in rankers.items()}
        elapsed_ms[row['prompt_id']] = (time.perf_counter_ns() - start) / 1e6
        manifest.append({k: row[k] for k in ('prompt_id', 'task', 'prompt', 'source_id')} | scores)
    return manifest, elapsed_ms


def fixed_assignments(manifest):
    out = {}
    for arm in ('incumbent', 'candidate'):
        ordered = sorted(manifest, key=lambda row: (row[arm + '_score'], row['prompt_id']))
        selected = {row['prompt_id'] for row in ordered[:len(ordered) // 2]}
        out[arm] = {row['prompt_id']: ('alternate' if row['prompt_id'] in selected else 'reference')
                    for row in manifest}
    return out


def pilot_diagnostics(manifest, grades):
    assignments = fixed_assignments(manifest)
    counts = {task: dict(total=0, disagreements=0, candidate_wins=0, candidate_losses=0, ties=0)
              for task in SOURCES}
    for row in manifest:
        key = row['prompt_id']
        count = counts[row['task']]
        count['total'] += 1
        incumbent, candidate = (assignments[arm][key] for arm in ('incumbent', 'candidate'))
        if incumbent != candidate:
            count['disagreements'] += 1
            delta = grades[key][candidate] - grades[key][incumbent]
            count[{1: 'candidate_wins', -1: 'candidate_losses', 0: 'ties'}[delta]] += 1
    return counts


def immutable_bytes(path, content):
    if not path.exists():
        with path.open('xb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        endpoint.sync_directory(path.parent)
    if path.read_bytes() != content:
        raise RuntimeError(f'Registered artifact differs on resume: {path.name}')


def merge_history(folder, cohort):
    existing = set(payload(HISTORY, HISTORY_SHA).decode().splitlines())
    used = {row['prompt_id'] for stage in ('development', 'pilot') for row in cohort[stage]}
    if len(used) != 220 or used & existing:
        raise RuntimeError('Development or pilot overlaps the historical inventory')
    if used & {row['prompt_id'] for row in cohort['evaluation']}:
        raise RuntimeError('Evaluation overlaps development or pilot')
    history_path = folder / 'freeze-history.txt'
    immutable_bytes(history_path, ('\n'.join(sorted(existing | used)) + '\n').encode())
    return history_path


def write_cost_ledger(folder, all_calls):
    from cost import COST_COLUMNS

    pairs = {}
    for call in all_calls:
        if type(call['cost_micros']) is not int or call['cost_micros'] != 0:
            raise RuntimeError('The local trial incurred a charge outside its registered cap')
        key = call['stage'], call['prompt_id']
        pair = pairs.setdefault(key, {})
        if call['role'] in pair:
            raise RuntimeError(f'Duplicate endpoint receipt for {key}')
        pair[call['role']] = call['cost_micros']
    ledger = io.StringIO(newline='')
    writer = csv.DictWriter(ledger, fieldnames=['stage', 'prompt_id', *COST_COLUMNS, 'cost_trial_other_micros'])
    writer.writeheader()
    for (stage, key), roles in sorted(pairs.items()):
        if set(roles) != set(ROLES):
            raise RuntimeError(f'Incomplete cost ledger for {key}')
        row = dict.fromkeys((*COST_COLUMNS, 'cost_trial_other_micros'), 0)
        for role in ROLES:
            row[f'cost_{role}_micros'] = roles[role]
            row[f'cost_audit_{role}_micros'] = roles[role]
        writer.writerow(dict(row, stage=stage, prompt_id=key))
    immutable_bytes(folder / 'local-api-cost-ledger.csv', ledger.getvalue().encode())


def prepare_freeze(folder, manifest, rankers, pilot, model_artifacts, history_path):
    from trial import freeze, write_lock

    history_sha = endpoint.file_digest(history_path)
    immutable(folder / 'rankers.json', rankers)
    immutable(folder / 'judge.json', {
        'boolean': 'only an exact ASCII option token (A) through (E) after trimming',
        'arithmetic': 'only an ASCII signed decimal integer equal to the target after trimming',
        'failure_grade': 0, 'source_sha256': SOURCES,
    })
    immutable(folder / 'sampling.json', {
        'inventory_sha256': INVENTORY_SHA, 'history_sha256': HISTORY_SHA,
        'pilot': pilot, 'freeze_history_sha256': history_sha, 'evaluation_rule': 'census of assignment disagreements in each fixed task',
        'audit_n': {task: 80 for task in SOURCES},
    })
    immutable(folder / 'runner.json', {
        'weight_and_runtime_sha256': model_artifacts, 'decoder': endpoint.DECODE,
        'template_sha256': endpoint.TEMPLATE_SHA, 'server_flags': endpoint.FLAGS,
        'runner_code_sha256': endpoint.file_digest(Path(__file__)),
        'endpoint_code_sha256': endpoint.file_digest(Path(endpoint.__file__)),
        'instructions': INSTRUCTION, 'max_rendered_input_tokens': 3968, 'retry_count': 0,
    })
    plan = dict(trial_id='qwen-bbeh-local-20261222', synthetic=False, alpha=.05, margin_pp=1,
                offload_numerator=1, offload_denominator=2, compare_cost=False,
                endpoints={role: endpoint.version(role) for role in ROLES},
                tasks={task: dict(n=80, audit_n=80, weight=.5) for task in SOURCES},
                artifacts={name: name + '.json' for name in ('rankers', 'judge', 'sampling', 'runner')})
    plan_path = folder / 'plan.json'
    immutable(plan_path, plan)
    manifest_path = folder / 'evaluation-manifest.csv'
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(manifest[0]))
    writer.writeheader()
    writer.writerows(manifest)
    expected = buffer.getvalue().encode()
    if not manifest_path.exists():
        with manifest_path.open('xb') as stream:
            stream.write(expected)
            stream.flush()
            os.fsync(stream.fileno())
        endpoint.sync_directory(folder)
    if manifest_path.read_bytes() != expected:
        raise RuntimeError('Evaluation manifest differs from the registered input')
    lock_dir = folder / 'frozen'
    lock_path = lock_dir / 'lock.json'
    audit_path = lock_dir / 'audit_ids.csv'
    registration_path = folder / 'evaluation-registration.json'
    if registration_path.exists():
        registration = json.loads(registration_path.read_bytes())
        if (registration['lock_sha256'] != endpoint.file_digest(lock_path)
            or registration['audit_ids_sha256'] != endpoint.file_digest(audit_path)):
            raise RuntimeError('Evaluation lock or audit IDs differ from the registration')
        lock = json.loads(lock_path.read_bytes())
        if (lock['plan'] != plan or lock['manifest_sha256'] != endpoint.digest(expected)
            or lock['source_index_sha256'] != history_sha
            or any(endpoint.file_digest(folder / artifact['path']) != artifact['sha256']
                   for artifact in lock['artifacts'].values())
            or any(endpoint.file_digest(Path(__file__).with_name(name)) != checksum
                   for name, checksum in lock['toolchain'].items())):
            raise RuntimeError('Registered evaluation inputs or toolchain changed')
    else:
        if lock_path.exists() or audit_path.exists():
            raise RuntimeError('Ambiguous unpublished evaluation lock; halt before evaluation')
        lock = freeze(plan_path, manifest_path, history_path)
        if any(p['audited'] != p['disagreements'] for p in lock['populations'].values()):
            raise RuntimeError('The requested audit does not census all disagreements')
        lock_digest = write_lock(lock_dir, lock)
        for path in (lock_path, audit_path):
            with path.open('rb') as stream:
                    os.fsync(stream.fileno())
        endpoint.sync_directory(lock_dir)
        endpoint.sync_directory(folder)
        registration = dict(registered_utc=endpoint.now(), lock_sha256=lock_digest,
                            audit_ids_sha256=endpoint.file_digest(audit_path),
                            decision_rule='pooled superiority and every task noninferiority',
                            populations=lock['populations'])
        endpoint.save_once(registration_path, registration)
    if lock['assignments'] != fixed_assignments(manifest):
        raise RuntimeError('Evaluation assignments differ from deterministic score ordering')
    return lock_path, lock, registration


def final_report(folder, cohort, evaluation, grades, lock_path, lock, registration, routing_ms):
    from local_metrics import summarize
    from trial import analyze

    receipts = [{k: call[k] for k in ('prompt_id', 'role', 'endpoint_version', 'status', 'response_sha256')}
                for pair in evaluation.values() for call in pair.values()]
    audit = [dict(prompt_id=row['prompt_id'], reference_correct=grades[row['prompt_id']]['reference'],
                  alternate_correct=grades[row['prompt_id']]['alternate']) for row in lock['audit_rows']]
    immutable(folder / 'evaluation-receipts.json', receipts)
    immutable(folder / 'evaluation-audit-scores.json', audit)
    immutable(folder / 'evaluation-paired-grades.json', grades)
    decision = analyze(lock_path, registration['lock_sha256'], audit, receipts)
    tasks = {row['prompt_id']: row['task'] for row in cohort['evaluation']}
    profile = summarize(evaluation, grades, lock['assignments'], tasks, routing_ms=routing_ms, alpha=.05)
    all_calls = [json.loads(path.read_bytes()) for path in (folder / 'calls').glob('*.terminal.json')]
    if len(all_calls) != MAX_CALLS:
        raise RuntimeError('Final terminal-call count does not match the approved budget')
    write_cost_ledger(folder, all_calls)
    costs = {s: {'generation_calls': sum(call['stage'] == s for call in all_calls),
                 'actual_api_cost_micros': sum(call['cost_micros'] for call in all_calls if call['stage'] == s),
                 'terminal_failures': sum(call['stage'] == s and call['status'] == 'failure' for call in all_calls)}
             for s in SIZES}
    report = dict(registration=registration, frozen_trial=decision, profile=profile, local_usage=costs,
                  routing_scoring_ms_per_prompt=routing_ms, routing_scoring_total_ms=sum(routing_ms.values()),
                  cost_scope='Local compute incurred zero API charges. Electricity and hardware costs are excluded.',
                  scope='Fixed evaluation batch with census of disagreements.')
    immutable(folder / 'report.json', report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--development-only', action='store_true')
    args = parser.parse_args()
    cohort = load_cohort()
    artifacts = endpoint.verify_artifacts()
    if args.dry_run:
        print(json.dumps(dict(output=str(OUTPUT), max_api_spend_micros=0,
                              stages={stage: 2 * len(rows) for stage, rows in cohort.items()},
                              max_generation_calls=MAX_CALLS, retry_count=0,
                              max_input_tokens_per_call=3968,
                              max_completion_tokens_per_call=128,
                              max_input_tokens=MAX_CALLS * 3968,
                              max_completion_tokens=MAX_CALLS * 128,
                              max_combined_tokens=MAX_CALLS * (3968 + 128)), indent=2))
        return
    with exclusive_run(OUTPUT):
        calls = initialize(OUTPUT, cohort, artifacts)
        development = collect(calls, cohort['development'], 'development')
        dev_grades = grade(cohort['development'], development)
        immutable(OUTPUT / 'development-grades.json', dev_grades)
        if args.development_only:
            return
        models, rankers = fit_rankers(cohort['development'], dev_grades)
        pilot_manifest, _ = score_rows(cohort['pilot'], models)
        immutable(OUTPUT / 'pilot-routing.json', {
            'scores': [{key: row[key] for key in (
                'prompt_id', 'task', 'incumbent_score', 'candidate_score'
            )} for row in pilot_manifest],
            'assignments': fixed_assignments(pilot_manifest),
        })
        pilot_calls = collect(calls, cohort['pilot'], 'pilot')
        pilot_grades = grade(cohort['pilot'], pilot_calls)
        immutable(OUTPUT / 'pilot-grades.json', pilot_grades)
        pilot = pilot_diagnostics(pilot_manifest, pilot_grades)
        immutable(OUTPUT / 'pilot-diagnostics.json', pilot)
        eval_manifest, routing_ms = score_rows(cohort['evaluation'], models)
        timings_path = OUTPUT / 'routing-times.json'
        if timings_path.exists():
            routing_ms = json.loads(timings_path.read_bytes())
        else:
            endpoint.save_once(timings_path, routing_ms)
        history_path = merge_history(OUTPUT, cohort)
        lock_path, lock, registration = prepare_freeze(OUTPUT, eval_manifest, rankers, pilot, artifacts, history_path)
        evaluation = collect(calls, cohort['evaluation'], 'evaluation')
        eval_grades = grade(cohort['evaluation'], evaluation)
        final_report(OUTPUT, cohort, evaluation, eval_grades, lock_path, lock, registration, routing_ms)


if __name__ == '__main__':
    main()
