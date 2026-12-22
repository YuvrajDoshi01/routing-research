import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import local_endpoint as endpoint
import local_trial as runner


class DispatchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.messages = [{'role': 'user', 'content': 'synthetic smoke example'}]
        self.args = (self.folder, 'unique-id', 'reference', 'development', self.messages)

    def test_terminal_response_is_reused_without_a_second_request(self):
        raw = json.dumps(dict(system_fingerprint=endpoint.FINGERPRINT,
                              usage=dict(prompt_tokens=7, completion_tokens=2),
                              choices=[dict(message=dict(content='(A)'), finish_reason='stop')])).encode()
        started, _ = endpoint.call_paths(*self.args[:3])

        def request(port, route, payload, timeout):
            self.assertTrue(started.is_file())
            self.assertEqual(route, '/v1/chat/completions')
            self.assertEqual(payload['n'], 1)
            self.assertFalse(payload['cache_prompt'])
            return 200, raw

        with patch.object(endpoint, 'http_request', side_effect=request) as send:
            result = endpoint.generate_once(*self.args, 1, {}, 7)
            resumed = endpoint.generate_once(*self.args, 1, {}, 7)
        send.assert_called_once()
        self.assertEqual(result, resumed)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['response_sha256'], endpoint.digest(raw))
        self.assertEqual(bytes.fromhex(result['raw_response_hex']), raw)
        self.assertEqual(result['completion_tokens'], 2)
        self.assertEqual(result['cost_micros'], 0)

    def test_timeout_is_a_terminal_failure_with_unknown_usage(self):
        with patch.object(endpoint, 'http_request', side_effect=TimeoutError) as send:
            result = endpoint.generate_once(*self.args, 1, {}, 7)
            resumed = endpoint.generate_once(*self.args, 1, {}, 7)
        send.assert_called_once()
        self.assertEqual(result, resumed)
        self.assertEqual(result['status'], 'failure')
        self.assertIsNone(result['prompt_tokens'])
        self.assertIsNone(result['completion_tokens'])

    def test_ambiguous_reservation_halts_without_resending(self):
        started, terminal = endpoint.call_paths(*self.args[:3])
        endpoint.save_once(started, {})
        with patch.object(endpoint, 'http_request') as send:
            with self.assertRaisesRegex(RuntimeError, 'Ambiguous'):
                endpoint.generate_once(*self.args, 1, {}, 7)
        send.assert_not_called()
        self.assertFalse(terminal.exists())

    def test_context_rejects_before_creating_a_ledger_entry(self):
        with patch.object(endpoint, 'http_request') as send:
            with self.assertRaisesRegex(ValueError, 'token budget'):
                endpoint.generate_once(*self.args, 1, {}, 3969)
        send.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [])


class WorkflowTests(unittest.TestCase):
    @staticmethod
    def cohort():
        return {stage: [dict(prompt_id=f'{stage}-{i}', prompt=f'Synthetic {stage} row {i}')
                        for i in range(2 * size)] for stage, size in runner.SIZES.items()}

    def test_dry_run_reports_cap_without_opening_a_server(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            stdout = io.StringIO()
            with (patch.object(runner, 'OUTPUT', output),
                  patch.object(runner, 'load_cohort', return_value=self.cohort()),
                  patch.object(endpoint, 'verify_artifacts', return_value={}),
                  patch.object(endpoint, 'server') as server,
                  patch.object(sys, 'argv', ['local_trial.py', '--dry-run']),
                  contextlib.redirect_stdout(stdout)):
                runner.main()
            server.assert_not_called()
            self.assertFalse(output.exists())
            report = json.loads(stdout.getvalue())
            self.assertEqual(report['stages'], dict(development=320, pilot=120, evaluation=320))
            self.assertEqual(report['max_generation_calls'], 760)
            self.assertEqual(report['max_api_spend_micros'], 0)

    def test_extraneous_call_reservation_blocks_the_run(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            calls = runner.initialize(output, self.cohort(), {})
            (calls / 'outside-cohort.started.json').touch()
            with self.assertRaisesRegex(RuntimeError, 'approved cohort and cap'):
                runner.initialize(output, self.cohort(), {})

    def test_grading_rejects_explanations_and_terminal_failures(self):
        rows = [dict(prompt_id='b', task='boolean_expressions', target_json=b'"(A)"'),
                dict(prompt_id='a', task='multistep_arithmetic', target_json=b'"-42"')]
        calls = {'b': {'reference': dict(status='ok', model_output='(A)\n'),
                       'alternate': dict(status='ok', model_output='The answer is (A).')},
                 'a': {'reference': dict(status='failure', model_output='-42'),
                       'alternate': dict(status='ok', model_output=' -042 ')}}
        self.assertEqual(runner.grade(rows, calls),
                         {'b': dict(reference=1, alternate=0), 'a': dict(reference=0, alternate=1)})

    def test_registration_fixes_census_and_matches_ordering_on_resume(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            history = folder / 'history.txt'
            history.write_text('0' * 64 + '\n')
            rows = [dict(prompt_id=f'{task}-{i}', task=task, prompt=f'Synthetic {task} {i}',
                         source_id='fixture', incumbent_score=i, candidate_score=-i)
                    for task in runner.SOURCES for i in range(80)]
            args = (folder, rows, {}, {}, {}, history)
            path, lock, registration = runner.prepare_freeze(*args)
            self.assertEqual(endpoint.file_digest(path), registration['lock_sha256'])
            self.assertEqual(lock['assignments'], runner.fixed_assignments(rows))
            self.assertEqual(lock['alternate_calls'], 80)
            self.assertTrue(all(p['audited'] == p['disagreements'] == 80 for p in lock['populations'].values()))
            self.assertEqual(runner.prepare_freeze(*args), (path, lock, registration))
