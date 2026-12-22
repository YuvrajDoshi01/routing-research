"""Offline safety checks for Gemini reservations and budget gating."""
from argparse import Namespace
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gemini_trial as trial


class GeminiBudgetTests(unittest.TestCase):
    def test_estimate_reserves_thinking_and_429_attempts(self):
        plan = trial.estimate(160, 4096, 1024, 3)
        self.assertEqual(plan["maximum_generation_attempts"], 960)
        self.assertEqual(plan["reserved_billable_output_tokens_per_attempt"], 66560)
        self.assertEqual(plan["maximum_estimated_micros"], 629_882_880)

    def test_low_budget_stops_before_key_lookup_or_network(self):
        args = Namespace(pro_version="pro-version", flash_version="flash-version",
                         out=Path("unused"), budget_micros=0)
        plan = trial.estimate(1, 20, 40, 1)
        with patch.object(trial, "request") as request:
            with self.assertRaisesRegex(ValueError, "exceeds the approved"):
                trial.run(args, [], "manifest", plan)
        request.assert_not_called()


class GeminiReceiptTests(unittest.TestCase):
    def setUp(self):
        self.prompt = trial.Prompt("row-1", "test", "Prompt")
        self.body = trial.request_body(self.prompt, 100)
        self.plan = trial.estimate(1, 50, 100, 2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def collect(self):
        return trial.collect(self.prompt, "pro", self.body, 9, "version", self.folder,
                             self.plan, "mock-key", None)

    def test_http_429_is_persisted_before_next_attempt(self):
        good = json.dumps({
            "modelVersion": "version",
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 7,
                              "thoughtsTokenCount": 11, "totalTokenCount": 27},
            "candidates": [{"content": {"parts": [{"text": "result"}]},
                            "finishReason": "STOP"}],
        }).encode()
        with patch.object(trial, "request", side_effect=[(429, "10", b"{}"),
                                                         (200, None, good)]) as request:
            with patch.object(trial.time, "sleep") as pause:
                result = self.collect()
        self.assertEqual(result["estimated_cost_micros"], 234)
        self.assertEqual(result["thinking_tokens"], 11)
        self.assertEqual(result["attempt"], 2)
        self.assertEqual(request.call_count, 2)
        self.assertGreater(pause.call_args.args[0], 9)
        self.assertEqual(trial.latest_attempt(self.folder, self.prompt, "pro", self.body,
                                             "version", self.plan), result)
        receipt = next(self.folder.glob("*.02.receipt.json"))
        receipt.write_text(json.dumps({**result, "estimated_cost_micros": 0}))
        with self.assertRaisesRegex(RuntimeError, "differs from the raw response"):
            trial.latest_attempt(self.folder, self.prompt, "pro", self.body, "version", self.plan)

    def test_ambiguous_request_blocks_resume(self):
        with patch.object(trial, "request", side_effect=TimeoutError) as request:
            with self.assertRaisesRegex(RuntimeError, "Ambiguous generation"):
                self.collect()
            with self.assertRaisesRegex(RuntimeError, "Unresolved generation reservation"):
                trial.latest_attempt(self.folder, self.prompt, "pro", self.body,
                                     "version", self.plan)
        request.assert_called_once()


if __name__ == "__main__":
    unittest.main()
