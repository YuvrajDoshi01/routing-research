import unittest

from local_metrics import summarize


def call(latency, tokens, *, status="ok", cost=0):
    return {
        "status": status,
        "latency_ms": latency,
        "prompt_tokens": tokens,
        "completion_tokens": 0,
        "cost_micros": cost,
    }


class LocalMetricsTest(unittest.TestCase):
    def setUp(self):
        self.calls = {
            "p1": {"reference": call(10, 10), "alternate": call(4, 5, status="failure")},
            "p2": {"reference": call(20, 20), "alternate": call(6, 10)},
            "p3": {"reference": call(30, 30), "alternate": call(8, 15)},
        }
        self.grades = {
            "p1": {"reference": 1, "alternate": 0},
            "p2": {"reference": 0, "alternate": 1},
            "p3": {"reference": 1, "alternate": 0},
        }
        self.assignments = {
            "incumbent": {"p1": "reference", "p2": "alternate", "p3": "reference"},
            "candidate": dict.fromkeys(self.calls, "alternate"),
        }
        self.tasks = {"p1": "a", "p2": "a", "p3": "b"}

    def report(self):
        return summarize(
            self.calls,
            self.grades,
            self.assignments,
            self.tasks,
            routing_ms={"p1": 100, "p2": 200, "p3": 300},
        )

    def test_paired_counts_and_task_weighted_accuracy(self):
        report = self.report()
        overall = report["overall"]
        reference = overall["reference"]
        candidate = overall["candidate"]
        self.assertEqual((reference["successes"], reference["accuracy"]), (2, 0.75))
        self.assertEqual((candidate["successes"], candidate["accuracy"]), (1, 0.25))
        self.assertEqual(candidate["vs_reference"]["losses"], 2)
        self.assertEqual(candidate["vs_reference"]["rescues"], 1)
        self.assertEqual(
            candidate["vs_reference"]["accuracy_contrast"],
            {"point": -0.5, "lower": -0.5, "upper": -0.5},
        )
        self.assertAlmostEqual(candidate["retention_vs_reference"]["point"], 1 / 3)
        self.assertEqual(overall["candidate_vs_incumbent"]["losses"], 2)
        self.assertEqual(overall["candidate_vs_incumbent"]["rescues"], 0)
        self.assertEqual(
            overall["candidate_vs_incumbent"]["accuracy_contrast"]["point"], -0.75
        )
        task = report["by_task"]["a"]["candidate"]
        self.assertEqual(task["vs_reference"]["losses"], 1)
        self.assertEqual(task["vs_reference"]["rescues"], 1)

    def test_latency_and_tokens_distinguish_actual_calls_and_replay(self):
        overall = self.report()["overall"]
        candidate = overall["candidate"]
        latency = candidate["endpoint_latency"]
        self.assertEqual((latency["p50_ms"], latency["p95_ms"]), (6, 8))
        self.assertEqual(latency["measured_failed_calls"], 1)
        self.assertEqual(candidate["failures"], 1)
        self.assertEqual(overall["routing_score_latency"]["p50_ms"], 200)
        self.assertEqual(candidate["tokens"]["total"], 30)
        self.assertEqual(candidate["token_savings_vs_reference"], 0.5)
        self.assertEqual(overall["actual_paired_calls"]["calls"], 6)
        self.assertEqual(overall["actual_paired_calls"]["tokens"]["total"], 90)

    def test_incomplete_measurements_preserve_counts_and_withhold_savings(self):
        alternate = self.calls["p1"]["alternate"]
        alternate["completion_tokens"] = None
        alternate["latency_ms"] = None
        alternate["cost_micros"] = None
        candidate = self.report()["overall"]["candidate"]
        self.assertEqual(candidate["tokens"]["measured_calls"], 2)
        self.assertEqual(candidate["tokens"]["measured_total"], 25)
        self.assertIsNone(candidate["tokens"]["total"])
        self.assertIsNone(candidate["token_savings_vs_reference"])
        self.assertIsNone(candidate["cost_micros"]["total"])
        self.assertEqual(candidate["endpoint_latency"]["measured_calls"], 2)
        self.assertEqual(candidate["endpoint_latency"]["measured_failed_calls"], 0)
        self.assertEqual(candidate["failures"], 1)

    def test_zero_denominators_leave_relative_metrics_undefined(self):
        for prompt_id, calls in self.calls.items():
            self.grades[prompt_id]["reference"] = 0
            calls["reference"]["prompt_tokens"] = 0
        candidate = self.report()["overall"]["candidate"]
        self.assertIsNone(candidate["retention_vs_reference"])
        self.assertIsNone(candidate["token_savings_vs_reference"])
        self.assertEqual(candidate["cost_micros"]["total"], 0)
        self.assertIsNone(candidate["cost_savings_vs_reference"])

    def test_missing_assignment_and_passing_failure_are_rejected(self):
        self.grades["p1"]["alternate"] = 1
        with self.assertRaisesRegex(ValueError, "failed call"):
            self.report()
        self.grades["p1"]["alternate"] = 0
        del self.assignments["candidate"]["p1"]
        with self.assertRaisesRegex(ValueError, "candidate assignments"):
            self.report()


if __name__ == "__main__":
    unittest.main()
