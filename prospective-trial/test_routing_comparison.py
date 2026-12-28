import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from fractions import Fraction

from local_endpoint import file_digest
from split_audit import build_lock

from routing_comparison import (
    development_task_gains,
    matched_random,
    quota_comparison,
    routellm_scores,
)


class RoutingComparisonTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"prompt_id": key, "task": task, "incumbent_score": signed, "candidate_score": gross}
            for key, task, signed, gross in [
                ("a", "math", 1, 3), ("b", "math", 2, 4), ("c", "math", 3, 1),
                ("d", "logic", 4, 2), ("e", "logic", 5, 5),
            ]
        ]
        self.grades = {
            key: {"reference": ref, "alternate": alt}
            for key, ref, alt in [("a", 1, 0), ("b", 1, 1), ("c", 0, 1), ("d", 0, 1), ("e", 1, 0)]
        }
        self.weights = {"math": 0.75, "logic": 0.25}
        self.assignments = {
            policy: {
                key: ("alternate" if key in chosen else "reference")
                for key in self.grades
            }
            for policy, chosen in [("incumbent", "ab"), ("candidate", "cd")]
        }

    def test_exact_moments_match_enumeration(self):
        frozen = self.assignments["candidate"]
        result = matched_random(self.rows, self.grades, self.weights, frozen)["matched_random"]
        math_accuracies, logic_accuracies, accuracies = [], [], []
        for math, logic in itertools.product("abc", "de"):
            selected = (math, logic)
            earned = {
                key: pair["alternate" if key in selected else "reference"]
                for key, pair in self.grades.items()
            }
            math_accuracy = Fraction(sum(earned[key] for key in "abc"), 3)
            logic_accuracy = Fraction(sum(earned[key] for key in "de"), 2)
            math_accuracies.append(math_accuracy)
            logic_accuracies.append(logic_accuracy)
            accuracies.append(Fraction(3, 4) * math_accuracy + Fraction(1, 4) * logic_accuracy)
        for observed, values in (
            (result, accuracies), (result["per_task"]["math"], math_accuracies),
            (result["per_task"]["logic"], logic_accuracies),
        ):
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            self.assertEqual(Fraction(observed["accuracy_exact_fraction"]), mean)
            self.assertEqual(Fraction(observed["allocation_variance_exact_fraction"]), variance)

    def test_cross_preserves_frozen_policies_and_matches_headline_task_quotas(self):
        development = [
            {"prompt_id": "dev-math", "task": "math"},
            {"prompt_id": "dev-logic", "task": "logic"},
        ]
        dev_grades = {
            key: {"reference": 1, "alternate": 0}
            for key in ("dev-math", "dev-logic")
        }
        # Logic has the same per-prompt loss and smaller weighted loss per alternate call.
        result = quota_comparison(
            self.rows, self.grades, self.weights, self.assignments,
            development_task_gains(development, dev_grades), dict.fromkeys(self.grades, 0.5),
        )
        details = result["details"]
        self.assertEqual({point["quota"] for point in result["points"]}, {2})
        self.assertEqual({point["quota_share"] for point in result["points"]}, {0.4})
        self.assertEqual(
            details["comparison_policies"]["task_only"]["alternate_calls_by_task"],
            {"math": 0, "logic": 2},
        )
        for name, policy in details["comparison_policies"].items():
            if name != "task_only":
                self.assertEqual(policy["alternate_calls_by_task"], {"math": 2, "logic": 0})
        crossed = details["crossed_accuracy_by_quota_source_then_ranking"]
        self.assertEqual(crossed["signed"]["signed"]["correct"], 2)
        self.assertEqual(crossed["gross"]["gross"]["correct"], 5)
        self.assertEqual(crossed["signed"]["gross"]["correct"], 3)
        self.assertEqual(crossed["gross"]["signed"]["correct"], 3)
        self.assertEqual(details["comparison_policies"]["quota_oracle"]["correct"], 4)
        self.assertEqual(
            details["frozen_policies_with_own_matched_random"]["gross"]["matched_random"]
            ["alternate_calls_by_task"], {"math": 1, "logic": 1},
        )

    def test_sw_adaptation_prefers_reference_near_reference_wins(self):
        development = [
            {"prompt_id": str(i), "task": "math", "prompt": prompt}
            for i, prompt in enumerate(("alpha prime", "alpha prime", "bravo delta", "bravo delta"))
        ]
        grades = {
            row["prompt_id"]: {"reference": int(i < 2), "alternate": int(i >= 2)}
            for i, row in enumerate(development)
        }
        evaluation = [
            {"prompt_id": "first", "task": "math", "prompt": "alpha prime"},
            {"prompt_id": "second", "task": "math", "prompt": "bravo delta"},
            {"prompt_id": "out-of-vocabulary", "task": "math", "prompt": "xyz"},
        ]
        scores = routellm_scores(development, grades, evaluation)
        self.assertGreater(scores["first"], 0.5)
        self.assertLess(scores["second"], 0.5)
        self.assertEqual(scores["out-of-vocabulary"], 0.5)


    def test_replication_lock_cli_uses_equal_weights_and_checks_registered_digest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {name: root / f"{name}.csv" for name in ("development", "pilot", "evaluation")}
            paths["development"].write_text("prompt_id,task,prompt,score\ndev,math,blueberry,0\n")
            paths["pilot"].write_text("prompt_id,task,prompt,score\npilot,math,whimsical,0\n")
            paths["evaluation"].write_text(
                "prompt_id,task,prompt,score\n"
                "a,math,quartz,0\nb,math,cider,1\n"
                "c,logic,timber,0\nd,logic,saffron,1\n"
                "e,science,jigsaw,0\nf,science,bucket,1\n"
            )
            artifact = {"path": "development.csv", "sha256": file_digest(paths["development"])}
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "trial_id": "synthetic-replication",
                "endpoint_versions": {"reference": "reference-v1", "alternate": "alternate-v1"},
                "grader_version": "grader-v1",
                "score_column": "score",
                "tasks": {task: {"n": 2, "alternate_calls": 1} for task in ("math", "logic", "science")},
                "artifacts": dict.fromkeys(("ranker", "grader", "runner", "sampling"), artifact),
            }))
            lock = build_lock(plan, paths)
            lock_path = root / "lock.json"
            lock_path.write_text(json.dumps(lock))
            grades = root / "grades.json"
            grades.write_text(json.dumps({
                key: {"reference": 0, "alternate": int(key in "ac")}
                for key in "abcdef"
            }))
            command = [
                sys.executable, str(Path(__file__).with_name("routing_comparison.py")),
                "--lock", str(lock_path), "--lock-sha256", file_digest(lock_path),
                "--manifest", str(paths["evaluation"]), "--grades", str(grades),
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["matched_random"]["accuracy_exact_fraction"], "1/6")
            lock["assignments"].update({"a": "reference", "b": "alternate"})
            lock_path.write_text(json.dumps(lock))
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Frozen lock SHA-256 differs from the registered digest", rejected.stderr)
