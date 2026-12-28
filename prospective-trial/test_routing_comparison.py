import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from fractions import Fraction

from local_endpoint import encode, file_digest
from split_audit import build_lock, verify_lock

from routing_comparison import (
    development_task_gains,
    grade_identity,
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



class FreshHeadlineTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        prompts = {
            "development": ["orchid velvet dawn", "orchid velvet grove", "meteor silver ice", "meteor silver smoke"],
            "pilot": [
                ("orchid velvet" if i < 10 else "meteor silver") + " "
                + hashlib.sha256(f"pilot-{i}".encode()).hexdigest()[:16] for i in range(20)
            ],
            "evaluation": ["orchid velvet river", "meteor silver fire", *(
                "quartz " + hashlib.sha256(f"eval-{i}".encode()).hexdigest()[:16] for i in range(22)
            )],
        }
        self.paths = {name: root / f"{name}.csv" for name in prompts}
        for name, values in prompts.items():
            self.paths[name].write_text(
                "prompt_id,task,prompt\n"
                + "".join(f"{name}-{index},logic,{prompt}\n" for index, prompt in enumerate(values))
            )
        runner = root / "runner.txt"
        runner.write_text("synthetic grader and study metadata")
        pin = {"path": runner.name, "sha256": file_digest(runner)}
        self.primary = {"logic": {"n": 24, "alternate_calls": 8}}
        self.inference = {"seed": 13, "repetitions": 64, "alpha": 0.05, "smallest_worthwhile_gain_pp": 25}
        self.plan = {
            "schema_version": 2, "trial_id": "fixture",
            "endpoint_versions": {"reference": "ref-v1", "alternate": "alt-v1"},
            "endpoint_sha256": {"reference": "1" * 64, "alternate": "2" * 64},
            "grader_version": "grader-v1",
            "artifacts": dict.fromkeys(("ranker", "grader", "runner", "sampling"), pin),
            "designs": {
                "pilot-selected": self.primary,
                "descriptive": {"logic": {"n": 24, "alternate_calls": 16}},
            },
            "primary_design": "pilot-selected",
            "primary_inference": self.inference,
        }
        self.plan_path = root / "plan.json"
        self.lock_path = root / "lock.json"
        self.grades_path = root / "grades.json"
        self.development_grades = {
            f"development-{i}": {"reference": int(i < 2), "alternate": int(i >= 2)} for i in range(4)
        }
        identity = grade_identity(self.plan, file_digest(self.paths["development"]))
        self.pin_json("development_grades", identity | {"grades": self.development_grades})
        self.pilot_grades = {
            f"pilot-{i}": {"reference": int(i < 10), "alternate": int(i >= 10)} for i in range(20)
        }
        self.pilot_identity = grade_identity(self.plan, file_digest(self.paths["pilot"]))
        self.pin_json("pilot_grades", self.pilot_identity | {"grades": self.pilot_grades})
        self.write_plan()
        scored_path = root / "scored-pilot.csv"
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("split_audit.py")), "score-pilot",
            str(self.plan_path), str(scored_path), *self.split_args(),
        ], capture_output=True, text=True, check=True)
        designs_path = root / "designs.json"
        designs_path.write_text(json.dumps([self.primary]))
        result = subprocess.run([
            sys.executable, str(Path(__file__).with_name("pilot_sizing.py")),
            "--pilot-scores", str(scored_path), "--pilot-grades", str(root / "pilot_grades.json"),
            "--development", str(self.paths["development"]), "--evaluation", str(self.paths["evaluation"]),
            "--designs", str(designs_path), "--score-column", "incumbent_score",
            "--target-effect-pp", "25", "--half-width-pp", "100", "--min-power", "0.01",
            "--draws", "128", "--bootstrap", "32", "--seed", "13",
        ], capture_output=True, text=True, check=True)
        self.report = json.loads(result.stdout)
        self.assertEqual(self.report["status"], "eligible")
        self.pin_json("pilot_report", self.report)
        self.write_plan()

    def split_args(self):
        return [arg for name, path in self.paths.items() for arg in ("--split", f"{name}={path}")]

    def write_plan(self):
        self.plan_path.write_text(json.dumps(self.plan))

    def pin_json(self, artifact, data):
        path = self.plan_path.parent / f"{artifact}.json"
        path.write_text(json.dumps(data))
        self.plan["artifacts"][artifact] = {"path": path.name, "sha256": file_digest(path)}

    def test_freeze_and_analyze_are_separate_and_enforce_identity(self):
        lock = build_lock(self.plan_path, self.paths)
        self.assertEqual(lock["schema_version"], 2)
        self.assertEqual(set(lock["scores"]), {"signed", "gross", "routellm"})
        self.assertFalse(self.grades_path.exists())
        self.assertEqual(set(lock["designs"]["pilot-selected"]["assignments"]), set(lock["scores"]))
        for name, design in lock["designs"].items():
            quota = self.plan["designs"][name]["logic"]["alternate_calls"]
            for assignment in design["assignments"].values():
                self.assertEqual(sum(role == "alternate" for role in assignment.values()), quota)
        self.assertEqual(
            lock["designs"]["pilot-selected"]["assignments"]["signed"]["evaluation-1"], "alternate"
        )
        self.lock_path.write_bytes(encode(lock))
        registered_sha256 = file_digest(self.lock_path)
        self.assertEqual(verify_lock(self.lock_path, registered_sha256, self.plan_path, self.paths), lock)
        identity = grade_identity(lock, file_digest(self.paths["evaluation"])) | {"lock_sha256": registered_sha256}
        grades = identity | {"grades": {
            f"evaluation-{i}": {"reference": int(i == 0), "alternate": int(i == 1)} for i in range(24)
        }}
        self.grades_path.write_text(json.dumps(grades))
        command = [
            sys.executable, str(Path(__file__).with_name("routing_comparison.py")),
            "--lock", str(self.lock_path), "--lock-sha256", registered_sha256,
            "--manifest", str(self.paths["evaluation"]), "--grades", str(self.grades_path),
        ]
        output = subprocess.run(command, capture_output=True, text=True, check=True)
        report = json.loads(output.stdout)
        self.assertEqual(report["primary"]["design"], "pilot-selected")
        self.assertAlmostEqual(report["primary"]["gain_over_matched_random_pp"], 100 / 24)
        self.assertEqual(report["primary"]["matched_random"]["accuracy_exact_fraction"], "1/24")
        self.assertEqual(len(report["primary"]["paired_prompt_interval_pp"]), 2)
        self.assertEqual(len(report["points"]), 12)
        self.assertEqual(report["evaluation_discordant_pairs_by_task"], {"logic": 2})
        self.assertAlmostEqual(
            report["details_by_design"]["pilot-selected"]["quota_oracle_minus_matched_random_pp"], 100 / 24,
        )
        self.assertEqual(
            {(row["design"], row["policy"]) for row in report["points"] if row["status"] == "primary"},
            {("pilot-selected", "signed"), ("pilot-selected", "matched_random")},
        )
        grades["endpoint_sha256"] = {"reference": "7" * 64, "alternate": "8" * 64}
        self.grades_path.write_text(json.dumps(grades))
        rejected = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("Paired grade artifact identity differs", rejected.stderr)
        self.lock_path.write_bytes(encode(lock | {"primary_design": "descriptive"}))
        rejected = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("Frozen lock SHA-256 differs", rejected.stderr)

    def test_rejects_evaluation_grade_column_and_ineligible_primary_design(self):
        evaluation = self.paths["evaluation"]
        raw = evaluation.read_text()
        lines = raw.splitlines()
        evaluation.write_text("\n".join([lines[0] + ",reference", *(line + ",1" for line in lines[1:])]))
        with self.assertRaisesRegex(ValueError, "prompt-only manifest"):
            build_lock(self.plan_path, self.paths)
        evaluation.write_text(raw)
        self.report["candidates"][0]["pilot_gate"]["passes"] = False
        self.pin_json("pilot_report", self.report)
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "pass both"):
            build_lock(self.plan_path, self.paths)

    def test_rejects_changed_pilot_inputs_and_noninteger_quota(self):
        self.report["pilot_inputs_sha256"]["pilot"] = "0" * 64
        self.pin_json("pilot_report", self.report)
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Pilot sizing must use"):
            build_lock(self.plan_path, self.paths)
        self.primary["logic"]["alternate_calls"] = 8.0
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "integer n and interior quota"):
            build_lock(self.plan_path, self.paths)


    def test_rejects_pilot_identity_or_a_rewritten_report_claiming_eligibility(self):
        wrong_identity = self.pilot_identity | {"grader_version": "unregistered-grader"}
        self.pin_json("pilot_grades", wrong_identity | {"grades": self.pilot_grades})
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Paired grade artifact identity differs"):
            build_lock(self.plan_path, self.paths)
        reversed_grades = {
            key: {"reference": pair["alternate"], "alternate": pair["reference"]}
            for key, pair in self.pilot_grades.items()
        }
        self.pin_json("pilot_grades", self.pilot_identity | {"grades": reversed_grades})
        self.report["pilot_inputs_sha256"]["pilot_grades"] = self.plan["artifacts"]["pilot_grades"]["sha256"]
        self.pin_json("pilot_report", self.report)
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Recomputed primary design must pass both"):
            build_lock(self.plan_path, self.paths)
