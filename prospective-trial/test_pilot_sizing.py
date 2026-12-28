"""Exercise pilot resampling and tamper checks for fresh prospective designs."""
import csv
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

import numpy as np

from local_endpoint import encode, file_digest
from pilot_sizing import main, paired_effect, pilot_groups, plan_sizes
from split_audit import audit_splits, build_lock, verify_lock


def design(n, quota):
    return {"task": {"n": n, "alternate_calls": quota}}


def paired_pilot():
    scores = [dict(prompt_id=f"p{index:02d}", task="task", candidate_score=index) for index in range(20)]
    grades = {row["prompt_id"]: dict(reference=int(index >= 10), alternate=int(index < 10))
              for index, row in enumerate(scores)}
    return scores, grades


class PilotSizingTest(unittest.TestCase):
    def test_bootstrap_counts_apply_quota_in_rank_order(self):
        counts = np.array([[3, 0, 1], [0, 1, 3]])
        result = paired_effect(counts, n=4, quota=2, alternate_advantage=np.array([1, 0, -1]))
        np.testing.assert_allclose(result, [.25, .125])
        np.testing.assert_array_equal(
            paired_effect(counts, n=4, quota=2, alternate_advantage=np.array([0, 0, 0])), [0, 0]
        )

    def test_signal_gate_and_sizing_are_reproducible(self):
        scores, grades = paired_pilot()
        groups = pilot_groups(scores, grades, [{"prompt_id": "d"}], [{"prompt_id": "e"}], "candidate_score")
        options = dict(draws=48, bootstrap=48, sensitivity_repeats=1)
        report = plan_sizes(groups, [design(5000, 2500), design(50, 25)], **options)
        self.assertEqual(report, plan_sizes(groups, [design(50, 25), design(5000, 2500)], **options))
        self.assertEqual(report["status"], "eligible")
        self.assertEqual(report["smallest_candidate_passing_all_gates"]["tasks"], design(5000, 2500))
        self.assertEqual(report["task_signal"]["task"]["discordance_rate"], 1)
        self.assertGreater(report["task_signal"]["task"]["spearman_rho"], .8)
        gate = report["candidates"][0]["pilot_gate"]
        self.assertEqual(gate["matched_pilot_gain_pp"], 50)
        self.assertEqual(gate["pilot_alternate_calls"], {"task": 10})
        self.assertLess(gate["matched_pilot_interval_pp"][0], 50)
        self.assertEqual(len(report["pilot_resampling_sensitivity"]["repeats"]), 1)

    def test_misaligned_signal_can_meet_sizing_without_passing_pilot(self):
        scores, grades = paired_pilot()
        groups = pilot_groups(scores, grades, [{"prompt_id": "d"}], [{"prompt_id": "e"}],
                              "candidate_score", "higher")
        report = plan_sizes(groups, [design(10000, 5000)], draws=48, bootstrap=48)
        self.assertEqual(report["status"], "pilot_gate_failed")
        self.assertLess(report["task_signal"]["task"]["spearman_rho"], -.8)
        self.assertIsNotNone(report["smallest_candidate_meeting_sizing_targets"])
        self.assertIsNone(report["smallest_candidate_passing_all_gates"])

    def test_paired_outcome_counts_and_shares(self):
        scores, grades = paired_pilot()
        for key in ("p01", "p03", "p10", "p19"):
            grades[key] = {"reference": 1, "alternate": 1}
        for key in ("p02", "p05", "p11", "p15", "p16"):
            grades[key] = {"reference": 0, "alternate": 0}
        groups = pilot_groups(scores, grades, [{"prompt_id": "d"}], [{"prompt_id": "e"}], "candidate_score")
        report = plan_sizes(groups, [design(100, 50)], draws=10, bootstrap=10)
        self.assertEqual(report["task_signal"]["task"]["paired_outcomes"], {
            "reference_only": {"count": 5, "share": .25},
            "alternate_only": {"count": 6, "share": .3},
            "both_correct": {"count": 4, "share": .2},
            "both_wrong": {"count": 5, "share": .25},
            "tied": {"count": 9, "share": .45},
        })
        self.assertEqual(report["task_signal"]["task"]["pilot_n"], 20)
        self.assertEqual(report["task_signal"]["task"]["discordant_pairs"], 11)
        self.assertEqual(report["task_signal"]["task"]["discordance_rate"], .55)

    def test_repeated_ids_are_rejected_in_manifests_and_planning_groups(self):
        scores, grades = paired_pilot()
        development = [{"prompt_id": "d"}]
        evaluation = [{"prompt_id": "e"}]
        for manifests in ((scores + scores[:1], development, evaluation),
                          (scores, development * 2, evaluation),
                          (scores, development, evaluation * 2)):
            with self.assertRaisesRegex(ValueError, "unique"):
                pilot_groups(manifests[0], grades, *manifests[1:], "candidate_score")
        for dev, eval_ in ((scores[:1], evaluation), (development, scores[:1]), (development, development)):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                pilot_groups(scores, grades, dev, eval_, "candidate_score")
        groups = pilot_groups(scores, grades, development, evaluation, "candidate_score")
        groups["other"] = groups["task"][:1]
        with self.assertRaisesRegex(ValueError, "unique across tasks"):
            plan_sizes(groups, [design(100, 50)])

    def test_sparse_or_constant_pilot_fails_the_gate(self):
        scores, grades = paired_pilot()
        extra_scores = [dict(prompt_id=f"other-{i}", task="other", candidate_score=i) for i in range(20)]
        extra_grades = {row["prompt_id"]: {"reference": 0, "alternate": 0} for row in extra_scores}
        groups = pilot_groups(scores + extra_scores, grades | extra_grades,
                              [{"prompt_id": "d"}], [{"prompt_id": "e"}], "candidate_score")
        report = plan_sizes(groups, [design(100, 50) | {"other": {"n": 100, "alternate_calls": 50}}],
                            draws=10, bootstrap=10)
        self.assertEqual(report["status"], "insufficient_pilot")
        self.assertEqual(report["candidates"][0]["pilot_gate"]["positively_aligned_tasks"], ["task"])
        self.assertFalse(report["candidates"][0]["pilot_gate"]["passes"])
        self.assertIsNone(report["task_signal"]["other"]["spearman_rho"])
        self.assertEqual(report["task_signal"]["other"]["paired_outcomes"]["tied"]["count"], 20)
        self.assertNotIn("simulated_power_at_target", report["candidates"][0])
        for row in scores:
            row["candidate_score"] = 0
        groups = pilot_groups(scores, grades, [{"prompt_id": "d"}], [{"prompt_id": "e"}], "candidate_score")
        report = plan_sizes(groups, [design(100, 50)], draws=10, bootstrap=10)
        self.assertEqual(report["status"], "insufficient_pilot")
        self.assertIsNone(report["task_signal"]["task"]["spearman_rho"])
        self.assertEqual(report["task_signal"]["task"]["reason"], "constant score or correctness margin")
        self.assertFalse(report["candidates"][0]["pilot_gate"]["passes"])

    def test_fresh_cli_hashes_the_inputs_and_declares_score_orientation(self):
        scores, grades = paired_pilot()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = {name: root / name for name in ("pilot", "development", "evaluation", "pilot_grades")}
            with paths["pilot"].open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=scores[0].keys())
                writer.writeheader()
                writer.writerows(scores)
            paths["development"].write_text("prompt_id\nd\n")
            paths["evaluation"].write_text("prompt_id\ne\n")
            paths["pilot_grades"].write_text(json.dumps(grades))
            args = ["pilot_sizing.py", "--pilot-scores", str(paths["pilot"]), "--development",
                    str(paths["development"]), "--evaluation", str(paths["evaluation"]), "--pilot-grades",
                    str(paths["pilot_grades"]), "--score-direction", "higher", "--sizes", "100", "--quota",
                    "1/2", "--draws", "10", "--bootstrap", "10"]
            with patch("sys.argv", args), patch("builtins.print") as output:
                main()
            report = json.loads(output.call_args.args[0])
            self.assertEqual(report["pilot_inputs_sha256"], {name: file_digest(path) for name, path in paths.items()})
            self.assertEqual(report["score_column"], "candidate_score")
            self.assertEqual(report["score_direction"], "higher")
            self.assertIn("negated for higher", report["score_orientation"])


class SplitAuditTest(unittest.TestCase):
    def test_exact_families_keep_all_ids_and_near_matches_are_separate(self):
        text = "Chemical and physical properties of a specific substance"
        splits = {
            "development": [dict(prompt_id="same", prompt=text)],
            "pilot": [dict(prompt_id="same", prompt=text.upper()), dict(prompt_id="p2", prompt=text + " ")],
            "evaluation": [dict(prompt_id="e", prompt=text + ".")],
        }
        report = audit_splits(splits, threshold=.9)
        self.assertEqual(len(report["id_overlaps"]), 1)
        self.assertEqual(len(report["exact_duplicates"]), 1)
        self.assertEqual(len(report["exact_duplicates"][0]["matches"]), 3)
        self.assertEqual(len(report["near_duplicates"]), 1)
        self.assertEqual(len(report["near_duplicates"][0]["left"]), 3)

    def test_lock_checks_versions_artifacts_and_assignment_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = {name: root / f"{name}.csv" for name in ("development", "pilot", "evaluation")}
            rows = {
                "development": [("d", "task", "polygon angles", 0)],
                "pilot": [("p", "task", "aquatic mammal", 0)],
                "evaluation": [("e1", "task", "particle physics", 8), ("e2", "task", "baking a cake", 8),
                               ("e3", "other", "counting chickens", 15), ("e4", "other", "aquatic mammals", 1)],
            }
            for name, path in paths.items():
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("prompt_id", "task", "prompt", "candidate_score"))
                    writer.writerows(rows[name])
            artifact = root / "artifact"
            artifact.write_text("artifact content")
            pins = {name: {"path": artifact.name, "sha256": file_digest(artifact)}
                    for name in ("ranker", "grader", "runner", "sampling")}
            plan = {
                "trial_id": "study", "grader_version": "judge-v1", "score_column": "candidate_score",
                "endpoint_versions": {"reference": "r-v1", "alternate": "a-v1"},
                "score_direction": "higher",
                "tasks": design(2, 1) | {"other": {"n": 2, "alternate_calls": 1}},
                "artifacts": pins,
            }
            plan_path, lock_path = root / "plan.json", root / "lock.json"
            plan_path.write_bytes(encode(plan))
            lock = build_lock(plan_path, paths, threshold=.8)
            self.assertEqual(lock["split_audit"]["match_counts"]["near_duplicates"], 1)
            lock_path.write_bytes(encode(lock))
            expected = file_digest(lock_path)
            self.assertEqual(verify_lock(lock_path, expected, plan_path, paths), lock)
            self.assertEqual(lock["assignments"], {"e1": "alternate", "e2": "reference",
                                                   "e3": "alternate", "e4": "reference"})
            moved = artifact.with_name("moved")
            artifact.rename(moved)
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_lock(lock_path, expected, plan_path, paths)
            moved.rename(artifact)
            artifact.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_lock(lock_path, expected, plan_path, paths)
            artifact.write_text("artifact content")
            plan["grader_version"] = "judge-v2"
            plan_path.write_bytes(encode(plan))
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_lock(lock_path, expected, plan_path, paths)
            plan["grader_version"] = "judge-v1"
            plan["endpoint_versions"]["reference"] = "r-v2"
            plan_path.write_bytes(encode(plan))
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_lock(lock_path, expected, plan_path, paths)
            plan["endpoint_versions"]["reference"] = "r-v1"
            plan_path.write_bytes(encode(plan))
            tampered = json.loads(lock_path.read_bytes())
            tampered["assignments"]["e1"] = "reference"
            lock_path.write_bytes(encode(tampered))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_lock(lock_path, expected, plan_path, paths)


if __name__ == "__main__":
    unittest.main()
