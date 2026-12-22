import tempfile
import unittest
from pathlib import Path

from demo import run
from trial import analyze, canonicalize, digest, freeze, read_rows


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.TemporaryDirectory()
        cls.path = Path(cls.base.name) / "fixture"
        cls.result = run(cls.path)
        cls.lock = cls.path / "frozen/lock.json"
        cls.hash = (cls.path / "lock.sha256").read_text().strip()

    @classmethod
    def tearDownClass(cls):
        cls.base.cleanup()

    def inputs(self):
        return [read_rows(self.path / name) for name in ("scores.csv","receipts.csv","ledger.csv")]

    def test_passes_both_locked_gates(self):
        self.assertTrue(self.result["synthetic"])
        self.assertEqual(self.result["alternate_calls_per_policy"],10)
        self.assertEqual(self.result["decision"],"evidence_passed")
        self.assertFalse(self.result["cost"]["hard_cap_enforced"])

    def test_no_switch_for_price_increase(self):
        scores, receipts, costs = self.inputs()
        for row in costs:
            row["cost_routing_candidate_micros"] = "20"
        result = analyze(self.lock,self.hash,scores,receipts,costs)
        self.assertTrue(result["accuracy"]["approve"])
        self.assertFalse(result["cost_gate_passed"])
        self.assertEqual(result["decision"],"retain_incumbent")

    def test_no_switch_if_one_task_harmed(self):
        scores, receipts, costs = self.inputs()
        for row in scores:
            if row["prompt_id"].startswith("science-"):
                row["reference_correct"], row["alternate_correct"] = (
                    row["alternate_correct"], row["reference_correct"])
        result = analyze(self.lock,self.hash,scores,receipts,costs)
        self.assertFalse(result["accuracy"]["all_tasks_noninferior"])
        self.assertEqual(result["decision"],"retain_incumbent")

    def test_rejects_changed_lock_digest(self):
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            analyze(self.lock,"0"*64,*self.inputs())

    def test_rejects_incomplete_or_wrong_receipts(self):
        scores, receipts, costs = self.inputs()
        with self.assertRaisesRegex(ValueError,"Receipts"):
            analyze(self.lock,self.hash,scores,receipts[:-1],costs)
        receipts[0]["endpoint_version"] = "substituted"
        with self.assertRaisesRegex(ValueError,"version"):
            analyze(self.lock,self.hash,scores,receipts,costs)

    def test_rejects_audit_dropouts(self):
        scores, receipts, costs = self.inputs()
        with self.assertRaisesRegex(ValueError,"Audit"):
            analyze(self.lock,self.hash,scores[:-1],receipts,costs)

    def test_rejects_overlapping_prompts_at_freeze(self):
        row = read_rows(self.path / "manifest.csv")[0]
        history = self.path / "overlap.txt"
        history.write_text(digest(canonicalize(" " + row["prompt"].upper()).encode()) + "\n")
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            freeze(self.path/"plan.json", self.path/"manifest.csv", history)
