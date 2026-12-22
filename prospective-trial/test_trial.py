import json
import tempfile
import unittest
from pathlib import Path

from demo import make_example, run, write_csv
from trial import analyze, canonicalize, digest, freeze, read_rows, write_lock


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


class FreezeValidation(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.fixture = root / "fixture"
        self.rows = make_example(self.fixture)
        self.plan_path = self.fixture / "plan.json"
        self.plan = json.loads(self.plan_path.read_text())
        self.manifest_path = root / "manifest.csv"
        self.history_path = self.fixture / "historical_hashes.txt"

    def freeze(self):
        self.plan_path.write_text(json.dumps(self.plan))
        self.manifest_path.unlink(missing_ok=True)
        write_csv(self.manifest_path, self.rows)
        return freeze(self.plan_path, self.manifest_path, self.history_path)

    def test_requires_all_cost_caps_as_nonnegative_integers(self):
        for field in (
            "budget_micros", "collection_budget_micros", "collection_overhead_reserve_micros"
        ):
            original = self.plan.pop(field)
            with self.subTest(field=field, missing=True), self.assertRaisesRegex(ValueError, field):
                self.freeze()
            for value in (None, -1, "123", 12.5, True):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    self.plan[field] = value
                    self.freeze()
            self.plan[field] = original

    def test_rejects_noncanonical_task_names(self):
        task = self.plan["tasks"].pop("math")
        for name in ("", " math", "math "):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Task names"):
                self.plan["tasks"][name] = task
                for row in self.rows[:10]:
                    row["task"] = name
                self.freeze()
            del self.plan["tasks"][name]

    def test_rejects_noncanonical_prompt_ids(self):
        for prompt_id in ("", " math-00", "math-00 "):
            with self.subTest(prompt_id=prompt_id), self.assertRaisesRegex(ValueError, "Prompt IDs"):
                self.rows[0]["prompt_id"] = prompt_id
                self.freeze()

    def test_synthetic_marker_must_be_boolean(self):
        self.plan["synthetic"] = "false"
        with self.assertRaisesRegex(ValueError, "synthetic must be a boolean"):
            self.freeze()

    def test_freeze_uses_the_inference_weight_tolerance(self):
        self.plan["tasks"]["math"]["weight"] += 5e-11
        with self.assertRaisesRegex(ValueError, "weights must sum to one"):
            self.freeze()

    def test_keeps_preexisting_outputs_when_lock_write_fails(self):
        lock = self.freeze()
        for filename in ("lock.json", "audit_ids.csv"):
            with self.subTest(filename=filename):
                folder = self.fixture / filename
                folder.mkdir()
                existing = folder / filename
                existing.write_bytes(b"existing output")
                with self.assertRaises(FileExistsError):
                    write_lock(folder, lock)
                self.assertEqual(list(folder.iterdir()), [existing])
                self.assertEqual(existing.read_bytes(), b"existing output")

    def test_removes_both_outputs_when_audit_write_fails(self):
        lock = self.freeze()
        lock["audit_rows"][0]["unexpected"] = "forces CSV write failure"
        folder = self.fixture / "frozen"
        with self.assertRaisesRegex(ValueError, "fields not in fieldnames"):
            write_lock(folder, lock)
        self.assertEqual(list(folder.iterdir()), [])
