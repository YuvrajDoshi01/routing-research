import copy
import unittest

from cost import analyze_costs, analyze_reserves


def fixture():
    manifest = [
        dict(prompt_id=pid, reserve_reference_micros=103,
             reserve_alternate_micros=20, reserve_routing_micros=2)
        for pid in ("p1", "p2")
    ]
    outcomes = [
        dict(prompt_id="p1", cost_reference_micros=110, cost_alternate_micros=15,
             cost_reference_retry_micros=4, cost_alternate_retry_micros=0,
             cost_routing_micros=3, cost_audit_reference_micros=114,
             cost_audit_alternate_micros=15, cost_audit_overhead_micros=5),
        dict(prompt_id="p2", cost_reference_micros=102, cost_alternate_micros=21,
             cost_reference_retry_micros=0, cost_alternate_retry_micros=1,
             cost_routing_micros=2, cost_audit_reference_micros=102,
             cost_audit_alternate_micros=22, cost_audit_overhead_micros=4),
    ]
    plan = {
        "budget_micros": 127,
        "assignments": {
            "incumbent": {"p1": "alternate", "p2": "reference"},
            "candidate": {"p1": "reference", "p2": "alternate"},
        },
    }
    return manifest, outcomes, plan


class CostTests(unittest.TestCase):
    def test_integer_reconciliation_and_audit_exclusion(self):
        ledger = analyze_costs(*fixture())
        candidate = ledger["policies"]["candidate"]
        self.assertEqual(candidate["call_counts"], {"reference": 1, "alternate": 1})
        self.assertEqual(candidate["reserved_total_micros"], 127)
        self.assertEqual(candidate["observed_endpoint_micros"], 131)
        self.assertEqual(candidate["observed_retry_micros"], 5)
        self.assertEqual(candidate["observed_routing_micros"], 5)
        self.assertEqual(candidate["observed_selected_replay_micros"], 141)
        self.assertEqual(candidate["reserved_budget_overrun_micros"], 0)
        self.assertEqual(candidate["observed_budget_overrun_micros"], 14)
        self.assertEqual(candidate["reservation_overrun_prompt_count"], 2)
        self.assertEqual(candidate["largest_reservation_overrun_micros"], 12)
        self.assertEqual(ledger["comparison"], {
            "reserved_candidate_minus_incumbent_micros": 0,
            "observed_candidate_minus_incumbent_micros": 19,
        })
        self.assertEqual(ledger["paired_audit"], {
            "reference_micros": 216, "alternate_micros": 37,
            "overhead_micros": 9, "total_micros": 262,
        })
        self.assertFalse(ledger["hard_cap_enforced"])

    def test_reservation_violation_is_distinct_from_spend_violation(self):
        manifest, outcomes, plan = fixture()
        plan["budget_micros"] = 124
        incumbent = analyze_costs(manifest, outcomes, plan)["policies"]["incumbent"]
        self.assertEqual(incumbent["reserved_budget_overrun_micros"], 3)
        self.assertEqual(incumbent["observed_budget_overrun_micros"], 0)
        del plan["budget_micros"]
        incumbent = analyze_costs(manifest, outcomes, plan)["policies"]["incumbent"]
        self.assertIsNone(incumbent["observed_budget_overrun_micros"])
        self.assertIsNone(incumbent["reserved_budget_overrun_micros"])

    def test_csv_and_arbitrary_integer_precision(self):
        manifest, outcomes, plan = fixture()
        amount = 10**30
        outcomes[0]["cost_reference_micros"] = str(amount)
        plan["budget_micros"] = "127"
        ledger = analyze_costs(manifest, outcomes, plan)
        self.assertEqual(ledger["policies"]["candidate"]["observed_selected_replay_micros"], amount + 31)

    def test_no_missing_or_invalid_charges_even_unselected(self):
        manifest, outcomes, plan = fixture()
        del plan["assignments"]["incumbent"]
        for bad in (None, "", -1, 1.5, True, "2.00", "١٢"):
            with self.subTest(bad=bad):
                rows = copy.deepcopy(outcomes)
                rows[0]["cost_alternate_micros"] = bad
                with self.assertRaisesRegex(ValueError, "cost_alternate_micros"):
                    analyze_costs(manifest, rows, plan)
        outcomes[0].pop("cost_alternate_retry_micros")
        with self.assertRaisesRegex(ValueError, "missing cost_alternate_retry_micros"):
            analyze_costs(manifest, outcomes, plan)

    def test_full_cohort_and_valid_assignments(self):
        manifest, outcomes, plan = fixture()
        with self.assertRaisesRegex(ValueError, "duplicates prompt_id"):
            analyze_costs(manifest + manifest, outcomes, plan)
        with self.assertRaisesRegex(ValueError, "complete manifest"):
            analyze_costs(manifest, outcomes[:1], plan)
        del plan["assignments"]["incumbent"]["p1"]
        with self.assertRaisesRegex(ValueError, "complete prompt set"):
            analyze_costs(manifest, outcomes, plan)
        plan["assignments"]["incumbent"]["p1"] = "missing"
        with self.assertRaisesRegex(ValueError, "invalid endpoint"):
            analyze_costs(manifest, outcomes, plan)


    def test_predispatch_ledger_without_outcomes(self):
        manifest, _, plan = fixture()
        ledger = analyze_reserves(manifest, plan)
        self.assertEqual(set(ledger), {
            "prompt_count", "budget_micros", "hard_cap_enforced", "policies",
        })
        self.assertTrue(ledger["policies"]["candidate"]["reserved_budget_compliant"])
        self.assertFalse(ledger["hard_cap_enforced"])
        plan["budget_micros"] -= 1
        self.assertFalse(
            analyze_reserves(manifest, plan)["policies"]["candidate"]["reserved_budget_compliant"]
        )

    def test_incremental_routing_and_actual_trial_spend(self):
        manifest, outcomes, plan = fixture()
        plan["incremental_routing_policies"] = ["candidate"]
        plan["report_total_trial_spend"] = True
        for row in manifest:
            row["reserve_routing_candidate_micros"] = 3
        for row in outcomes:
            row["cost_routing_candidate_micros"] = 5
            row["cost_trial_other_micros"] = 8
        result = analyze_costs(manifest, outcomes, plan)
        self.assertEqual(result["comparison"], {
            "reserved_candidate_minus_incumbent_micros": 6,
            "observed_candidate_minus_incumbent_micros": 29,
        })
        self.assertEqual(result["actual_trial_paid"], {
            "paired_audit_micros": 262, "other_disjoint_micros": 16, "total_micros": 278,
        })
        self.assertEqual(result["policies"]["candidate"]["observed_routing_micros"], 15)
        del manifest[0]["reserve_routing_candidate_micros"]
        with self.assertRaisesRegex(ValueError, "missing reserve_routing_candidate_micros"):
            analyze_reserves(manifest, plan)


if __name__ == "__main__":
    unittest.main()
