"""Boundary, validity and false-go tests for paired audit inference."""
from fractions import Fraction
from math import comb
import unittest

from inference import analyze, analyze_finite, hypergeom_count_bounds


def rows(task, wins, losses, ties=0):
    return [
        dict(task=task, candidate_correct=candidate, incumbent_correct=incumbent)
        for count, candidate, incumbent in [(wins, 1, 0), (losses, 0, 1), (ties, 1, 1)]
        for _ in range(count)
    ]


class InferenceTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(hypergeom_count_bounds(0, 12, 0, 0.025), (0, 12))
        self.assertEqual(hypergeom_count_bounds(0, 0, 0, 0.025), (0, 0))
        self.assertEqual(hypergeom_count_bounds(12, 12, 12, 0.025), (12, 12))
        self.assertEqual(hypergeom_count_bounds(0, 12, 12, 0.025), (0, 0))
        self.assertEqual(hypergeom_count_bounds(6, 12, 12, 0.025), (6, 6))

    def test_exact_hypergeom_coverage_small_populations(self):
        tail = Fraction(1, 20)
        for population in range(1, 10):
            for n in range(population + 1):
                intervals = [
                    hypergeom_count_bounds(x, population, n, tail) for x in range(n + 1)
                ]
                for count in range(population + 1):
                    misses_lower, misses_upper = Fraction(0), Fraction(0)
                    lo, hi = max(0, n - population + count), min(n, count)
                    for x in range(lo, hi + 1):
                        mass = Fraction(comb(count, x)*comb(population-count, n-x),
                                        comb(population, n))
                        lower, upper = intervals[x]
                        misses_lower += mass * (lower > count)
                        misses_upper += mass * (upper < count)
                    self.assertLessEqual(misses_lower, tail)
                    self.assertLessEqual(misses_upper, tail)

    def test_counts_use_full_task_denominators_and_fixed_weights(self):
        data = rows("a", 5, 0) + rows("b", 1, 3)
        population = {"a": {"total": 20, "disagreements": 5, "audited": 5},
                      "b": {"total": 100, "disagreements": 4, "audited": 4}}
        result = analyze_finite(data, populations=population, margin_pp=2, weights={"a": .1, "b": .9})
        self.assertAlmostEqual(result["pooled_lower_pp"], .7)
        self.assertTrue(result["approve"])
        self.assertEqual(result["task_results"]["a"]["lower_pp"], 25)
        self.assertEqual(result["task_results"]["b"]["lower_pp"], -2)

    def test_false_go_when_pool_gain_hides_subgroup_loss(self):
        data = rows("a", 50, 0) + rows("b", 0, 4)
        population = {"a": {"total": 100, "disagreements": 50},
                      "b": {"total": 100, "disagreements": 4}}
        result = analyze_finite(data, populations=population, margin_pp=2)
        self.assertTrue(result["pooled_superior"])
        self.assertFalse(result["all_tasks_noninferior"])
        self.assertFalse(result["approve"])

    def test_false_go_when_both_tasks_noninferior_but_pool_does_not_gain(self):
        pop = {"a": {"total": 100, "disagreements": 1},
               "b": {"total": 100, "disagreements": 1}}
        result = analyze_finite(rows("a", 1, 0) + rows("b", 0, 1), populations=pop, margin_pp=2)
        self.assertTrue(result["all_tasks_noninferior"])
        self.assertFalse(result["pooled_superior"])
        self.assertFalse(result["approve"])

    def test_unobserved_disagreement_task_stays_in_analysis(self):
        pop = {"a": {"total": 50, "disagreements": 0, "audited": 0},
               "b": {"total": 50, "disagreements": 2, "audited": 0}}
        result = analyze_finite([], populations=pop, margin_pp=2)
        self.assertEqual(result["task_results"]["a"]["lower_pp"], 0)
        self.assertEqual(result["task_results"]["b"]["lower_pp"], -4)
        self.assertIsNone(result["pooled_gain_pp"])
        self.assertFalse(result["approve"])

    def test_incomplete_audit_and_invalid_record_are_rejected(self):
        with self.assertRaises(ValueError):
            analyze_finite(rows("a", 1, 0),
                           populations={"a": {"total": 10, "disagreements": 2, "audited": 2}},
                           margin_pp=2)
        with self.assertRaises(ValueError):
            analyze([{"task": "a", "candidate_correct": "", "incumbent_correct": 1}], margin_pp=2)
        duplicate = [{"task":"a", "prompt_id":"q0", "candidate_correct":1, "incumbent_correct":0}] * 2
        with self.assertRaises(ValueError):
            analyze(duplicate, margin_pp=2)

    def test_iid_optional_caveat_and_alpha(self):
        result = analyze(rows("a", 0, 0, 100), margin_pp=2)
        self.assertLess(result["pooled_lower_pp"], 0)
        self.assertFalse(result["approve"])
        self.assertIn("IID", result["scope"])


if __name__ == "__main__":
    unittest.main()
