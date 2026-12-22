"""Check integer quotas and fixed modeled spend."""
import unittest

import numpy as np
import pandas as pd

from replay_budget import HERE, TASKS, allocate, fit_predictions, pool_counts


class BudgetTest(unittest.TestCase):
    def test_integer_quotas(self):
        rng = np.random.default_rng(718)
        for n in range(1, 101):
            ticks = rng.integers(-10, 100, size=n)
            for b in (0, 25, 50, 75, 100):
                count = pool_counts(ticks, b)
                self.assertEqual(count.sum(), n*b//100)
                for _ in range(2):
                    select = allocate(ticks, count, rng.normal(size=n))
                    self.assertEqual(select.sum(), n*b//100)
                    self.assertEqual(ticks[select].sum(), count @ np.unique(ticks))

    def test_fit_ignores_held_out_labels_and_prices(self):
        rng = np.random.default_rng(17)
        n = 48
        task = np.repeat(TASKS, 12)
        text = np.array(["What is red?" if i % 3 else "What is blue?" for i in range(n)])
        lengths = np.array([len(item) for item in text])
        outcomes = rng.integers(0, 2, size=(n, 3))
        costs = rng.uniform(0.0001, 0.01, size=(n, 3))
        train, test = np.arange(0, n, 2), np.arange(1, n, 2)
        first = fit_predictions(text, lengths, task, outcomes, costs, train, test)
        outcomes[test] = 1 - outcomes[test]
        costs[test] *= 10000
        second = fit_predictions(text, lengths, task, outcomes, costs, train, test)
        for before, after in zip(first, second, strict=True):
            np.testing.assert_array_equal(before, after)

    def test_saved_counterfactual_invariants(self):
        df = pd.read_csv(HERE / "raw.csv")
        cells = ["seed", "fold", "alternate", "budget_pct"]
        counts = df.groupby(cells)
        self.assertTrue(counts.policy.nunique().eq(5).all())
        self.assertTrue(counts.planned_savings_ticks.nunique().eq(1).all())
        self.assertTrue(counts.planned_usd.nunique().eq(1).all())
        self.assertTrue(counts.calls.nunique().eq(1).all())
        np.testing.assert_array_equal(df.calls, df.n*df.budget_pct//100)
        np.testing.assert_array_equal(df.correct-df.reference_correct, df.pos_flip-df.neg_flip)


if __name__ == "__main__":
    unittest.main()
