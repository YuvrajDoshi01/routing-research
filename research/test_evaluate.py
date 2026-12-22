"""Check the fixed-call invariant and exact finite-population interval."""
import unittest
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from evaluate import ALPHA_TAIL, OUT, count_interval, policies


class BudgetDefense(unittest.TestCase):
    def test_quota_and_swap(self):
        frame = pd.DataFrame(dict(task=["gsm8k"] * 4 + ["mmlu"] * 6,
            gross=np.arange(10)[::-1], net=np.arange(10),
            flat_net=[1]*4+[0]*6, flat_gross=[0]*4+[1]*6))
        for k in range(11):
            selected = policies(frame, k)
            self.assertTrue(all(abs(mask.sum() - k) < 1e-12 for mask in selected.values()))
            self.assertEqual(selected["gross_quota_net_order"][:4].sum(), selected["gross"][:4].sum())
            self.assertEqual(selected["net_quota_gross_order"][:4].sum(), selected["net"][:4].sum())

    def test_exact_coverage(self):
        for n in range(1, 14):
            for k in range(n + 1):
                for count in range(n + 1):
                    misses = [0., 0.]
                    for x in range(max(0, k - n + count), min(k, count) + 1):
                        lo, hi = count_interval(n, k, x)
                        prob = hypergeom.pmf(x, n, count, k)
                        misses[0] += prob * (lo > count)
                        misses[1] += prob * (hi < count)
                    self.assertLessEqual(max(misses), ALPHA_TAIL + 1e-12)

    def test_replay(self):
        out = pd.read_csv(OUT / "replay.csv")
        pooled = out.query("task == 'pooled'")
        np.testing.assert_allclose(pooled.alternate, pooled.budget, atol=1e-10)
        for _, group in out.groupby(["workload", "budget_fraction", "policy"]):
            tasks = group[group.task != "pooled"]
            overall = group[group.task == "pooled"].iloc[0]
            self.assertAlmostEqual(np.average(tasks.accuracy_pct, weights=tasks.n), overall.accuracy_pct)
        for (name, frac), group in pooled.groupby(["workload", "budget_fraction"]):
            g = group.set_index("policy").negative_flip_pct
            a, b, c, d = g[["net", "gross", "net_quota_gross_order", "gross_quota_net_order"]]
            quota = ((a-d)+(c-b))/2
            rank = ((a-c)+(d-b))/2
            self.assertAlmostEqual(quota+rank, a-b)
            if frac == 0.50:
                row = pd.read_csv(OUT / "audit.csv").query(
                    "audit_fraction == 1 and workload == @name"
                ).iloc[0]
                accuracy = group.set_index("policy").accuracy_pct
                self.assertAlmostEqual(row.pooled_lower_pp, accuracy.gross - accuracy.net)
                self.assertAlmostEqual(row.pooled_lower_pp, row.pooled_upper_pp)


if __name__ == "__main__":
    unittest.main()
