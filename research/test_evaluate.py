"""Check the fixed-call invariant and exact finite-population interval."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from evaluate import ALPHA_TAIL, OUT, REV, count_interval, load, policies


class ArchiveCache(unittest.TestCase):
    def test_unverified_downloads_leave_the_cache_empty(self):
        for response, error, message in (
            (io.BytesIO(b"wrong archive"), ValueError, "checksum"),
            (TimeoutError("request timed out"), TimeoutError, "timed out"),
        ):
            with self.subTest(message=message), TemporaryDirectory() as directory:
                cache = Path(directory) / "source.zip"
                options = {"side_effect": response} if isinstance(response, Exception) else {
                    "return_value": response
                }
                with patch("evaluate.urllib.request.urlopen", **options) as download:
                    with self.assertRaisesRegex(error, message):
                        load(cache)
                download.assert_called_once_with(
                    f"https://codeload.github.com/lm-sys/RouteLLM/zip/{REV}", timeout=90
                )
                self.assertEqual(list(cache.parent.iterdir()), [])

    def test_verified_archive_is_cached_and_reused(self):
        buffer = io.BytesIO()
        header = "prompt,gpt-4-1106-preview,mistralai/Mixtral-8x7B-Instruct-v0.1\n"
        with ZipFile(buffer, "w") as archive:
            for task, count in (("gsm8k", 1), ("mmlu", 15238)):
                prefix = f"fixture/routellm/evals/{task}/"
                archive.writestr(prefix + "contaminated_prompts.jsonl", '{"eval_prompt":"excluded"}\n')
                archive.writestr(prefix + "rows.csv", header + "".join(
                    f"{task}-{i},True,False\n" for i in range(count)
                ))
        payload = buffer.getvalue()
        with TemporaryDirectory() as directory, patch(
            "evaluate.DIGEST", hashlib.sha256(payload).hexdigest()
        ), patch("evaluate.urllib.request.urlopen", return_value=io.BytesIO(payload)) as download:
            cache = Path(directory) / "source.zip"
            downloaded = load(cache)
            pd.testing.assert_frame_equal(load(cache), downloaded)
            self.assertEqual(cache.read_bytes(), payload)
            self.assertEqual(list(cache.parent.iterdir()), [cache])
            download.assert_called_once()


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
