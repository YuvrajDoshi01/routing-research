"""Fixed-call comparisons and finite-population validation on RouteLLM records."""
import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
REV = "0b64fdafe049e596a3f5657c219329f24af24198"
DIGEST = "2c10f1d2c433bb269f77f60348c278ef25eb23815ae9a8d5784062ea5d2661cd"
ALPHA_TAIL = 0.05 / (2 * 2 * 2 * 2)


def load(path=DATA / "source.zip"):
    try:
        archive = path.read_bytes()
        downloaded = False
    except FileNotFoundError:
        with urllib.request.urlopen(
            f"https://codeload.github.com/lm-sys/RouteLLM/zip/{REV}", timeout=90
        ) as response:
            archive = response.read()
        downloaded = True
    if hashlib.sha256(archive).hexdigest() != DIGEST:
        raise ValueError("Archive checksum does not match the pinned release")
    if downloaded:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                temporary.write(archive)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    frames = []
    with ZipFile(io.BytesIO(archive)) as z:
        for task in ("gsm8k", "mmlu"):
            segment = f"/routellm/evals/{task}/"
            paths = sorted(x for x in z.namelist() if segment in x)
            rejects, = [x for x in paths if x.endswith("contaminated_prompts.jsonl")]
            excluded = set(pd.read_json(io.BytesIO(z.read(rejects)), lines=True).eval_prompt)
            for csv in (p for p in paths if p.endswith(".csv")):
                frame = pd.read_csv(io.BytesIO(z.read(csv)), usecols=[
                    "prompt", "gpt-4-1106-preview", "mistralai/Mixtral-8x7B-Instruct-v0.1"
                ])
                frame = frame.rename(columns={
                    "gpt-4-1106-preview": "reference",
                    "mistralai/Mixtral-8x7B-Instruct-v0.1": "alternate",
                })
                assert frame.reference.dtype == frame.alternate.dtype == bool
                frames.append(frame[~frame.prompt.isin(excluded)].assign(task=task))
    result = pd.concat(frames).drop_duplicates("prompt").reset_index(drop=True)
    result["id"] = result.prompt.map(lambda p: hashlib.sha256(p.encode()).hexdigest())
    assert len(result) == 15239
    return result


def pick(order, budget, groups=None, counts=None):
    if counts is not None:
        order = np.concatenate([order[groups[order] == group][:limit]
                                for group, limit in counts.items()])
    selected = np.zeros(len(groups) if groups is not None else len(order), dtype=bool)
    selected[order[:budget]] = True
    assert selected.sum() == budget
    return selected


def policies(test, budget):
    task = test.task.to_numpy()
    orders = {target: np.argsort(test[target].to_numpy(), kind="stable")
              for target in ("net", "gross", "flat_net", "flat_gross")}
    out = {target: pick(order, budget) for target, order in orders.items()}
    for name, allocation, ranking in [
        ("gross_quota_net_order", "gross", "net"),
        ("net_quota_gross_order", "net", "gross"),
        ("flat_signed", "flat_net", "net"), ("flat_positive", "flat_gross", "net"),
    ]:
        counts = {group: int(out[allocation][task == group].sum()) for group in set(task)}
        out[name] = pick(orders[ranking], budget, task, counts)
        assert all(out[name][task == group].sum() == count for group, count in counts.items())
    for key in ("flat_net", "flat_gross"):
        del out[key]
    out["random_expectation"] = np.full(len(test), budget / len(test))
    return out


def count_interval(population, sampled, events, tail=ALPHA_TAIL):
    """Invert exact one-sided tails in the unknown finite event count."""
    if sampled == population:
        return events, events
    lower, upper = events, population - sampled + events
    l, r = lower, upper
    while l < r:
        m = (l + r) // 2
        if hypergeom.sf(events - 1, population, m, sampled) >= tail:
            r = m
        else:
            l = m + 1
    lo = l
    l, r = lower, upper
    while l < r:
        m = (l + r + 1) // 2
        if hypergeom.cdf(events, population, m, sampled) >= tail:
            l = m
        else:
            r = m - 1
    return lo, l


def audit(name, group, a, b, delta):
    # Only disagreement rows can contribute to the difference. Their counts
    # and group memberships are known before revealing any outcomes.
    stage = []
    strata = [(g, np.flatnonzero((group == g) & (a != b)), np.sum(group == g))
              for g in sorted(set(group))]
    for seed in range(30):
        rng = np.random.default_rng(30100 + seed)
        orders = [(g, rng.permutation(idx), n) for g, idx, n in strata]
        for fraction in (0.25, 0.50, 0.75, 1.0):
            row = dict(workload=name, seed=seed, audit_fraction=fraction, audited=0,
                       disagreements=sum(len(z) for _, z, _ in orders))
            sum_lo = sum_hi = 0
            for task, order, n in orders:
                sample = order[:int(np.ceil(len(order) * fraction))]
                d = (a[sample].astype(int) - b[sample].astype(int)) * delta[sample]
                win = count_interval(len(order), len(sample), int(np.sum(d > 0)))
                loss = count_interval(len(order), len(sample), int(np.sum(d < 0)))
                lo, hi = win[0] - loss[1], win[1] - loss[0]
                row[task + "_lower_pp"] = 100 * lo / n
                row[task + "_upper_pp"] = 100 * hi / n
                row["audited"] += len(sample)
                sum_lo += lo
                sum_hi += hi
            row["pooled_lower_pp"] = 100 * sum_lo / len(group)
            row["pooled_upper_pp"] = 100 * sum_hi / len(group)
            row["approved"] = (sum_lo >= 0 and row["gsm8k_lower_pp"] >= -1
                               and row["mmlu_lower_pp"] >= -1)
            stage.append(row)
    return stage


def run(path):
    all_rows = load(path)
    dev, hold = train_test_split(all_rows, test_size=0.5, random_state=3179,
                                  stratify=all_rows.task)
    hold = hold.sample(frac=1, random_state=7347).copy()
    assert not set(dev.id) & set(hold.id)
    for task, cal in dev.groupby("task"):
        test = hold[hold.task == task]
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=3,
                                 max_features=20000)
        x = tfidf.fit_transform(cal.prompt)
        delta = cal.reference.to_numpy(int) - cal.alternate.to_numpy(int)
        y = np.c_[delta, delta.clip(0)]
        estimator = Ridge(alpha=2, solver="lsqr", tol=1e-7).fit(x, y)
        hold.loc[test.index, ["net", "gross"]] = estimator.predict(tfidf.transform(test.prompt))
        hold.loc[test.index, ["flat_net", "flat_gross"]] = y.mean(0)
    balanced = pd.concat([d.sample(n=600, random_state=3921)
                          for _, d in hold.groupby("task")]).sample(frac=1, random_state=7347)
    # Outcomes enter only after constructing model-call assignments.
    rows = []
    audits = []
    for name, test in [("original_mix", hold), ("balanced", balanced)]:
        group = test.task.to_numpy()
        ref = test.reference.to_numpy(int)
        delta = ref - test.alternate.to_numpy(int)
        for frac in (0.25, 0.50, 0.75):
            budget = int(len(test) * frac)
            masks = policies(test, budget)
            for policy, mask in masks.items():
                for g in ("pooled", "gsm8k", "mmlu"):
                    ids = np.ones(len(test), bool) if g == "pooled" else group == g
                    r = mask[ids]
                    d = delta[ids]
                    rows.append(dict(workload=name, budget_fraction=frac, budget=budget,
                                     policy=policy, task=g, n=int(ids.sum()), alternate=r.sum(),
                                     accuracy_pct=100 * (ref[ids] - r*d).mean(),
                                     negative_flip_pct=100 * np.mean(r * d.clip(0)),
                                     favorable_flip_pct=100 * np.mean(r * (-d).clip(0))))
            if frac == 0.50:
                audits.extend(audit(name, group, masks["net"], masks["gross"], delta))
    OUT.mkdir(exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "replay.csv", index=False)
    pd.DataFrame(audits).to_csv(OUT / "audit.csv", index=False)
    hold[["id", "task", "net", "gross", "flat_net", "flat_gross"]].assign(
        balanced=hold.id.isin(balanced.id)
    ).to_csv(OUT / "heldout_scores.csv", index=False)
    print(scores.query("budget_fraction==0.5 and policy in ['net','gross','flat_signed']")
          .round(4).to_string(index=False))
    print(pd.DataFrame(audits).groupby(["workload", "audit_fraction"]).mean(numeric_only=True)
          .round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=DATA / "source.zip")
    run(p.parse_args().archive)
