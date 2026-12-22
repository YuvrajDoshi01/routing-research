"""Fixed pre-call price-pool comparison on the pinned zero-shot RouterBench archive."""
import argparse
import ast
import hashlib
import io
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
DIGEST = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"
REFERENCE = "gpt-4-1106-preview"
ALTERNATES = ["gpt-3.5-turbo-1106", "mistralai/mixtral-8x7b-chat"]
ENDPOINTS = [REFERENCE, *ALTERNATES]
TASKS = ["mmlu", "hellaswag", "arc-challenge", "winogrande"]
BUDGETS = [25, 50, 75]
PRICE_TICK = 0.0001


class RouterBenchUnpickler(pickle.Unpickler):
    """Load exact pinned source with only the pandas and NumPy constructors it uses."""
    allowed = {
        "pandas.core.frame.DataFrame", "pandas.core.internals.managers.BlockManager",
        "pandas._libs.internals._unpickle_block", "numpy.core.multiarray._reconstruct",
        "numpy.ndarray", "numpy.dtype", "builtins.slice", "numpy.core.numeric._frombuffer",
        "pandas.core.indexes.base._new_Index", "pandas.core.indexes.base.Index",
        "pandas.core.indexes.range.RangeIndex",
    }

    def find_class(self, module, name):
        if f"{module}.{name}" not in self.allowed:
            raise ValueError(f"Unexpected constructor {module}.{name}")
        return super().find_class(module.replace("numpy.core.", "numpy._core."), name)


def literal_string(value):
    if not isinstance(value, str):
        return ""
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return ""
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], str):
        return ""
    return items[0].strip()


def read(data):
    raw = data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Input differs from the pinned RouterBench zero-shot archive")
    frame = RouterBenchUnpickler(io.BytesIO(raw)).load()
    frame["task"] = frame.eval_name.str.replace("^mmlu-.*", "mmlu", regex=True)
    frame = frame[frame.task.isin(TASKS)].drop_duplicates("sample_id", keep=False).copy()
    frame["text"] = frame.prompt.map(literal_string)
    keep = ~frame.text.duplicated(keep=False) & frame.text.ne("")
    for model in ENDPOINTS:
        cost = frame[model + "|total_cost"].to_numpy(float)
        keep &= frame[model].isin([0, 1]) & np.isfinite(cost) & (cost > 0)
        keep &= frame[model + "|model_response"].map(literal_string).ne("")
    frame = frame.loc[keep].sort_values("sample_id")
    assert frame.sample_id.is_unique and frame.text.is_unique
    return frame


def fit_predictions(text, lengths, task, outcomes, costs, train, test):
    n = len(test)
    score = np.empty((n, 2 * len(ALTERNATES)))
    means = np.empty_like(score)
    price = np.empty((n, len(ENDPOINTS)))
    for group in TASKS:
        tr = train[task[train] == group]
        loc = np.flatnonzero(task[test] == group)
        te = test[loc]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000)
        x = vectorizer.fit_transform(text[tr])
        gap = outcomes[tr, 0, None] - outcomes[tr, 1:]
        target = np.column_stack([gap, gap.clip(0)])
        model = Ridge(alpha=2, solver="lsqr", tol=1e-6).fit(x, target)
        score[loc] = model.predict(vectorizer.transform(text[te]))
        means[loc] = target.mean(0)
        cuts = np.unique(np.quantile(lengths[tr], [0.25, 0.5, 0.75]))
        btr = np.searchsorted(cuts, lengths[tr], side="right")
        bte = np.searchsorted(cuts, lengths[te], side="right")
        for band in np.unique(bte):
            sample = costs[tr[btr == band]]
            price[loc[bte == band]] = sample.mean(0) if len(sample) else costs[tr].mean(0)
    return score, means, price


def pool_counts(ticks, budget):
    """Use proportional integer quotas with a deterministic largest-remainder rule."""
    _, counts = np.unique(ticks, return_counts=True)
    initial = counts * budget // 100
    missing = len(ticks) * budget // 100 - initial.sum()
    order = np.argsort(-(counts * budget % 100), kind="stable")
    initial[order[:missing]] += 1
    assert initial.sum() == len(ticks) * budget // 100
    assert (initial <= counts).all()
    return initial


def allocate(ticks, quotas, score):
    selected = np.zeros(len(ticks), dtype=bool)
    for val, count in zip(np.unique(ticks), quotas, strict=True):
        pool = np.flatnonzero(ticks == val)
        selected[pool[np.argsort(score[pool], kind="stable")[:count]]] = True
    return selected


def evaluate(frame, seeds):
    text = frame.text.to_numpy()
    lengths = frame.text.str.len().to_numpy()
    task = frame.task.to_numpy()
    outcomes = frame[ENDPOINTS].to_numpy(int)
    costs = frame[[m + "|total_cost" for m in ENDPOINTS]].to_numpy(float)
    rows, groups, calibration_rows = [], [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed + 830)
        splitter = StratifiedKFold(2, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(splitter.split(text, task)):
            test = rng.permutation(test)  # Shared outcome-independent tie keys.
            score, means, prices = fit_predictions(text, lengths, task, outcomes, costs, train, test)
            y, actual = outcomes[test], costs[test]
            random = rng.random(len(test))
            for a, name in enumerate(ALTERNATES):
                saving = prices[:, 0] - prices[:, a + 1]
                ticks = np.rint(saving / PRICE_TICK).astype(int)
                reference_estimate = float(prices[:, 0].sum())
                cost_error = (actual[:, 0] - actual[:, a + 1]) - saving
                calibration_rows.append(dict(seed=seed, fold=fold, alternate=name,
                    n=len(test), price_pools=np.unique(ticks).size,
                    mean_signed_savings_error_usd=cost_error.mean(),
                    mean_absolute_savings_error_usd=np.abs(cost_error).mean()))
                targets = dict(signed_ridge=score[:, a], gross_ridge=score[:, a + len(ALTERNATES)],
                               signed_task=means[:, a], gross_task=means[:, a + len(ALTERNATES)],
                               random=random)
                for budget in BUDGETS:
                    quotas = pool_counts(ticks, budget)
                    exact_ticks = int(np.unique(ticks) @ quotas)
                    planned = reference_estimate - exact_ticks * PRICE_TICK
                    for policy, order in targets.items():
                        route = allocate(ticks, quotas, order)
                        assert route.sum() == quotas.sum() and ticks[route].sum() == exact_ticks
                        delta = y[:, a + 1] - y[:, 0]
                        given = np.where(route, y[:, a + 1], y[:, 0])
                        actual_spent = float(np.where(route, actual[:, a + 1], actual[:, 0]).sum())
                        base = float(actual[:, 0].sum())
                        rows.append(dict(seed=seed, fold=fold, alternate=name, budget_pct=budget,
                            policy=policy, n=len(test), calls=int(route.sum()),
                            planned_usd=planned, planned_reference_usd=reference_estimate,
                            planned_savings_ticks=exact_ticks, actual_usd=actual_spent,
                            actual_reference_usd=base, correct=int(given.sum()),
                            reference_correct=int(y[:, 0].sum()),
                            neg_flip=int((route & (delta < 0)).sum()),
                            pos_flip=int((route & (delta > 0)).sum())))
                        for g in TASKS:
                            j = task[test] == g
                            groups.append(dict(seed=seed, fold=fold, alternate=name, budget_pct=budget,
                                policy=policy, task=g, n=int(j.sum()), calls=int((route & j).sum()),
                                correct=int(given[j].sum()), reference_correct=int(y[j, 0].sum()),
                                neg_flip=int((route & (delta < 0) & j).sum()),
                                pos_flip=int((route & (delta > 0) & j).sum())))
        print(f"Finished seed {seed}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(groups), pd.DataFrame(calibration_rows)


def write(rows, groups, error):
    rows.to_csv(HERE / "raw.csv", index=False)
    groups.to_csv(HERE / "tasks.csv", index=False)
    error.to_csv(HERE / "price_error.csv", index=False)
    group_cols = ["seed", "alternate", "budget_pct", "policy"]
    totals = rows.drop(columns="fold").groupby(group_cols).sum(numeric_only=True)
    totals["accuracy_pct"] = 100 * totals.correct / totals.n
    totals["accuracy_loss_pp"] = 100 * (totals.reference_correct - totals.correct) / totals.n
    totals["flip_pct"] = 100 * totals.neg_flip / totals.n
    totals["actual_saving_pct"] = 100 * (1 - totals.actual_usd / totals.actual_reference_usd)
    split_results = totals.reset_index()
    paired = split_results.set_index(group_cols).unstack("policy")
    signed, gross = (paired.xs(name, axis=1, level=1)
                     for name in ["signed_ridge", "gross_ridge"])
    diff = pd.DataFrame({
        "flip_reduction_pp": signed.flip_pct - gross.flip_pct,
        "accuracy_gain_pp": gross.accuracy_pct - signed.accuracy_pct,
        "added_actual_usd": gross.actual_usd - signed.actual_usd,
        "added_share_reference_bill_pp": signed.actual_saving_pct - gross.actual_saving_pct,
    })
    assert np.array_equal(signed.planned_savings_ticks, gross.planned_savings_ticks)
    assert np.array_equal(signed.calls, gross.calls)
    split_results.to_csv(HERE / "splits.csv", index=False)
    diff.to_csv(HERE / "paired.csv")
    summary = totals.reset_index().drop(columns="seed").groupby(group_cols[1:]).mean()
    summary.to_csv(HERE / "summary.csv")
    print(diff.groupby(["alternate", "budget_pct"]).mean().round(5).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "data/routerbench_0shot.pkl")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    frame = read(args.data)
    print(frame.task.value_counts().to_string(), flush=True)
    write(*evaluate(frame, args.seeds))


if __name__ == "__main__":
    main()
