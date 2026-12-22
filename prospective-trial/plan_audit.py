"""Simulate design sensitivity to pilot-specified disagreement outcomes."""
import argparse
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from inference import hypergeom_count_bounds


@lru_cache
def cached_count_bounds(events, population, sample, tail):
    return hypergeom_count_bounds(events, population, sample, tail)


def simulate(plan):
    alpha = plan.get("alpha")
    margin = plan.get("margin_pp")
    replicates = plan.get("replicates")
    fractions = plan.get("audit_fractions")
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    if type(margin) not in (int, float) or not 0 <= margin <= 100:
        raise ValueError("margin_pp must be between 0 and 100")
    if type(replicates) is not int or replicates <= 0:
        raise ValueError("replicates must be a positive integer")
    if not isinstance(fractions, (list, tuple)) or not fractions or any(
        type(fraction) not in (int, float) or not 0 < fraction <= 1 for fraction in fractions
    ):
        raise ValueError("audit_fractions must be a nonempty sequence of numbers in (0, 1]")

    strata = plan["strata"]
    if not strata or not math.isclose(sum(g["weight"] for g in strata), 1.0):
        raise ValueError("Use fixed positive task weights summing to one")
    for g in strata:
        if any(type(g[k]) is not int or g[k] < 0 for k in ("n", "wins", "losses", "ties")):
            raise ValueError("Scenario counts must be nonnegative integers")
        if not 0 <= g["wins"] + g["losses"] + g["ties"] <= g["n"] or not g["n"] or g["weight"] <= 0:
            raise ValueError("Disagreements and weights must fit the registered population")
    rng = np.random.default_rng(plan["seed"])
    alpha_tail = Fraction(str(alpha)) / (2 * len(strata))
    output = []
    for fraction in fractions:
        lows, sample_sizes = [], []
        for group in strata:
            counts = [group[k] for k in ("wins","losses","ties")]
            n = sum(counts)
            m = math.ceil(n * fraction)
            sample_sizes.append(m)
            sample = rng.multivariate_hypergeometric(counts,m,size=replicates)
            limits = []
            for w,l,_ in sample:
                lo = cached_count_bounds(int(w),n,m,alpha_tail)[0]
                hi = cached_count_bounds(int(l),n,m,alpha_tail)[1]
                limits.append(100*(lo-hi)/group["n"])
            lows.append(limits)
        arr = np.array(lows)
        pooled = np.array([g["weight"] for g in strata]) @ arr
        approval = (pooled > 0) & np.all(arr >= -margin,axis=0)
        simulated_pass_rate = float(approval.mean())
        output.append(dict(audit_fraction=fraction, audit_sizes=sample_sizes,
                           mean_pooled_lower_pp=float(pooled.mean()),
                           scenario_pass_rate=simulated_pass_rate,
                           monte_carlo_se=math.sqrt(simulated_pass_rate *
                                      (1-simulated_pass_rate)/replicates)))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenario", type=Path)
    args = p.parse_args()
    print(json.dumps(simulate(json.loads(args.scenario.read_text())),indent=2))
