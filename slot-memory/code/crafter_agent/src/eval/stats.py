from math import comb
from statistics import mean

import numpy as np


def linear_slope(scores):
    if len(scores) < 2:
        return None
    return float(np.polyfit(np.arange(len(scores)), scores, 1)[0])


def paired_difference(left, right, *, binary=False, draws=10_000, seed=0):
    if not left or len(left) != len(right):
        raise ValueError("Paired contrasts require equal nonempty samples")
    values = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Paired contrasts require finite observations")
    wins = int((values > 0).sum())
    losses = int((values < 0).sum())
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975]).tolist()
    discordant = wins + losses
    if binary or discordant <= 60:
        pvalue = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1))
                     / 2 ** discordant)
    else:
        from scipy.stats import binomtest

        pvalue = float(binomtest(wins, discordant).pvalue)
    return dict(n=len(values), paired_diff=float(mean(values)), ci_low=low, ci_high=high,
                wins=wins, losses=losses, ties=len(values) - discordant, pvalue=pvalue,
                test="exact_mcnemar" if binary else "paired_sign")


def holm(rows):
    ordered = sorted(rows, key=lambda row: row["pvalue"])
    running = 0.0
    for index, row in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - index) * row["pvalue"]))
        row["pvalue_holm"] = running
    return rows
