"""Rank reversals between statistical criteria and the decision loss (Section 7)."""

from itertools import combinations

import numpy as np
from scipy.stats import kendalltau, rankdata

from src import config
from src.decision import inv_sqrt, relative_loss, statistical_criteria
from src.estimators import estimate_all

CRITERIA = ("RL", "F", "F_star", "k", "g2")


def replication_metrics(x: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Loss and statistical criteria of all predictors, shape (reps, 9, 5).

    ``x`` holds returns of shape (reps, n, p); columns follow ``CRITERIA``.
    """
    root_inv = inv_sqrt(sigma)
    out = np.empty((len(x), len(config.PREDICTORS), len(CRITERIA)))
    for r, sample in enumerate(x):
        estimates = estimate_all(sample)
        criteria = statistical_criteria(estimates, sigma, root_inv)
        out[r, :, 0] = relative_loss(estimates, sigma)
        for column, name in enumerate(CRITERIA[1:], start=1):
            out[r, :, column] = criteria[name]
    return out


def bootstrap_medians(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Medians of ``values`` (reps, predictors) over resamples (B, reps)."""
    return np.stack([np.median(column[indices], axis=1) for column in values.T], axis=1)


def analyse_cell(metrics: np.ndarray, rng: np.random.Generator,
                 n_boot: int = config.S7_BOOT) -> dict:
    """Median rankings, Kendall tau and reversals of one cell (Section 7.1).

    A pair is a reversal when median F and median RL order it differently; it
    is significant when the bootstrap intervals of both median differences
    exclude zero. Replications are resampled jointly across predictors.
    """
    medians = np.median(metrics, axis=0)
    column = {name: medians[:, i] for i, name in enumerate(CRITERIA)}
    tau = {name: float(kendalltau(column["RL"], column[name]).statistic)
           for name in CRITERIA[1:]}
    indices = rng.integers(0, len(metrics), (n_boot, len(metrics)))
    boot_rl = bootstrap_medians(metrics[:, :, 0], indices)
    boot_f = bootstrap_medians(metrics[:, :, 1], indices)
    quantiles = [(1 - config.S7_CI_LEVEL) / 2, (1 + config.S7_CI_LEVEL) / 2]

    reversals = []
    for a, b in combinations(range(len(config.PREDICTORS)), 2):
        diff = {name: values[a] - values[b] for name, values in column.items()}
        if diff["RL"] * diff["F"] >= 0:
            continue
        excludes_zero = []
        for boot in (boot_rl, boot_f):
            low, high = np.quantile(boot[:, a] - boot[:, b], quantiles)
            excludes_zero.append(low > 0 or high < 0)
        reversals.append({
            "a": config.PREDICTORS[a], "b": config.PREDICTORS[b],
            "significant": bool(all(excludes_zero)),
            "k_agrees": bool(diff["k"] * diff["RL"] > 0),
            "g2_agrees": bool(diff["g2"] * diff["RL"] > 0),
            "survives_F_star": bool(diff["F_star"] * diff["RL"] < 0),
        })
    return {"medians": medians, "tau": tau, "rl_rank": rankdata(column["RL"]),
            "reversals": reversals}
