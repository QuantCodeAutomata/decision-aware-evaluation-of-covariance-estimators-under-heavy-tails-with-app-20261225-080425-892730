"""Rolling-window out-of-sample GMV backtest and reversal tests (Sections 8.2-8.3)."""

from itertools import combinations

import numpy as np
from scipy.stats import kendalltau

from src import config
from src.decision import gmv_weights, statistical_criteria
from src.estimators import estimate_all, sample_cov
from src.inference import median_gap_test, subsampled_sn_test


def rebalance_dates(n_days: int, window: int, hold: int = config.BT_HOLD,
                    proxy: int = config.BT_PROXY) -> range:
    """Indices t of the first holding day; the proxy window [t, t + proxy) must fit."""
    return range(window, n_days - proxy + 1, hold)


def run_setting(returns: np.ndarray, window: int, hold: int = config.BT_HOLD,
                proxy: int = config.BT_PROXY) -> dict[str, np.ndarray]:
    """Backtest every predictor on one panel and window length.

    Weights use days [t - window, t) and are held over [t, t + hold). The
    Frobenius error and condition number are measured against the sample
    covariance of days [t, t + proxy), which never enters the weights.
    Returns ``oos`` (days, 9), ``F`` and ``k`` (rebalances, 9).
    """
    dates = rebalance_dates(len(returns), window, hold, proxy)
    if len(dates) == 0:
        raise ValueError("series too short for this window")
    n_predictors = len(config.PREDICTORS)
    oos = np.empty((len(dates) * hold, n_predictors))
    frob = np.empty((len(dates), n_predictors))
    cond = np.empty((len(dates), n_predictors))
    for k, t in enumerate(dates):
        estimates = estimate_all(returns[t - window:t])
        oos[k * hold:(k + 1) * hold] = returns[t:t + hold] @ gmv_weights(estimates).T
        criteria = statistical_criteria(estimates, sample_cov(returns[t:t + proxy]))
        frob[k], cond[k] = criteria["F"], criteria["k"]
    return {"oos": oos, "F": frob, "k": cond}


def realized_sd(oos: np.ndarray) -> np.ndarray:
    """Annualized standard deviation about the sample mean, in percent."""
    return oos.std(axis=0, ddof=1) * np.sqrt(config.BT_ANNUALISE) * 100.0


def _tau(x: np.ndarray, y: np.ndarray) -> float:
    return float(kendalltau(x, y).statistic)


def analyse_setting(result: dict[str, np.ndarray]) -> dict:
    """Realized risk, median criteria, rank correlations and tested reversals.

    A reversal is a pair that median Frobenius error and realized risk order
    differently. Its variance gap d_t = r_a^2 - r_b^2 is tested by the
    subsampled self-normalized test, its Frobenius gap by subsampling.
    """
    oos, frob = result["oos"], result["F"]
    sd = realized_sd(oos)
    median_f = np.median(frob, axis=0)
    median_k = np.median(result["k"], axis=0)
    reversals = []
    for a, b in combinations(range(len(sd)), 2):
        if (sd[a] - sd[b]) * (median_f[a] - median_f[b]) >= 0:
            continue
        gap = oos[:, a] ** 2 - oos[:, b] ** 2
        variance = subsampled_sn_test(gap)
        reversals.append({
            "a": config.PREDICTORS[a], "b": config.PREDICTORS[b],
            "sd_a": float(sd[a]), "sd_b": float(sd[b]),
            "F_a": float(median_f[a]), "F_b": float(median_f[b]),
            "variance_significant": variance["reject"],
            "frobenius_significant": median_gap_test(frob[:, a], frob[:, b])["reject"],
            "k_agrees": bool((sd[a] - sd[b]) * (median_k[a] - median_k[b]) > 0),
            "second_moment_agrees": bool(gap.mean() * (sd[a] - sd[b]) > 0),
        })
    return {"sd": sd, "median_F": median_f, "median_k": median_k,
            "tau_F": _tau(sd, median_f), "tau_k": _tau(sd, median_k),
            "reversals": reversals}


def count_reversals(reversals: list[dict]) -> dict[str, int]:
    """Counts of Table 7 over the reversals of several settings."""
    variance = [r for r in reversals if r["variance_significant"]]
    both = [r for r in variance if r["frobenius_significant"]]
    return {
        "reversals": len(reversals),
        "variance_significant": len(variance),
        "variance_significant_by_k": sum(r["k_agrees"] for r in variance),
        "both_significant": len(both),
        "both_significant_by_k": sum(r["k_agrees"] for r in both),
        "pairs_variance": len({(r["a"], r["b"]) for r in variance}),
        "pairs_both": len({(r["a"], r["b"]) for r in both}),
        "second_moment_agrees": sum(r["second_moment_agrees"] for r in variance),
    }
