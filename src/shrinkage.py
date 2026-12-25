"""Shrinkage intensities and losses under heavy tails (Proposition 5.1, Table 10)."""

import numpy as np

from src import decision, estimators

INTENSITIES = ("LW", "CC", "SI", "OAS")


def shrinkage_statistics(x: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Shrinkage sizes and losses of samples ``x`` with shape (reps, n, p).

    Columns: LW intensity, ||CC - S||_F/||S||_F, ||SI - S||_F/||S||_F, OAS
    intensity, relative loss of S and relative loss of LW.
    """
    if x.ndim != 3 or x.shape[2] != len(sigma):
        raise ValueError("x must have shape (reps, n, p) matching sigma")
    out = np.empty((len(x), 6))
    for r, sample in enumerate(x):
        s = estimators.sample_cov(sample)
        norm = np.linalg.norm(s)
        out[r, 0] = estimators.lw_intensity(sample)[0]
        out[r, 1] = np.linalg.norm(estimators.constant_correlation(sample) - s) / norm
        out[r, 2] = np.linalg.norm(estimators.single_index(sample) - s) / norm
        out[r, 3] = estimators.oas_intensity(sample)
        out[r, 4] = decision.relative_loss(s, sigma)
        out[r, 5] = decision.relative_loss(estimators.ledoit_wolf(sample), sigma)
    return out


def loglog_slope(ns: tuple[int, ...], values: np.ndarray) -> float:
    """Least-squares slope of log(values) on log(n)."""
    if len(ns) < 2 or len(ns) != len(values) or np.any(np.asarray(values) <= 0):
        raise ValueError("need at least two positive values, one per sample size")
    return float(np.polyfit(np.log(ns), np.log(values), 1)[0])


def theoretical_slope(kappa: float) -> float:
    """Exponent of the LW intensity: 4/kappa - 2 for kappa < 4, else -1 (Proposition 5.1)."""
    return -1.0 if kappa >= 4 else 4.0 / kappa - 2.0
