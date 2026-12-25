"""Tests of equal predictive accuracy (Section 6, Lemma 6.1)."""

import numpy as np
import statsmodels.api as sm

from src import config


def subsample_block(n: int) -> int:
    """Block length floor(1.5 sqrt(n)) (Section 6)."""
    return int(np.floor(config.SUB_BLOCK_FACTOR * np.sqrt(n)))


def _window_sums(values: np.ndarray, width: int) -> np.ndarray:
    total = np.concatenate(([0.0], np.cumsum(values)))
    return total[width:] - total[:-width]


def subsampled_sn_test(d: np.ndarray, block: int | None = None, centred: bool = False,
                       level: float = config.NOMINAL_LEVEL) -> dict[str, float]:
    """Subsampled self-normalized test of E d_t = 0 (Section 6).

    T_n = sum d / sqrt(sum d^2) is compared with the equal-tailed quantiles of the
    same statistic over all overlapping blocks. With ``centred`` the data are
    first centred at the full-sample mean, both for T_n = n dbar / sqrt(sum
    (d - dbar)^2) and for the block sums.
    """
    n = len(d)
    block = subsample_block(n) if block is None else block
    if n < 2 or not 1 < block < n:
        raise ValueError(f"need 1 < block < n, got block={block}, n={n}")
    mean = d.mean() if centred else 0.0
    shifted = d - mean
    squares = _window_sums(shifted**2, block)
    blocks = _window_sums(shifted, block) / np.sqrt(np.where(squares > 0, squares, 1.0))
    numerator = n * mean if centred else d.sum()
    denominator = np.sqrt(np.sum(shifted**2))
    statistic = numerator / denominator if denominator > 0 else 0.0
    low, high = np.quantile(blocks, [level / 2, 1 - level / 2])
    return {"statistic": float(statistic), "lower": float(low), "upper": float(high),
            "reject": bool(statistic < low or statistic > high)}


def equal_variance_portfolios(cov: np.ndarray,
                              raw_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1/N and a second portfolio with the same variance, so that E d_t = 0 (Lemma 6.1).

    ``raw_b`` is normalised to sum to one and then rescaled to the variance of 1/N.
    """
    w_a = np.ones(len(cov)) / len(cov)
    w_b = raw_b / raw_b.sum()
    w_b = w_b * np.sqrt((w_a @ cov @ w_a) / (w_b @ cov @ w_b))
    assert not np.allclose(w_b, w_a) and not np.allclose(w_b, -w_a)
    return w_a, w_b


def newey_west_lag(n: int) -> int:
    """Bartlett bandwidth floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def hac_dm_pvalue(d: np.ndarray) -> float:
    """Diebold-Mariano test with a Newey-West variance (statsmodels HAC)."""
    fit = sm.OLS(d, np.ones((len(d), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": newey_west_lag(len(d))}, use_t=False)
    return float(fit.pvalues[0])


def circular_block_bootstrap_reject(
        d: np.ndarray, rng: np.random.Generator, block: int = config.BOOT_BLOCK,
        resamples: int = config.BOOT_REPS, level: float = config.NOMINAL_LEVEL) -> bool:
    """Reject E d = 0 if the percentile interval of the bootstrap mean excludes zero.

    Blocks of ``block`` days start anywhere on the circle of observations.
    """
    n = len(d)
    if n < block:
        raise ValueError("the sample is shorter than one block")
    wrapped = np.concatenate((d, d[: block - 1]))
    sums = _window_sums(wrapped, block)
    count = int(np.ceil(n / block))
    starts = rng.integers(0, n, (resamples, count))
    means = sums[starts].sum(axis=1) / (count * block)
    low, high = np.quantile(means, [level / 2, 1 - level / 2])
    return bool(low > 0 or high < 0)


def median_gap_test(x: np.ndarray, y: np.ndarray, level: float = config.NOMINAL_LEVEL,
                    block: int | None = None) -> dict[str, float]:
    """Subsampling interval of median(x) - median(y) at rate sqrt(K) (Section 8.3).

    ``x`` and ``y`` are loss series over the same K rebalancing dates.
    """
    k = len(x)
    block = subsample_block(k) if block is None else block
    if len(y) != k or not 1 < block < k:
        raise ValueError("x and y must be equally long and longer than one block")
    gap = np.median(x) - np.median(y)
    windows_x = np.lib.stride_tricks.sliding_window_view(x, block)
    windows_y = np.lib.stride_tricks.sliding_window_view(y, block)
    roots = np.sqrt(block) * (np.median(windows_x, axis=1) - np.median(windows_y, axis=1) - gap)
    low_q, high_q = np.quantile(roots, [level / 2, 1 - level / 2])
    low, high = gap - high_q / np.sqrt(k), gap - low_q / np.sqrt(k)
    return {"gap": float(gap), "lower": float(low), "upper": float(high),
            "reject": bool(low > 0 or high < 0)}
