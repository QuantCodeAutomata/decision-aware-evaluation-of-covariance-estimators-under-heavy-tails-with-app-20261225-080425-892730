"""Sample covariances of many replications accumulated block by block."""

from collections.abc import Iterable, Iterator

import numpy as np

from src import decision


def covariances(blocks: Iterable[np.ndarray]) -> np.ndarray:
    """Demeaned sample covariances (divisor n), shape (reps, p, p).

    Each block holds (reps, t, p) returns; the blocks are consecutive in time.
    """
    count, first, second = 0, 0.0, 0.0
    for x in blocks:
        count += x.shape[1]
        first = first + x.sum(axis=1)
        second = second + x.transpose(0, 2, 1) @ x
    assert count > 1, "need at least two observations"
    mean = first / count
    return second / count - mean[:, :, None] * mean[:, None, :]


def volatility_statistics(
        blocks: Iterable[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample covariances, 1/n_eff and mean volatility from blocks (h, X)."""
    totals = {"count": 0, "h": 0.0, "h2": 0.0}

    def returns() -> Iterator[np.ndarray]:
        for h, x in blocks:
            totals["count"] += h.shape[1]
            totals["h"] = totals["h"] + h.sum(axis=1)
            totals["h2"] = totals["h2"] + (h**2).sum(axis=1)
            yield x

    covs = covariances(returns())
    return covs, totals["h2"] / totals["h"] ** 2, totals["h"] / totals["count"]


def loss_and_sample_size(blocks: Iterable[tuple[np.ndarray, np.ndarray]],
                         sigma: np.ndarray) -> np.ndarray:
    """(RL_n, 1/n_eff, h_bar_n) of each path in blocks (h, X), shape (3, reps)."""
    covs, inverse_neff, mean_h = volatility_statistics(blocks)
    return np.vstack([decision.relative_loss(covs, sigma), inverse_neff, mean_h])


def ratio_summary(loss: np.ndarray, inverse_neff: np.ndarray, n: int, p: int,
                  a: float) -> dict[str, float]:
    """Mean loss, n^(a-1) E[RL_n] and E[RL_n] / ((p-1) E[1/n_eff]) with standard errors."""
    reps = len(loss)
    scaled_neff = (p - 1) * inverse_neff.mean()
    ratio = loss.mean() / scaled_neff
    return {
        "mean_loss": float(loss.mean()),
        "mean_inverse_neff": float(inverse_neff.mean()),
        "scaled_mean_loss": float(n ** (a - 1) * loss.mean()),
        "scaled_mean_loss_se": float(n ** (a - 1) * loss.std(ddof=1) / np.sqrt(reps)),
        "scaled_inverse_neff": float(n ** (a - 1) * inverse_neff.mean()),
        "ratio": float(ratio),
        # delta-method standard error of a ratio of two means over the same paths
        "ratio_se": float((loss - ratio * (p - 1) * inverse_neff).std(ddof=1)
                          / (np.sqrt(reps) * scaled_neff)),
    }
