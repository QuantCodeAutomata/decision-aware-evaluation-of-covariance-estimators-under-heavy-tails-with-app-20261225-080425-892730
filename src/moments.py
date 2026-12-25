"""Sample covariances of many replications accumulated block by block."""

from collections.abc import Iterable, Iterator

import numpy as np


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
