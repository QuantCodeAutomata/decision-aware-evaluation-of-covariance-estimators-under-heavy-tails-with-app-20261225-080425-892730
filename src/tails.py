"""Hill tail-index estimates and GARCH(1,1) filtering (Section 8.1)."""

import numpy as np
from arch import arch_model

from src import config


def hill(x: np.ndarray, fraction: float = config.HILL_FRACTION) -> float:
    """Hill estimate of the tail index from the largest share of ``|x|``.

    With m = floor(fraction * T) and |x|_(1) >= |x|_(2) >= ... the estimate is
    m / sum_{i<=m} log(|x|_(i) / |x|_(m+1)).
    """
    ordered = np.sort(np.abs(np.asarray(x, dtype=float)))[::-1]
    m = int(fraction * len(ordered))
    if m < 1 or ordered[m] <= 0:
        raise ValueError("not enough positive observations for the Hill estimator")
    return float(m / np.sum(np.log(ordered[:m] / ordered[m])))


def garch_filter(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Standardized residuals and persistence of a Gaussian QML GARCH(1,1).

    ``arch`` constant mean with GARCH(1,1) errors; returns are passed in percent,
    the scale the optimizer expects.
    """
    result = arch_model(np.asarray(returns) * 100.0, mean="Constant", vol="GARCH",
                        p=1, q=1, dist="normal").fit(disp="off")
    if result.convergence_flag != 0:
        raise RuntimeError(f"GARCH fit did not converge (flag {result.convergence_flag})")
    persistence = float(result.params["alpha[1]"] + result.params["beta[1]"])
    return np.asarray(result.std_resid), persistence


def tail_indices(returns: np.ndarray) -> dict:
    """Raw and GARCH-filtered Hill estimates of one return series."""
    residuals, persistence = garch_filter(returns)
    return {"raw": hill(returns), "garch": hill(residuals), "persistence": persistence}
