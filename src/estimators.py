"""The nine covariance predictors of Section 7.1.

QIS, constant-correlation (CC) and single-index (SI) shrinkage follow the code
published by Ledoit and Wolf (https://github.com/pald22/covShrinkage), written in
numpy. All estimators take returns ``x`` of shape (n, p).
"""

import numpy as np
from sklearn.covariance import LedoitWolf, OAS

from src import config


def sample_cov(x: np.ndarray) -> np.ndarray:
    """Demeaned sample covariance with divisor n - 1.

    Sections 7-8 do not specify the divisor; numpy.cov is used as in the authors'
    code/e1_rank_reversal.py. GMV weights do not depend on it.
    """
    return np.cov(x, rowvar=False)


def lw_intensity(x: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Ledoit-Wolf (2004b) intensity rho = min(b^2, d^2)/d^2 (Section 5).

    Returns (rho, S, m) with S the sample covariance and m = tr(S)/p.
    """
    n, p = x.shape
    centred = x - x.mean(axis=0)
    s = centred.T @ centred / n
    m = np.trace(s) / p
    d2 = np.sum((s - m * np.eye(p)) ** 2) / p
    b_bar2 = (np.sum(np.sum(centred**2, axis=1) ** 2) / n**2 - np.sum(s**2) / n) / p
    rho = min(b_bar2, d2) / d2 if d2 > 0 else 1.0
    return float(rho), s, float(m)


def ledoit_wolf(x: np.ndarray) -> np.ndarray:
    """Linear shrinkage towards the scaled identity, rho m I + (1 - rho) S."""
    rho, s, m = lw_intensity(x)
    return rho * m * np.eye(x.shape[1]) + (1.0 - rho) * s


def _demeaned(x: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Demeaned data, effective sample size n - 1 and the covariance (covShrinkage)."""
    y = x - x.mean(axis=0)
    n = len(x) - 1
    return y, n, y.T @ y / n


def _shrink_to(target: np.ndarray, sample: np.ndarray, pi_hat: float,
               rho_hat: float, n: int) -> tuple[np.ndarray, float]:
    """Common final step of the Ledoit-Wolf structured-target estimators."""
    gamma_hat = np.sum((sample - target) ** 2)
    shrinkage = max(0.0, min(1.0, (pi_hat - rho_hat) / gamma_hat / n))
    return shrinkage * target + (1.0 - shrinkage) * sample, shrinkage


def constant_correlation(x: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2004a) shrinkage towards constant correlation (covCor)."""
    y, n, sample = _demeaned(x)
    p = x.shape[1]
    var = np.diag(sample)
    std = np.sqrt(var)
    r_bar = (np.sum(sample / np.outer(std, std)) - p) / (p * (p - 1))
    target = r_bar * np.outer(std, std)
    np.fill_diagonal(target, var)
    y2 = y**2
    pi_mat = y2.T @ y2 / n - sample**2
    theta = (y**3).T @ y / n - var[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    rho_hat = np.trace(pi_mat) + r_bar * np.sum(np.outer(1.0 / std, std) * theta)
    return _shrink_to(target, sample, pi_mat.sum(), rho_hat, n)[0]


def single_index(x: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2003) shrinkage towards the market model (covMarket).

    The market factor is the equally weighted average of the p series.
    """
    y, n, sample = _demeaned(x)
    market = y.mean(axis=1)
    cov_mkt = y.T @ market / n
    var_mkt = market @ market / n
    target = np.outer(cov_mkt, cov_mkt) / var_mkt
    np.fill_diagonal(target, np.diag(sample))
    y2 = y**2
    pi_mat = y2.T @ y2 / n - sample**2
    temp = y * market[:, None]
    v1 = y2.T @ temp / n - cov_mkt[:, None] * sample
    r_off1 = (np.sum(v1 * cov_mkt[None, :]) - np.sum(np.diag(v1) * cov_mkt)) / var_mkt
    v3 = temp.T @ temp / n - var_mkt * sample
    r_off3 = (np.sum(v3 * np.outer(cov_mkt, cov_mkt))
              - np.sum(np.diag(v3) * cov_mkt**2)) / var_mkt**2
    rho_hat = np.trace(pi_mat) + 2.0 * r_off1 - r_off3
    return _shrink_to(target, sample, pi_mat.sum(), rho_hat, n)[0]


def qis(x: np.ndarray) -> np.ndarray:
    """Quadratic-inverse nonlinear shrinkage (Ledoit and Wolf 2022, QIS)."""
    _, n, sample = _demeaned(x)
    p = x.shape[1]
    c = p / n
    lam, u = np.linalg.eigh((sample + sample.T) / 2)
    lam = lam.clip(min=0)
    h = min(c**2, 1 / c**2) ** 0.35 / p**0.35
    inv_lam = 1.0 / lam[max(1, p - n + 1) - 1 : p]
    # entry (j, i) holds 1/lambda_j - 1/lambda_i
    diff = inv_lam[:, None] - inv_lam[None, :]
    denom = diff**2 + (inv_lam[:, None] * h) ** 2
    theta = np.mean(inv_lam[:, None] * diff / denom, axis=0)
    h_theta = np.mean(inv_lam[:, None] ** 2 * h / denom, axis=0)
    a_theta2 = theta**2 + h_theta**2
    if p <= n:
        delta = 1.0 / ((1 - c) ** 2 * inv_lam + 2 * c * (1 - c) * inv_lam * theta
                       + c**2 * inv_lam * a_theta2)
    else:
        delta0 = 1.0 / ((c - 1) * np.mean(inv_lam))
        delta = np.concatenate((np.full(p - n, delta0), 1.0 / (inv_lam * a_theta2)))
    delta = delta * (lam.sum() / delta.sum())
    return (u * delta) @ u.T


def oas(x: np.ndarray) -> np.ndarray:
    """Oracle approximating shrinkage (Chen et al. 2010), sklearn OAS."""
    return OAS().fit(x).covariance_


def oas_intensity(x: np.ndarray) -> float:
    """Shrinkage intensity of the OAS estimator (sklearn OAS)."""
    return float(OAS().fit(x).shrinkage_)


def sklearn_ledoit_wolf(x: np.ndarray) -> np.ndarray:
    """sklearn LedoitWolf, the same scaled-identity estimator as ``ledoit_wolf``."""
    return LedoitWolf().fit(x).covariance_


def single_index_model(x: np.ndarray) -> np.ndarray:
    """Single-index factor model with the equally weighted market as factor.

    OLS betas and a diagonal residual covariance (SIM, Section 7.1).
    """
    y = x - x.mean(axis=0)
    market = y.mean(axis=1)
    beta = y.T @ market / (market @ market)
    residual = y - np.outer(market, beta)
    var_mkt = market @ market / (len(x) - 1)
    return var_mkt * np.outer(beta, beta) + np.diag(residual.var(axis=0, ddof=1))


def diagonal(x: np.ndarray) -> np.ndarray:
    """Diagonal of the sample covariance."""
    return np.diag(x.var(axis=0, ddof=1))


def scaled_identity(x: np.ndarray) -> np.ndarray:
    """tr(S)/p I, whose GMV portfolio is 1/N."""
    return x.var(axis=0, ddof=1).mean() * np.eye(x.shape[1])


ESTIMATORS = dict(zip(config.PREDICTORS, (
    sample_cov, ledoit_wolf, oas, qis, constant_correlation, single_index,
    single_index_model, diagonal, scaled_identity,
)))


def estimate_all(x: np.ndarray) -> np.ndarray:
    """All predictors in the order of ``config.PREDICTORS``, shape (9, p, p)."""
    assert x.ndim == 2 and len(x) > 2, "returns must be (n, p) with n > 2"
    return np.stack([ESTIMATORS[name](x) for name in config.PREDICTORS])
