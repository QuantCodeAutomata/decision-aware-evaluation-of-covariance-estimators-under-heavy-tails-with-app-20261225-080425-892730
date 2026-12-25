"""Stochastic volatility of Assumption 3 and the effective sample size (Section 4)."""

import numpy as np
from scipy.optimize import brentq

from src import config


def moment_a(beta: float, gamma: float, a: float,
             nodes: int = config.SV_QUAD_NODES) -> float:
    """E[(beta + gamma eta^2)^a] for eta ~ N(0, 1) by Gauss-Hermite quadrature."""
    x, weights = np.polynomial.hermite_e.hermegauss(nodes)
    return float(np.sum(weights * (beta + gamma * x**2) ** a) / np.sqrt(2 * np.pi))


def solve_gamma(beta: float, kappa: float) -> float:
    """gamma > 0 with E[A^(kappa/2)] = 1, so that h has tail index kappa / 2."""
    assert 0 <= beta < 1 and kappa > 2, "need beta in [0, 1) and kappa > 2"
    return float(brentq(lambda g: moment_a(beta, g, kappa / 2) - 1.0, 1e-8,
                        1.0 - beta - 1e-9, xtol=1e-14))


def mean_volatility(beta: float, gamma: float, omega: float = config.SV_OMEGA) -> float:
    """E[h] = omega / (1 - E[A])."""
    return omega / (1.0 - beta - gamma)


def inverse_effective_size(h: np.ndarray) -> np.ndarray:
    """1/n_eff = sum h_t^2 / (sum h_t)^2 along the last axis (Section 4.1)."""
    return np.sum(h**2, axis=-1) / np.sum(h, axis=-1) ** 2
