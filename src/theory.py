"""Limiting constants and limit laws (Theorem 3.4, Proposition 5.1, Theorem 5.2,
Conjecture C.1)."""

from collections.abc import Callable

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as gamma_fn

from src import config, decision


# ---- single-shock constant K (Theorem 3.4) -----------------------------------

def tail_constant(nu: float) -> float:
    """c = (nu/2)^(nu/2) / Gamma(nu/2 + 1): P(sigma^2 > x) ~ c x^(-nu/2)."""
    return float((nu / 2) ** (nu / 2) / gamma_fn(nu / 2 + 1))


def single_shock_cost(u: np.ndarray, c: np.ndarray) -> np.ndarray:
    """phi(u, c) = s^2 c^2 (1 - c^2) / (1 - s c^2)^2 with s = u/(1+u) (Lemma 2.7)."""
    s = u / (1.0 + u)
    return s**2 * c**2 * (1.0 - c**2) / (1.0 - s * c**2) ** 2


def cost_integral(c: float, a: float) -> float:
    """int_0^inf phi(u, c) a u^(-a-1) du for a in (1, 2)."""
    if c <= 0.0 or c >= 1.0:
        return 0.0

    def integrand(u: float) -> float:
        return single_shock_cost(u, c) * a * u ** (-a - 1)

    return quad(integrand, 0, 1, limit=200)[0] + quad(integrand, 1, np.inf, limit=400)[0]


def shock_constant(sigma: np.ndarray, nu: float, draw_y: Callable[[int], np.ndarray],
                   draws: int = config.T1_K_DRAWS, grid: int = config.T1_K_GRID,
                   chunk: int = config.CHUNK) -> tuple[float, float]:
    """K = c E[ ||Y~||^(2a) I(|q' Y~| / ||Y~||) ] with Y~ = Sigma^(-1/2) Y.

    ``draw_y(m)`` returns m marks Y. Returns K and its Monte Carlo standard error.
    """
    a = nu / 2
    root_inv = decision.inv_sqrt(sigma)
    q = decision.market_direction(sigma)
    cosines = np.linspace(0.0, 1.0, grid)
    integrals = np.array([cost_integral(c, a) for c in cosines])
    values = []
    for start in range(0, draws, chunk):
        y = draw_y(min(chunk, draws - start)) @ root_inv
        norm = np.linalg.norm(y, axis=1)
        cosine = np.abs(y @ q) / norm
        values.append(norm ** (2 * a) * np.interp(cosine, cosines, integrals))
    values = np.concatenate(values)
    c = tail_constant(nu)
    return float(c * values.mean()), float(c * values.std() / np.sqrt(len(values)))


# ---- shrunk single-shock constant K_LW (Proposition 5.1) ---------------------

def shrunk_shock_constants(
        sigma: np.ndarray, nu: float, marks: np.ndarray,
        points: int = config.T10_U_POINTS,
        u_range: tuple[float, float] = config.T10_U_RANGE,
) -> tuple[float, float]:
    """(K, K_LW) by integrating the cost of one shock Sigma + u y y' over u.

    The LW estimate after the shock has intensity rho = min(b^2, d^2)/d^2 with
    b^2 = u^2 ||y||^4 / p and d^2 = ||Sigma + u y y' - m I||^2 / p. ``marks`` are
    the draws y. Below u_min the cost is extrapolated as C u^2.
    """
    a, p = nu / 2, len(sigma)
    outer = marks[:, :, None] * marks[:, None, :]
    norm4 = np.sum(marks**2, axis=1) ** 2
    log_u = np.linspace(np.log(u_range[0]), np.log(u_range[1]), points)
    cost_s, cost_lw = np.empty(points), np.empty(points)
    for i, u in enumerate(np.exp(log_u)):
        shocked = sigma + u * outer
        cost_s[i] = decision.relative_loss(shocked, sigma).mean()
        m = np.trace(shocked, axis1=1, axis2=2) / p
        target = m[:, None, None] * np.eye(p)
        d2 = np.sum((shocked - target) ** 2, axis=(1, 2)) / p
        rho = (np.minimum(u**2 * norm4 / p, d2) / d2)[:, None, None]
        shrunk = rho * target + (1 - rho) * shocked
        cost_lw[i] = decision.relative_loss(shrunk, sigma).mean()
    # nu(du) = c a u^(-a-1) du = c a u^(-a) dlog u, trapezoidal rule on the log grid
    weights = tail_constant(nu) * a * np.exp(-a * log_u)
    u_min = u_range[0]
    small = tail_constant(nu) * a * u_min ** (2 - a) / (2 - a) / u_min**2
    values = []
    for cost in (cost_s, cost_lw):
        f = cost * weights
        integral = np.sum((f[1:] + f[:-1]) / 2 * np.diff(log_u))
        values.append(float(integral + cost[0] * small))
    return values[0], values[1]


# ---- volatility clustering constant K_dep (Conjecture C.1) -------------------

def goldie_constant(h: np.ndarray, multipliers: np.ndarray, a: float,
                    omega: float = config.SV_OMEGA) -> float:
    """C_+ = E[(A h + omega)^a - (A h)^a] / (a E[A^a log A]) (Goldie 1991).

    ``h`` are stationary draws; ``multipliers`` are independent draws of A, at
    least as many as ``h``.
    """
    assert len(multipliers) >= len(h)
    product = multipliers[: len(h)] * h
    numerator = np.mean((product + omega) ** a - product**a)
    denominator = a * np.mean(multipliers**a * np.log(multipliers))
    return float(numerator / denominator)


def cluster_integral(head: np.ndarray, tail: np.ndarray, a: float,
                     points: int = config.KDEP_Y_POINTS,
                     y_range: tuple[float, float] = config.KDEP_Y_RANGE) -> float:
    """int_0^inf E[F(I + y T_0) - F(I + y T_1)] a y^(-a-1) dy with T_0 = head + tail.

    Below y_min the integrand is (p - 1) y^2 and is integrated analytically.
    """
    p = head.shape[1]
    q = np.ones(p) / np.sqrt(p)  # the law of the cluster is rotation invariant
    log_y = np.linspace(np.log(y_range[0]), np.log(y_range[1]), points)
    difference = np.empty(points)
    for i, y in enumerate(np.exp(log_y)):
        with_shock = np.eye(p) + y * (head + tail)
        without = np.eye(p) + y * tail
        difference[i] = np.mean(decision.loss_from_whitened(with_shock, q)
                                - decision.loss_from_whitened(without, q))
    values = difference * a * np.exp(-a * log_y)
    integral = float(np.sum((values[1:] + values[:-1]) / 2 * np.diff(log_y)))
    return integral + (p - 1) * a * y_range[0] ** (2 - a) / (2 - a)


# ---- second-order limit (Theorem 5.2, Proposition 5.3) -----------------------

def portfolio_matrices(sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GMV weights w and M = Sigma^(-1) - w w' / V."""
    w = decision.gmv_weights(sigma)
    variance = w @ sigma @ w
    return w, np.linalg.inv(sigma) - np.outer(w, w) / variance


def second_order_limit(
        sigma: np.ndarray, nu: float, arrivals: np.ndarray, marks: np.ndarray,
        remainder_marks: np.ndarray,
) -> np.ndarray:
    """Draws of R* = -2 mu Xi (S* w)' M w / ((S* w)' M (S* w)) (Theorem 5.2).

    ``marks`` (draws, N, p) are N(0, Sigma); they are rescaled to the marks Y of
    X = sigma Y with Cov X = Sigma. ``arrivals`` are the Gamma_i. The series
    remainder beyond N terms is replaced by a Gaussian term built from
    ``remainder_marks`` (draws, K, p) and, in Xi, by its mean.
    """
    a, p = nu / 2, len(sigma)
    scale = (nu - 2) / nu
    marks = marks * np.sqrt(scale)
    remainder_marks = remainder_marks * np.sqrt(scale)
    moment = scale * sigma  # C = E[Y Y']
    w, m_matrix = portfolio_matrices(sigma)
    mu = np.trace(sigma) / p
    d2 = np.sum((sigma - mu * np.eye(p)) ** 2) / p
    terms = arrivals.shape[1]
    index = np.arange(1, terms + 1, dtype=float)
    compensator = a / (a - 1) * (index ** (1 - 1 / a) - (index - 1) ** (1 - 1 / a))
    weights = arrivals ** (-1 / a)
    s_w = (np.einsum("mn,mnp->mp", weights * (marks @ w), marks)
           - compensator.sum() * (moment @ w))
    # sum_{i>N} i^(-2/a), the variance scale of the neglected terms
    tail_variance = terms ** (1 - 2 / a) / (2 / a - 1)
    blocks = remainder_marks.shape[1]
    remainder = (np.einsum("mk,mkp->mp", remainder_marks @ w, remainder_marks)
                 - blocks * (moment @ w)) / np.sqrt(blocks)
    s_w = s_w + np.sqrt(tail_variance) * remainder
    norm4 = np.sum(marks**2, axis=2) ** 2
    xi = (np.sum(arrivals ** (-2 / a) * norm4, axis=1)
          + norm4.mean() * tail_variance) / (p * d2)
    c = tail_constant(nu)
    s_w = c ** (1 / a) * s_w
    xi = c ** (2 / a) * xi
    quadratic = np.einsum("mp,pq,mq->m", s_w, m_matrix, s_w)
    return -2 * mu * xi * (s_w @ m_matrix @ w) / quadratic


def sign_statistic(sigma: np.ndarray, nu: float, arrivals: np.ndarray,
                   marks: np.ndarray) -> np.ndarray:
    """N = sum_i Gamma_i^(-1/a) (Y_i' M w)(Y_i' w) (Proposition 5.3)."""
    w, m_matrix = portfolio_matrices(sigma)
    return np.sum(arrivals ** (-2 / nu) * (marks @ (m_matrix @ w)) * (marks @ w), axis=1)
