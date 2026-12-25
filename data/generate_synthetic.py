"""Synthetic data of the paper's simulation experiments.

Covariance designs, return laws, stochastic volatility and GARCH paths, and the
random points of the limit representations. Every function draws from a
generator passed by the caller.
"""

from collections.abc import Callable, Iterator

import numpy as np
from scipy.special import gammaln

from src import config, volatility

Draw = Callable[[np.random.Generator, tuple[int, ...]], np.ndarray]


# ---- covariance designs -----------------------------------------------------

def table1_correlation(p: int = config.T1_P) -> np.ndarray:
    """R: Q diag(lambda) Q' rescaled to unit diagonal (Table 1 caption)."""
    rotation, _ = np.linalg.qr(
        np.random.default_rng(config.T1_ROTATION_SEED).standard_normal((p, p)))
    spectrum = np.linspace(*config.T1_EIG_RANGE, p)
    matrix = rotation @ np.diag(spectrum) @ rotation.T
    scale = np.sqrt(np.diag(matrix))
    return matrix / np.outer(scale, scale)


def one_factor_sigma(p: int, seed: int) -> np.ndarray:
    """One-factor design: loadings and idiosyncratic variances uniform (Section 7.1)."""
    rng = np.random.default_rng(seed)
    loadings = rng.uniform(*config.OF_LOADING, p)
    idiosyncratic = rng.uniform(*config.OF_IDIO, p)
    return np.outer(loadings, loadings) + np.diag(idiosyncratic)


def three_factor_sigma(p: int, seed: int) -> np.ndarray:
    """Three factors of strength 2, 1, 0.5 and log-normal idiosyncratic variances."""
    rng = np.random.default_rng(seed)
    loadings = (rng.standard_normal((p, 3)) * np.array(config.S7_THREE_FACTOR_STRENGTH)
                + np.array(config.S7_THREE_FACTOR_SHIFT))
    idiosyncratic = np.exp(rng.normal(0.0, config.S7_THREE_FACTOR_LOGSD, p))
    return loadings @ loadings.T + np.diag(idiosyncratic)


def ridge_sigma(p: int, seed: int) -> np.ndarray:
    """G G'/p + ridge I with standard normal G (benchmark of Corollary B.1)."""
    g = np.random.default_rng(seed).standard_normal((p, p))
    return g @ g.T / p + config.CB_SIGMA_RIDGE * np.eye(p)


# ---- independent returns ----------------------------------------------------

def skewed_base(z: np.ndarray, delta: float = config.T1_SKEW_DELTA) -> np.ndarray:
    """Y_j = delta |Z_j| + sqrt(1 - delta^2) Z_j (Table 1 caption)."""
    return delta * np.abs(z) + np.sqrt(1.0 - delta**2) * z


def skewed_moments(r: np.ndarray,
                   delta: float = config.T1_SKEW_DELTA) -> tuple[np.ndarray, np.ndarray]:
    """Mean and second moment E[Y Y'] of the skewed base for correlation ``r``."""
    rho = np.clip(r, -1.0, 1.0)
    abs_moment = (2.0 / np.pi) * (np.sqrt(1.0 - rho**2) + rho * np.arcsin(rho))
    np.fill_diagonal(abs_moment, 1.0)
    second = delta**2 * abs_moment + (1.0 - delta**2) * r
    mean = np.full(len(r), delta * np.sqrt(2.0 / np.pi))
    return mean, second


def mixing_moments(nu: float) -> tuple[float, float]:
    """E[sigma] and E[sigma^2] for sigma^2 = 1/W, W ~ chi2_nu / nu."""
    if np.isinf(nu):
        return 1.0, 1.0
    first = np.sqrt(nu / 2) * np.exp(gammaln((nu - 1) / 2) - gammaln(nu / 2))
    return float(first), nu / (nu - 2)


def table1_population(nu: float, skewed: bool) -> np.ndarray:
    """Population covariance of X = sigma Y in the Table 1 design."""
    r = table1_correlation()
    first, second = mixing_moments(nu)
    if not skewed:
        return second * r
    mean, moment = skewed_moments(r)
    return second * moment - first**2 * np.outer(mean, mean)


def mixing_sigma(rng: np.random.Generator, shape: tuple[int, ...], nu: float) -> np.ndarray:
    """sigma = W^{-1/2} with W ~ chi2_nu / nu (ones when nu is infinite)."""
    if np.isinf(nu):
        return np.ones(shape)
    return np.sqrt(nu / rng.chisquare(nu, shape))


def scale_mixture(correlation: np.ndarray, nu: float, skewed: bool = False) -> Draw:
    """Sampler of X = sigma Y with Y built from Z ~ N(0, correlation)."""
    factor = np.linalg.cholesky(correlation)

    def draw(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        y = rng.standard_normal(shape + (len(factor),)) @ factor.T
        if skewed:
            y = skewed_base(y)
        if np.isinf(nu):
            return y
        return y * mixing_sigma(rng, shape, nu)[..., None]

    return draw


def elliptical(sigma: np.ndarray, nu: float) -> Draw:
    """Multivariate t (or Gaussian) with covariance ``sigma``: tau = (nu-2)/chi2_nu."""
    factor = np.linalg.cholesky(sigma)

    def draw(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        x = rng.standard_normal(shape + (len(factor),)) @ factor.T
        if np.isinf(nu):
            return x
        tau = (nu - 2) / rng.chisquare(nu, shape)
        return x * np.sqrt(tau)[..., None]

    return draw


def skew_t_with_covariance(sigma: np.ndarray, nu: float) -> Draw:
    """Skewed scale mixture of Table 1 mapped linearly to covariance ``sigma``."""
    scale = np.sqrt(np.diag(sigma))
    correlation = sigma / np.outer(scale, scale)
    first, second = mixing_moments(nu)
    mean, moment = skewed_moments(correlation)
    raw = second * moment - first**2 * np.outer(mean, mean)
    values, vectors = np.linalg.eigh(raw)
    raw_root_inv = (vectors / np.sqrt(values)) @ vectors.T
    values, vectors = np.linalg.eigh(sigma)
    transform = (vectors * np.sqrt(values)) @ vectors.T @ raw_root_inv
    assert np.allclose(transform @ raw @ transform.T, sigma)
    base = scale_mixture(correlation, nu, skewed=True)

    def draw(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        return base(rng, shape) @ transform.T

    return draw


def skew_t_implied_covariance(sigma: np.ndarray, nu: float) -> tuple[Draw, np.ndarray]:
    """Skewed scale mixture multiplied by sqrt(diag sigma), with its exact covariance.

    Construction of the authors' code/e1b_designs.py: the covariance of the draws
    differs from ``sigma``.
    """
    scale = np.sqrt(np.diag(sigma))
    correlation = sigma / np.outer(scale, scale)
    first, second = mixing_moments(nu)
    mean, moment = skewed_moments(correlation)
    implied = np.outer(scale, scale) * (second * moment - first**2 * np.outer(mean, mean))
    base = scale_mixture(correlation, nu, skewed=True)

    def draw(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        return base(rng, shape) * scale

    return draw, implied


def iid_blocks(rng: np.random.Generator, draw: Draw, reps: int, n: int,
               chunk: int = config.CHUNK) -> Iterator[np.ndarray]:
    """Blocks (reps, t, p) of independent returns that add up to n observations."""
    step = max(1, chunk // reps)
    for start in range(0, n, step):
        yield draw(rng, (reps, min(step, n - start)))


# ---- volatility recursions --------------------------------------------------

def law_sample(rng: np.random.Generator, law: str, sigma: np.ndarray,
               reps: int, n: int) -> np.ndarray:
    """Returns (reps, n, p) of a Section 7.1 law with covariance ``sigma``."""
    if law in ("gauss", "t3", "t5"):
        nu = {"gauss": np.inf, "t3": config.S7_T_NU, "t5": 5.0}[law]
        return elliptical(sigma, nu)(rng, (reps, n))
    if law == "skewt3":
        return skew_t_with_covariance(sigma, config.S7_T_NU)(rng, (reps, n))
    beta = {"sv_slow": config.S7_SV_BETA_SLOW, "sv_fast": config.S7_SV_BETA_FAST}[law]
    gamma = volatility.solve_gamma(beta, config.S7_SV_KAPPA)
    h = np.concatenate(list(stochastic_volatility_blocks(
        rng, reps, n, beta, gamma, config.S7_SV_BURN)), axis=1)
    factor = np.linalg.cholesky(sigma / volatility.mean_volatility(beta, gamma))
    z = rng.standard_normal((reps, n, len(sigma))) @ factor.T
    return np.sqrt(h)[..., None] * z


def centred_skew_marks(sigma: np.ndarray) -> tuple[Draw, np.ndarray]:
    """Skewed marks g(Z) - E g(Z), Z ~ N(0, sigma), and their covariance (Proposition 5.3)."""
    scale = np.sqrt(np.diag(sigma))
    mean, moment = skewed_moments(sigma / np.outer(scale, scale))
    factor = np.linalg.cholesky(sigma)

    def draw(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        z = rng.standard_normal(shape + (len(factor),)) @ factor.T
        return scale * (skewed_base(z / scale) - mean)

    return draw, np.outer(scale, scale) * (moment - np.outer(mean, mean))


def stochastic_volatility_blocks(
        rng: np.random.Generator, reps: int, n: int, beta: float, gamma: float,
        burn: int, omega: float = config.SV_OMEGA, block: int = 512,
) -> Iterator[np.ndarray]:
    """Blocks (reps, t) of h_t = omega + (beta + gamma eta_{t-1}^2) h_{t-1}.

    The recursion starts at omega / (1 - E[A]) and discards ``burn`` steps.
    """
    h = np.full(reps, omega / (1.0 - beta - gamma))
    for start in range(0, burn + n, block):
        length = min(block, burn + n - start)
        a = beta + gamma * rng.standard_normal((length, reps)) ** 2
        path = np.empty((length, reps))
        for t in range(length):
            h = omega + a[t] * h
            path[t] = h
        keep = path[max(0, burn - start):]
        if len(keep):
            yield keep.T


def sv_return_blocks(
        rng: np.random.Generator, reps: int, n: int, factor: np.ndarray, beta: float,
        gamma: float, burn: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Blocks (h, X) of X_t = sqrt(h_t) Z_t with Z_t = factor g_t (Assumption 3)."""
    for h in stochastic_volatility_blocks(rng, reps, n, beta, gamma, burn):
        z = rng.standard_normal(h.shape + (len(factor),)) @ factor.T
        yield h, z * np.sqrt(h)[..., None]


def garch_return_blocks(
        rng: np.random.Generator, reps: int, n: int, correlation: np.ndarray,
        beta: float, gamma: float, burn: int, omega: float = config.SV_OMEGA,
        block: int = 512,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Blocks (h, X) of the common-volatility GARCH(1,1) with feedback (Appendix C.10).

    h_t = omega + (beta + gamma eps_{t-1}^2) h_{t-1}, where eps is the
    standardized equally weighted market return 1'Z / sqrt(1' R 1).
    """
    factor = np.linalg.cholesky(correlation)
    market_sd = np.sqrt(correlation.sum())
    h = np.full(reps, omega / (1.0 - beta - gamma))
    for start in range(0, burn + n, block):
        length = min(block, burn + n - start)
        z = rng.standard_normal((length, reps, len(factor))) @ factor.T
        a = beta + gamma * (z.sum(axis=2) / market_sd) ** 2
        path = np.empty((length, reps))
        for t in range(length):
            path[t] = h  # h_t depends on eps_{t-1} only
            h = omega + a[t] * h
        first = max(0, burn - start)
        if first < length:
            h_keep = path[first:].T
            yield h_keep, z[first:].transpose(1, 0, 2) * np.sqrt(h_keep)[..., None]


# ---- Table 3 innovations ----------------------------------------------------

def factor_innovations(seed: int = config.T3_DESIGN_SEED,
                       p: int = config.T3_P) -> tuple[np.ndarray, np.ndarray]:
    """Loadings and specific variances of Z = f loadings + sqrt(psi) e."""
    rng = np.random.default_rng(seed)
    return rng.uniform(*config.T3_LOADING, p), rng.uniform(*config.T3_LOADING, p)


def second_portfolio_draw(seed: int, p: int) -> np.ndarray:
    """Raw weights of the second fixed portfolio, drawn after the 2p design parameters."""
    rng = np.random.default_rng(seed)
    rng.uniform(size=2 * p)
    return rng.uniform(*config.T3_WB_RANGE, p)


def draw_factor_innovations(rng: np.random.Generator, shape: tuple[int, ...],
                            loadings: np.ndarray, psi: np.ndarray,
                            skewed: bool) -> np.ndarray:
    """One-factor innovations; the skewed design has a centred chi-square factor."""
    if skewed:
        df = config.T3_SKEW_DF
        factor = (rng.chisquare(df, shape) - df) / np.sqrt(2 * df)
    else:
        factor = rng.standard_normal(shape)
    noise = rng.standard_normal(shape + (len(loadings),)) * np.sqrt(psi)
    return factor[..., None] * loadings + noise


# ---- random points of the limit representations -----------------------------

def lepage_points(rng: np.random.Generator, draws: int, terms: int,
                  draw: Draw) -> tuple[np.ndarray, np.ndarray]:
    """Poisson arrival times Gamma_i (draws, terms) and marks Y_i (draws, terms, p)."""
    arrivals = np.cumsum(rng.exponential(size=(draws, terms)), axis=1)
    return arrivals, draw(rng, (draws, terms))


def cluster_sums(rng: np.random.Generator, draws: int, p: int, beta: float, gamma: float,
                 trunc: float, max_lag: int) -> tuple[np.ndarray, np.ndarray, int, float]:
    """g_0 g_0' and T_1 = sum_{j>=1} Pi_j g_j g_j' with Pi_j = A_1...A_j (Conjecture C.1).

    The series stops once every Pi_j is below ``trunc``. Also returns the number
    of lags used and the largest remaining Pi_j.
    """
    g = rng.standard_normal((draws, p))
    head = g[:, :, None] * g[:, None, :]
    tail = np.zeros((draws, p, p))
    product = np.ones(draws)
    lag = 0
    while lag < max_lag and product.max() > trunc:
        lag += 1
        product *= beta + gamma * rng.standard_normal(draws) ** 2
        active = np.flatnonzero(product > trunc)
        g = rng.standard_normal((len(active), p))
        tail[active] += product[active, None, None] * g[:, :, None] * g[:, None, :]
    return head, tail, lag, float(product.max())


def stationary_volatility(rng: np.random.Generator, chains: int, keep: int, thin: int,
                          beta: float, gamma: float, burn: int,
                          omega: float = config.SV_OMEGA) -> np.ndarray:
    """Stationary draws of h from ``chains`` independent recursions, thinned."""
    h = np.full(chains, omega / (1.0 - beta - gamma))
    sample = np.empty((keep, chains))
    for t in range(burn + keep * thin):
        h = omega + (beta + gamma * rng.standard_normal(chains) ** 2) * h
        if t >= burn and (t - burn) % thin == thin - 1:
            sample[(t - burn) // thin] = h
    return sample.ravel()
