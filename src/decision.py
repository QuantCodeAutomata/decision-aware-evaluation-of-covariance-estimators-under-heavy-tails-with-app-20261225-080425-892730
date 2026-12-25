"""GMV portfolio, relative decision loss and statistical criteria (Sections 2, 7.1)."""

import numpy as np


def inv_sqrt(sigma: np.ndarray) -> np.ndarray:
    """Symmetric inverse square root of a positive definite matrix."""
    values, vectors = np.linalg.eigh(sigma)
    assert values[0] > 0, "matrix is not positive definite"
    return (vectors / np.sqrt(values)) @ vectors.T


def gmv_weights(cov: np.ndarray) -> np.ndarray:
    """GMV weights cov^{-1}1 / (1' cov^{-1} 1) for a matrix or a stack (..., p, p)."""
    ones = np.ones(cov.shape[:-1] + (1,))
    solved = np.linalg.solve(cov, ones)[..., 0]
    return solved / solved.sum(axis=-1, keepdims=True)


def relative_loss(sigma_hat: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """RL = (w_hat' Sigma w_hat - V) / V with V = 1/(1' Sigma^{-1} 1) (Proposition 2.5).

    ``sigma_hat`` may be a stack (..., p, p); the result drops the last two axes.
    """
    w_hat = gmv_weights(sigma_hat)
    variance = np.einsum("...i,ij,...j->...", w_hat, sigma, w_hat)
    optimal = 1.0 / np.linalg.solve(sigma, np.ones(sigma.shape[0])).sum()
    return variance / optimal - 1.0


def market_direction(sigma: np.ndarray) -> np.ndarray:
    """q = Sigma^{-1/2} 1 / ||Sigma^{-1/2} 1||."""
    q = inv_sqrt(sigma).sum(axis=1)
    return q / np.linalg.norm(q)


def loss_from_whitened(a_matrix: np.ndarray, q: np.ndarray) -> np.ndarray:
    """F(A) = q' A^{-2} q / (q' A^{-1} q)^2 - 1 for a matrix or a stack (Proposition 2.5)."""
    rhs = np.broadcast_to(q[:, None], a_matrix.shape[:-1] + (1,))
    solved = np.linalg.solve(a_matrix, rhs)[..., 0]
    return np.sum(solved**2, axis=-1) / (solved @ q) ** 2 - 1.0


def statistical_criteria(sigma_hat: np.ndarray, sigma: np.ndarray,
                         root_inv: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Statistical criteria of Section 7.1 for a stack of estimates (..., p, p).

    Returns ``F`` (relative Frobenius error), ``F_star`` (its minimum over the
    scale of the estimate), ``k`` (condition number of the whitened estimate)
    and ``g2`` = ||(I - q q')(A - I) q||^2.
    """
    root_inv = inv_sqrt(sigma) if root_inv is None else root_inv
    q = root_inv.sum(axis=1)
    q = q / np.linalg.norm(q)
    norm_sigma = np.linalg.norm(sigma)
    frob = np.linalg.norm(sigma_hat - sigma, axis=(-2, -1)) / norm_sigma
    # c* = <Sigma_hat, Sigma> / ||Sigma_hat||^2 minimises ||c Sigma_hat - Sigma||
    scale = np.sum(sigma_hat * sigma, axis=(-2, -1)) / np.sum(sigma_hat**2, axis=(-2, -1))
    frob_star = (np.linalg.norm(scale[..., None, None] * sigma_hat - sigma, axis=(-2, -1))
                 / norm_sigma)
    whitened = root_inv @ sigma_hat @ root_inv
    eigenvalues = np.linalg.eigvalsh(whitened)
    seen = whitened @ q - q
    seen = seen - (seen @ q)[..., None] * q
    return {
        "F": frob,
        "F_star": frob_star,
        "k": eigenvalues[..., -1] / eigenvalues[..., 0],
        "g2": np.sum(seen**2, axis=-1),
    }
