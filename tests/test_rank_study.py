"""Reversal detection of the Section 7 study on inputs with a known answer."""

import numpy as np
import pytest

from data.generate_synthetic import law_sample, one_factor_sigma
from src import config
from src.rank_study import CRITERIA, analyse_cell, replication_metrics


def _metrics(rng: np.random.Generator, sign_f: float, noise: float) -> np.ndarray:
    """Predictors ordered by RL, with F ordered in the direction ``sign_f``."""
    n_predictors = len(config.PREDICTORS)
    order = np.arange(1.0, n_predictors + 1)
    out = noise * rng.standard_normal((200, n_predictors, len(CRITERIA)))
    for column, direction in enumerate((1.0, sign_f, 1.0, 1.0, 1.0)):
        out[:, :, column] += direction * order
    return out


def test_opposite_orderings_are_all_significant_reversals():
    rng = np.random.default_rng(0)
    cell = analyse_cell(_metrics(rng, -1.0, 0.01), rng, n_boot=200)
    assert len(cell["reversals"]) == 36
    assert all(r["significant"] and r["k_agrees"] for r in cell["reversals"])
    assert cell["tau"]["F"] == pytest.approx(-1.0)
    assert cell["tau"]["k"] == pytest.approx(1.0)


def test_equal_orderings_give_no_reversal():
    rng = np.random.default_rng(0)
    cell = analyse_cell(_metrics(rng, 1.0, 0.01), rng, n_boot=200)
    assert cell["reversals"] == []


def test_noisy_reversals_are_not_significant():
    rng = np.random.default_rng(1)
    cell = analyse_cell(_metrics(rng, -1.0, 100.0), rng, n_boot=200)
    assert not any(r["significant"] for r in cell["reversals"])


def test_replication_metrics_shape_and_signs():
    rng = np.random.default_rng(2)
    sigma = one_factor_sigma(10, 3)
    metrics = replication_metrics(law_sample(rng, "sv_fast", sigma, 3, 60), sigma)
    assert metrics.shape == (3, len(config.PREDICTORS), len(CRITERIA))
    assert np.all(metrics >= -1e-10)
    assert np.all(metrics[:, :, CRITERIA.index("F_star")]
                  <= metrics[:, :, CRITERIA.index("F")] + 1e-12)
