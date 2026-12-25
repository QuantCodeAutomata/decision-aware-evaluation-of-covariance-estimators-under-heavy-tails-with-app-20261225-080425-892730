"""Hill estimator and GARCH filtering on samples with a known tail index."""

import numpy as np
import pytest

from src.tails import garch_filter, hill, tail_indices


@pytest.mark.parametrize("alpha", [2.5, 3.5])
def test_hill_recovers_pareto_index(alpha):
    rng = np.random.default_rng(0)
    sample = rng.pareto(alpha, 200_000) + 1.0
    signs = rng.choice([-1.0, 1.0], sample.size)
    assert hill(sample * signs) == pytest.approx(alpha, rel=0.05)


def test_hill_matches_hand_computation():
    x = np.array([8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.2, 0.1, 0.05, 0.01])
    expected = 2 / (np.log(8 / 2) + np.log(4 / 2))
    assert hill(x, fraction=0.2) == pytest.approx(expected)


def test_hill_rejects_too_short_series():
    with pytest.raises(ValueError):
        hill(np.arange(1.0, 11.0), fraction=0.02)


def test_garch_filtering_thins_the_tail_of_a_garch_series():
    rng = np.random.default_rng(1)
    z = rng.standard_normal(8_000)
    returns, h = np.empty(z.size), 1e-4
    for t, shock in enumerate(z):
        returns[t] = np.sqrt(h) * shock
        h = 2e-6 + 0.1 * returns[t] ** 2 + 0.88 * h
    residuals, persistence = garch_filter(returns)
    assert persistence == pytest.approx(0.98, abs=0.02)
    assert residuals.std() == pytest.approx(1.0, abs=0.05)
    estimates = tail_indices(returns)
    assert estimates["garch"] > estimates["raw"]


@pytest.mark.market_data
def test_portfolio_returns_have_heavier_tails_than_gaussian(french_slice):
    values = french_slice.to_numpy()
    gaussian = np.random.default_rng(2).standard_normal(len(values))
    median = np.median([hill(column) for column in values.T])
    assert 1.0 < median < hill(gaussian)
