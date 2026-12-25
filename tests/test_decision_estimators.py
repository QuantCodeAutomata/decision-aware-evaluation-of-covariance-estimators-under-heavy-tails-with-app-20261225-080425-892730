"""Properties of the decision loss and of the nine predictors."""

import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from src import config, decision, estimators


@pytest.fixture()
def design() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    g = rng.standard_normal((5, 5))
    sigma = g @ g.T / 5 + 0.5 * np.eye(5)
    x = rng.standard_normal((200, 5)) @ np.linalg.cholesky(sigma).T
    return sigma, x


def test_efficiency_identity_matches_weight_form(design):
    sigma, x = design
    s = estimators.sample_cov(x)
    root_inv = decision.inv_sqrt(sigma)
    via_identity = decision.loss_from_whitened(root_inv @ s @ root_inv,
                                               decision.market_direction(sigma))
    assert via_identity == pytest.approx(decision.relative_loss(s, sigma), rel=1e-10)


def test_relative_loss_zero_at_truth_scale_free_and_nonnegative(design):
    sigma, x = design
    assert decision.relative_loss(sigma, sigma) == pytest.approx(0.0, abs=1e-12)
    s = estimators.sample_cov(x)
    assert decision.relative_loss(s, sigma) > 0
    assert decision.relative_loss(7.0 * s, sigma) == pytest.approx(
        float(decision.relative_loss(s, sigma)))


def test_stacked_inputs_equal_single(design):
    sigma, x = design
    stack = estimators.estimate_all(x)
    losses = decision.relative_loss(stack, sigma)
    criteria = decision.statistical_criteria(stack, sigma)
    for i in range(len(stack)):
        assert losses[i] == pytest.approx(float(decision.relative_loss(stack[i], sigma)))
        single = decision.statistical_criteria(stack[i], sigma)
        for key, value in single.items():
            assert criteria[key][i] == pytest.approx(float(value))


def test_criteria_properties(design):
    sigma, x = design
    crit = decision.statistical_criteria(estimators.estimate_all(x), sigma)
    assert np.all(crit["F_star"] <= crit["F"] + 1e-12)
    assert np.all(crit["k"] >= 1.0)
    assert np.all(crit["g2"] >= 0.0)
    exact = decision.statistical_criteria(sigma, sigma)
    assert exact["F"] == pytest.approx(0.0, abs=1e-12)
    assert exact["k"] == pytest.approx(1.0)
    assert exact["g2"] == pytest.approx(0.0, abs=1e-20)


def test_lw_matches_sklearn_and_intensity_in_unit_interval(design):
    _, x = design
    reference = LedoitWolf().fit(x)
    rho, _, _ = estimators.lw_intensity(x)
    assert 0.0 <= rho <= 1.0
    assert rho == pytest.approx(reference.shrinkage_)
    np.testing.assert_allclose(estimators.ledoit_wolf(x), reference.covariance_)


def test_all_predictors_symmetric_positive_definite(design):
    _, x = design
    stack = estimators.estimate_all(x)
    assert stack.shape == (len(config.PREDICTORS), 5, 5)
    for matrix in stack:
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-10)
        assert np.linalg.eigvalsh(matrix)[0] > 0


def test_scaled_identity_gives_equal_weights(design):
    _, x = design
    weights = decision.gmv_weights(estimators.scaled_identity(x))
    np.testing.assert_allclose(weights, 0.2)


def test_structured_targets_keep_sample_variances(design):
    _, x = design
    expected = np.var(x, axis=0, ddof=1)  # sample-based predictors use the divisor n - 1
    for name in ("S", "CC", "SI", "SIM", "D"):
        np.testing.assert_allclose(np.diag(estimators.ESTIMATORS[name](x)), expected)


def test_qis_preserves_trace_and_handles_p_above_n():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((60, 10))
    assert np.trace(estimators.qis(x)) == pytest.approx(np.var(x, axis=0, ddof=1).sum())
    wide = rng.standard_normal((20, 30))
    assert np.linalg.eigvalsh(estimators.qis(wide))[0] > 0
