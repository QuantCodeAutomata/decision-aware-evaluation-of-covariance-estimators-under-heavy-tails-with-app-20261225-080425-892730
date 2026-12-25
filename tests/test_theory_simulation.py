import numpy as np
import pytest

from data import generate_synthetic as synth
from src import config, decision, moments, theory
from src.parallel import run_tasks, split_reps, stream
from src.volatility import inverse_effective_size, moment_a, solve_gamma


@pytest.mark.parametrize("u,c", [(0.1, 0.3), (2.0, 0.7), (50.0, 0.99)])
def test_single_shock_cost_equals_loss_of_rank_one_perturbation(u: float, c: float) -> None:
    q = np.eye(4)[0]
    direction = np.array([c, np.sqrt(1 - c**2), 0.0, 0.0])
    shocked = np.eye(4) + u * np.outer(direction, direction)
    assert theory.single_shock_cost(u, c) == pytest.approx(
        decision.loss_from_whitened(shocked, q), rel=1e-10)


def test_tail_constant_matches_scale_mixture_tail() -> None:
    assert theory.tail_constant(4.0) == pytest.approx(2.0)


def test_shock_constant_reproduces_symmetric_table1_target() -> None:
    nu = 3.0
    correlation = synth.table1_correlation()
    draw = synth.scale_mixture(correlation, float("inf"))
    rng = np.random.default_rng(1)
    k, se = theory.shock_constant(synth.table1_population(nu, False), nu,
                                  lambda m: draw(rng, (m,)), draws=200_000, grid=201)
    assert k == pytest.approx(1.331, rel=0.05)
    assert 0 < se < 0.05 * k


def test_gamma_matches_paper_values() -> None:
    assert solve_gamma(0.5, 3.0) == pytest.approx(0.4203, abs=2e-4)
    assert solve_gamma(0.8, 3.0) == pytest.approx(0.1843, abs=2e-4)
    assert moment_a(0.5, solve_gamma(0.5, 3.5), 1.75) == pytest.approx(1.0, abs=1e-8)


def test_inverse_effective_size_bounds() -> None:
    assert inverse_effective_size(np.ones(10)) == pytest.approx(0.1)
    assert inverse_effective_size(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_blockwise_covariance_equals_direct_computation() -> None:
    x = np.random.default_rng(2).standard_normal((3, 50, 4))
    blocks = [x[:, :17], x[:, 17:18], x[:, 18:]]
    covs = moments.covariances(blocks)
    for rep in range(3):
        np.testing.assert_allclose(covs[rep], np.cov(x[rep], rowvar=False, bias=True))


def test_streams_and_splits_are_reproducible() -> None:
    assert stream(1, 2).random() == stream(1, 2).random()
    assert stream(1, 2).random() != stream(1, 3).random()
    assert sum(split_reps(10, 3)) == 10 and split_reps(2, 5) == [1, 1]
    assert run_tasks(divmod, [(7, 2), (9, 4)], workers=1) == [(3, 1), (2, 1)]


def test_covariance_designs_are_valid() -> None:
    r = synth.table1_correlation()
    np.testing.assert_allclose(np.diag(r), 1.0)
    for sigma in (r, synth.one_factor_sigma(10, 1), synth.three_factor_sigma(10, 1),
                  synth.ridge_sigma(6, 1)):
        assert np.all(np.linalg.eigvalsh(sigma) > 0)


@pytest.mark.parametrize("maker", [synth.elliptical, synth.skew_t_with_covariance])
def test_samplers_have_the_target_covariance(maker) -> None:
    sigma = synth.one_factor_sigma(4, 3)
    x = maker(sigma, 12.0)(np.random.default_rng(3), (400_000,))
    np.testing.assert_allclose(np.cov(x, rowvar=False), sigma, rtol=0.05, atol=0.03)


def test_skewed_population_includes_the_mean_term() -> None:
    nu = 12.0
    draw = synth.scale_mixture(synth.table1_correlation(), nu, skewed=True)
    x = draw(np.random.default_rng(4), (600_000,))
    np.testing.assert_allclose(np.cov(x, rowvar=False),
                               synth.table1_population(nu, True), rtol=0.05, atol=0.03)


def test_garch_volatility_uses_only_past_market_returns() -> None:
    correlation = synth.one_factor_sigma(3, 2)
    gamma = solve_gamma(0.5, 3.0)
    blocks = list(synth.garch_return_blocks(np.random.default_rng(5), 2, 700, correlation,
                                            0.5, gamma, burn=600))
    h = np.concatenate([b[0] for b in blocks], axis=1)
    x = np.concatenate([b[1] for b in blocks], axis=1)
    assert h.shape == (2, 700)
    eps = (x / np.sqrt(h)[..., None]).sum(axis=2) / np.sqrt(correlation.sum())
    np.testing.assert_allclose(
        h[:, 1:], config.SV_OMEGA + (0.5 + gamma * eps[:, :-1] ** 2) * h[:, :-1])


def test_stochastic_volatility_length_and_floor() -> None:
    blocks = synth.stochastic_volatility_blocks(np.random.default_rng(6), 3, 1100, 0.8,
                                                0.1843, burn=700)
    h = np.concatenate(list(blocks), axis=1)
    assert h.shape == (3, 1100)
    assert np.all(h > config.SV_OMEGA)


def test_cluster_integral_is_positive_and_stable_in_the_grid() -> None:
    rng = np.random.default_rng(7)
    head, tail, _, remaining = synth.cluster_sums(rng, 2_000, 4, 0.5, 0.4203, 1e-10, 500)
    assert remaining <= 1e-10
    coarse = theory.cluster_integral(head, tail, 1.5, points=48)
    fine = theory.cluster_integral(head, tail, 1.5, points=96)
    assert coarse > 0
    assert coarse == pytest.approx(fine, rel=0.02)


def test_lepage_points_and_sign_statistic() -> None:
    sigma = synth.one_factor_sigma(4, 3)
    draw = synth.scale_mixture(sigma, float("inf"))
    arrivals, marks = synth.lepage_points(np.random.default_rng(8), 4000,
                                          200, draw)
    assert np.all(np.diff(arrivals, axis=1) > 0)
    values = theory.sign_statistic(sigma, 3.0, arrivals, marks)
    assert np.mean(values < 0) == pytest.approx(0.5, abs=0.03)
    w, m_matrix = theory.portfolio_matrices(sigma)
    np.testing.assert_allclose(m_matrix @ sigma @ w, 0.0, atol=1e-10)
