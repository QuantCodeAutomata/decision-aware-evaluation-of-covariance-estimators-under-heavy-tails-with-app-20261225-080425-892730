"""Integration tests: each experiment workflow on a reduced configuration.

They check structural properties of the paper's results, not its reported numbers.
"""

import numpy as np
import pandas as pd
import pytest

from data import generate_synthetic as synthetic
from exp import exp1, exp2, exp3, exp4, exp5, exp6, exp7, exp8, exp9, exp10
from src import backtest, config, paper_values, tails, volatility


def test_exp1_scaled_loss_and_constants_grow_with_skewness(monkeypatch):
    monkeypatch.setattr(config, "T1_K_DRAWS", 100_000)
    cell = exp1.run_cell(3.0, "symmetric", 1_000, 200, (101,))
    assert cell["scaled_mean_loss"] > 0 and cell["standard_error"] > 0
    symmetric, _ = exp1.limiting_constant(3.0, False, (102,))
    skewed, _ = exp1.limiting_constant(3.0, True, (103,))
    assert 0 < symmetric < skewed
    assert cell["scaled_mean_loss"] == pytest.approx(symmetric, rel=0.6)


def test_exp2_gaussian_benchmark_approaches_p_minus_one():
    cell = exp2.run_cell(float("inf"), 500, 1_000, (201,))
    assert cell["predicted"] == config.CB_P - 1
    assert cell["n_mean_loss"] == pytest.approx(cell["predicted"], rel=0.1)
    assert exp2.predicted_constant(6.0) == 2 * (config.CB_P - 1)


def test_exp3_mean_loss_is_close_to_effective_sample_size_term():
    gamma = volatility.solve_gamma(0.8, config.SV_KAPPA)
    cell = exp3.run_cell(0.8, gamma, 250, 200, (301,))
    assert cell["ratio"] == pytest.approx(1.0, abs=0.2)
    assert cell["lower_bound"] < cell["mean_loss"]


def test_exp4_garch_cell_and_test_size_run(monkeypatch):
    monkeypatch.setattr(config, "T9_SIZE_N", 500)
    monkeypatch.setattr(config, "T9_SIZE_REPS", 40)
    gamma = volatility.solve_gamma(0.5, config.SV_KAPPA)
    correlation = synthetic.table1_correlation()
    cell = exp4.run_cell("GARCH", 0.5, gamma, 250, 100, correlation, (401,))
    assert cell["mean_loss"] > 0 and 0.3 < cell["ratio"] < 2.0
    size = exp4.test_size(0.5, gamma, correlation, (402,))
    assert size["reps"] == 40
    assert 0.0 <= size["FMP"] <= 0.3 and 0.0 <= size["CBB"] <= 0.3


def test_exp5_shrinkage_usually_wins_in_short_samples():
    sigma = synthetic.one_factor_sigma(config.T2_P, config.T2_SIGMA_SEED)
    cell = exp5.scaled_difference(sigma, 3.0, 250, 200, (501,))
    assert cell["P_LW_better"] > 0.5 and cell["median_gain"] > 0
    assert cell["mean_RL_LW"] < cell["mean_RL_S"]


def test_exp6_centred_subsampling_over_rejects(monkeypatch):
    monkeypatch.setattr(config, "T3_REPS", 100)
    gamma = volatility.solve_gamma(config.T3_BETA, 3.0)
    cell = exp6.run_cell(3.0, gamma, "symmetric", 1_000, (601,))
    rates = [cell[test] for test in exp6.TESTS]
    assert all(0.0 <= rate <= 1.0 for rate in rates)
    assert rates[3] > rates[2]


def test_exp7_cell_and_table_layout(monkeypatch):
    monkeypatch.setattr(config, "S7_REPS", 60)
    monkeypatch.setattr(config, "S7_BOOT", 100)
    cell = exp7.run_cell("one-factor", "t3", 10, 60, (701,))
    assert cell["design"] == "one-factor" and len(cell["reversals"]) <= 36
    assert all(-1.0 <= tau <= 1.0 for tau in cell["tau"].values())


def test_exp10_intensity_is_larger_than_oas_under_heavy_tails(monkeypatch):
    monkeypatch.setattr(config, "T10_REPS", 60)
    cell = exp10.run_cell(2.5, 1_000, (1001,))
    assert 0 < cell["median_OAS"] < cell["median_LW"] < 1


def test_paper_values_cover_the_table5_panels():
    assert set(paper_values.T5_RAW) == set(config.FRENCH_FILES)
    assert set(paper_values.T5_GARCH) == set(config.FRENCH_FILES)


@pytest.mark.market_data
def test_exp8_tail_indices_of_portfolio_returns(french_slice: pd.DataFrame):
    estimates = [tails.tail_indices(french_slice[name].to_numpy())
                 for name in french_slice.columns]
    raw = exp8.summarise(np.array([e["raw"] for e in estimates]))
    assert raw["q25"] <= raw["median"] <= raw["q75"]
    assert 1.0 < raw["median"] < 8.0
    # alpha + beta can sit on the unit boundary up to optimizer precision
    assert all(0.0 < e["persistence"] <= 1.0 + 1e-6 for e in estimates)
    filtered = exp8.summarise(np.array([e["garch"] for e in estimates]))
    assert filtered["median"] > raw["median"]


@pytest.mark.market_data
def test_exp9_backtest_on_portfolio_returns(french_slice: pd.DataFrame):
    returns = french_slice.to_numpy()
    analysis = exp9.evaluate(returns, 126)
    assert analysis["rebalances"] == len(backtest.rebalance_dates(len(returns), 126))
    assert analysis["oos_days"] == analysis["rebalances"] * config.BT_HOLD
    held = returns[126:126 + analysis["oos_days"]].mean(axis=1)
    equal_weight = held.std(ddof=1) * np.sqrt(config.BT_ANNUALISE) * 100
    assert analysis["sd"][config.PREDICTORS.index("I")] == pytest.approx(equal_weight)
    assert np.all(analysis["sd"] > 0)
