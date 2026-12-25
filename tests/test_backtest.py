"""Rolling-window backtest and reversal analysis of Section 8."""

import numpy as np
import pytest

from src import backtest, config


@pytest.fixture(scope="module")
def returns() -> np.ndarray:
    rng = np.random.default_rng(3)
    market = rng.standard_t(5, (700, 1))
    return 0.01 * (market + rng.standard_t(5, (700, 4)))


def test_rebalances_keep_the_proxy_window_inside_the_sample():
    dates = backtest.rebalance_dates(700, 126)
    assert dates[0] == 126
    assert dates.step == config.BT_HOLD
    assert dates[-1] + config.BT_PROXY <= 700 < dates[-1] + config.BT_HOLD + config.BT_PROXY


def test_weights_do_not_see_the_holding_period(returns):
    base = backtest.run_setting(returns, 126)
    altered = returns.copy()
    altered[126 + 21:] *= 3.0
    changed = backtest.run_setting(altered, 126)
    np.testing.assert_allclose(changed["oos"][:21], base["oos"][:21])


def test_oos_of_equal_weights_is_the_cross_section_mean(returns):
    result = backtest.run_setting(returns, 126)
    equal = result["oos"][:, config.PREDICTORS.index("I")]
    np.testing.assert_allclose(equal, returns[126:126 + len(equal)].mean(axis=1))
    assert result["F"].shape == (len(result["oos"]) // 21, len(config.PREDICTORS))
    assert np.all(result["k"] >= 1.0)


def test_short_series_is_rejected():
    with pytest.raises(ValueError):
        backtest.run_setting(np.zeros((200, 3)), 126)


def test_realized_sd_is_annualised_percent():
    oos = np.array([[0.01], [-0.01]] * 50)
    expected = np.std(oos, ddof=1) * np.sqrt(252) * 100
    assert backtest.realized_sd(oos)[0] == pytest.approx(expected)


def test_reversals_are_pairs_ordered_differently(returns):
    analysis = backtest.analyse_setting(backtest.run_setting(returns, 126))
    for r in analysis["reversals"]:
        assert (r["sd_a"] - r["sd_b"]) * (r["F_a"] - r["F_b"]) < 0
    counts = backtest.count_reversals(analysis["reversals"])
    assert counts["both_significant"] <= counts["variance_significant"] <= counts["reversals"]
