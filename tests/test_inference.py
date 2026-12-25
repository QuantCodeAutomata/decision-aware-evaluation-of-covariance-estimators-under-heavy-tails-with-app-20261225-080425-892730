import numpy as np
import pytest
from scipy.stats import norm

from src import inference


def test_block_length_is_floor_of_scaled_root() -> None:
    assert inference.subsample_block(2500) == 75
    assert inference.subsample_block(13000) == 171


def test_subsampled_statistic_and_quantiles_match_definition() -> None:
    d = np.random.default_rng(1).standard_t(3, 400)
    result = inference.subsampled_sn_test(d)
    assert result["statistic"] == pytest.approx(d.sum() / np.sqrt(np.sum(d**2)))
    block = inference.subsample_block(len(d))
    blocks = [d[i:i + block].sum() / np.sqrt(np.sum(d[i:i + block] ** 2))
              for i in range(len(d) - block + 1)]
    assert result["lower"] == pytest.approx(np.quantile(blocks, 0.025))
    assert result["upper"] == pytest.approx(np.quantile(blocks, 0.975))


@pytest.mark.parametrize("centred", [False, True])
def test_subsampled_test_detects_a_large_mean(centred: bool) -> None:
    d = np.random.default_rng(2).standard_normal(3000) + 1.0
    assert inference.subsampled_sn_test(d, centred=centred)["reject"]


def test_subsampled_test_rejects_invalid_block() -> None:
    with pytest.raises(ValueError):
        inference.subsampled_sn_test(np.array([1.0, 2.0]))


def test_hac_pvalue_matches_bartlett_formula() -> None:
    d = np.random.default_rng(3).standard_normal(500) + 0.05
    n, lag = len(d), inference.newey_west_lag(len(d))
    x = d - d.mean()
    variance = x @ x / n + 2 * sum((1 - k / (lag + 1)) * (x[k:] @ x[:-k]) / n
                                   for k in range(1, lag + 1))
    expected = 2 * norm.sf(abs(d.mean()) / np.sqrt(variance / n))
    assert inference.hac_dm_pvalue(d) == pytest.approx(expected, rel=1e-8)


def test_block_bootstrap_direction() -> None:
    rng = np.random.default_rng(4)
    noise = rng.standard_normal(1000)
    assert inference.circular_block_bootstrap_reject(noise + 1.0, rng)
    assert not inference.circular_block_bootstrap_reject(noise - noise.mean(), rng)


def test_median_gap_test_sign_and_identity() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal(600)
    same = inference.median_gap_test(x, x)
    assert same["gap"] == 0.0 and not same["reject"]
    shifted = inference.median_gap_test(x + 5.0, x)
    assert shifted["gap"] == pytest.approx(5.0) and shifted["reject"]
    assert shifted["lower"] <= shifted["gap"] <= shifted["upper"]
