"""Parsing of the Data Library layout and the downloaded slice."""

import numpy as np
import pytest

from data.data_loader import FrenchDataError, parse_daily_value_weighted

SAMPLE = """This file was created using the 202610 CRSP database.

  Average Value Weighted Returns -- Daily
,A  ,B
19720103,  1.00,-99.99
19720104, -2.00,  3.00

  Average Equal Weighted Returns -- Daily
,A  ,B
19720103,  9.00,  9.00
"""


def test_parser_reads_value_weighted_block_and_missing_codes():
    table, release = parse_daily_value_weighted(SAMPLE)
    assert release == "202610"
    assert list(table.columns) == ["A", "B"] and len(table) == 2
    assert table.iloc[0, 0] == pytest.approx(0.01)
    assert np.isnan(table.iloc[0, 1])
    assert table.iloc[1, 1] == pytest.approx(0.03)


def test_parser_rejects_unknown_layout():
    with pytest.raises(FrenchDataError):
        parse_daily_value_weighted("no sections here")


@pytest.mark.market_data
def test_downloaded_slice_is_complete_decimal_returns(french_slice):
    assert french_slice.shape[1] == 10
    assert 500 <= len(french_slice) <= 510
    assert french_slice.index.is_monotonic_increasing and french_slice.index.is_unique
    values = french_slice.to_numpy()
    assert np.isfinite(values).all() and np.abs(values).max() < 0.5
