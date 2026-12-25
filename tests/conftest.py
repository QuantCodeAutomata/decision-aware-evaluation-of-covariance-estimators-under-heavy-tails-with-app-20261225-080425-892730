"""Shared fixtures."""

import pandas as pd
import pytest
import requests

from data.data_loader import FrenchDataError, load_panel


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs the French Data Library download")


@pytest.fixture(scope="session")
def french_slice(request: pytest.FixtureRequest) -> pd.DataFrame:
    """Two years of the 10 industry portfolios, cached between runs."""
    path = request.config.cache.mkdir("french") / "ind10_2019_2020.pkl"
    if path.exists():
        return pd.read_pickle(path)
    try:
        returns, _ = load_panel("ind10", "2019-01-01", "2020-12-31")
    except (FrenchDataError, requests.RequestException) as error:
        pytest.skip(f"French Data Library unavailable: {error}")
    returns.to_pickle(path)
    return returns
