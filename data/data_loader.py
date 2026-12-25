"""Daily value-weighted portfolio returns from the Kenneth R. French Data Library.

The paper's Section 8 data: the library is public and needs no API key. Downloads
are cached outside the repository.
"""

import io
import os
import re
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src import config

CACHE_DIR = Path(os.environ.get("FRENCH_CACHE_DIR",
                                Path(tempfile.gettempdir()) / "french_cache"))
SECTION = "Average Value Weighted Returns -- Daily"
MISSING_CODES = (-99.99, -999.0)


class FrenchDataError(RuntimeError):
    """A failed download or an archive that does not have the expected layout."""


def _download(archive: str) -> str:
    """Text of the single CSV inside a Data Library zip archive (cached)."""
    path = CACHE_DIR / archive
    if not path.exists():
        for attempt in range(3):
            response = requests.get(config.FRENCH_URL + archive, timeout=120)
            if response.status_code == 200:
                break
            time.sleep(5 * 2**attempt)
        if response.status_code != 200:
            raise FrenchDataError(f"{archive}: HTTP {response.status_code}")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as bundle:
        return bundle.read(bundle.namelist()[0]).decode("latin-1")


def parse_daily_value_weighted(text: str) -> tuple[pd.DataFrame, str]:
    """Value-weighted daily block of a library CSV, in decimal returns.

    Returns the table (dates x portfolios, NaN for missing codes) and the CRSP
    release named in the file header.
    """
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == SECTION]
    if len(starts) != 1:
        raise FrenchDataError(f"expected one '{SECTION}' section, found {len(starts)}")
    header = starts[0] + 1
    end = header + 1
    while end < len(lines) and re.match(r"\s*\d{8}\s*,", lines[end]):
        end += 1
    if end == header + 1:
        raise FrenchDataError("the value-weighted section has no data rows")
    table = pd.read_csv(io.StringIO("\n".join(lines[header:end])), index_col=0,
                        skipinitialspace=True)
    table.columns = [str(c).strip() for c in table.columns]
    table.index = pd.to_datetime(table.index.astype(str).str.strip(), format="%Y%m%d")
    table.index.name = "date"
    table = table.astype(float)
    table = table.mask(table.isin(MISSING_CODES)) / 100.0
    release = re.search(r"using the (\d{6}) CRSP", text)
    if release is None:
        raise FrenchDataError("the file header does not name a CRSP release")
    return table, release.group(1)


def load_panel(name: str, start: str = config.SAMPLE_START,
               end: str = config.SAMPLE_END) -> tuple[pd.DataFrame, dict]:
    """Daily decimal returns of one portfolio set over [start, end].

    Portfolios with a missing value anywhere in the sample are dropped (this
    removes 5 of the 100 size/book-to-market portfolios, Section 8.2).
    """
    if name not in config.FRENCH_FILES:
        raise ValueError(f"unknown panel {name!r}")
    table, release = parse_daily_value_weighted(_download(config.FRENCH_FILES[name]))
    table = table.loc[start:end]
    if table.empty:
        raise FrenchDataError(f"{name}: no rows between {start} and {end}")
    complete = table.dropna(axis=1, how="any")
    assert np.isfinite(complete.to_numpy()).all()
    info = {
        "panel": name,
        "release": release,
        "rows": len(complete),
        "first_date": complete.index[0].date().isoformat(),
        "last_date": complete.index[-1].date().isoformat(),
        "portfolios_total": table.shape[1],
        "portfolios_used": complete.shape[1],
        "dropped": sorted(set(table.columns) - set(complete.columns)),
    }
    return complete, info
