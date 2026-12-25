"""Saving of aggregate results and comparison with the reported values."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
REPRODUCED_TOL = 0.10  # relative difference within which a value counts as reproduced
MATERIAL_TOL = 0.50  # relative difference beyond which it is not reproduced


def verdict(ours: float, paper: float, half_width: float = 0.0, tol: float = REPRODUCED_TOL) -> str:
    """Classify a replicated value against the paper's value.

    ``half_width`` is the half-width of the interval the paper reports (or half
    the last printed digit for values near zero); a difference within it, or
    within ``tol`` relative with the same sign, counts as reproduced.
    """
    if not np.isfinite(ours):
        return "not reproduced"
    difference = abs(ours - paper)
    if difference <= half_width + 1e-12:
        return "reproduced"
    if paper == 0.0 or ours * paper < 0 or difference > MATERIAL_TOL * abs(paper):
        return "not reproduced"
    return "reproduced" if difference <= tol * abs(paper) else "partially reproduced"


def comparison_row(experiment_item: str, ours: float, paper: float, half_width: float = 0.0,
                   stated_range: tuple[float, float] | None = None) -> dict:
    """One row of a paper-versus-replication table.

    A value outside ``stated_range``, an interval the paper gives for the metric,
    is not reproduced however close it is to ``paper``.
    """
    relative = (ours - paper) / abs(paper) if paper else np.nan
    outcome = verdict(float(ours), float(paper), half_width)
    row = {"metric": experiment_item, "paper": paper, "replication": float(ours),
           "relative_difference": float(relative), "verdict": outcome}
    if stated_range is not None:
        low, high = stated_range
        row["paper_range"] = f"{low:g} to {high:g}"
        if not low - 1e-9 <= ours <= high + 1e-9:
            row["verdict"] = "not reproduced"
    return row


def save_table(table: pd.DataFrame | list[dict], name: str) -> None:
    """Write an aggregate table (rows are settings, never dates) to results/."""
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(table).to_csv(RESULTS_DIR / f"{name}.csv", index=False, float_format="%.6g")


def save_json(content: dict, name: str) -> None:
    """Write aggregate metrics to results/ as JSON."""
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(content, indent=2, default=float) + "\n")


def save_figure(figure: plt.Figure, name: str) -> None:
    """Write a static figure to results/ and close it."""
    RESULTS_DIR.mkdir(exist_ok=True)
    figure.savefig(RESULTS_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(figure)


def print_summary(table: list[dict]) -> None:
    """Print comparison rows and the count of each verdict."""
    frame = pd.DataFrame(table)
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if "verdict" in frame:
        print(frame["verdict"].value_counts().to_string())
