"""Hill tail indices of raw and GARCH-filtered daily portfolio returns (Table 5)."""

import matplotlib.pyplot as plt
import numpy as np

from data.data_loader import load_panel
from src import config, paper_values, parallel, reporting, tails

PANEL_NAMES = {"ind10": "10 industries", "ind49": "49 industries",
               "sbm25": "25 size/book-to-market", "sbm100": "95 size/book-to-market"}


def summarise(values: np.ndarray) -> dict:
    """Median, quartiles and share in (2, 4) across the series of a panel."""
    return {"median": float(np.median(values)),
            "q25": float(np.quantile(values, 0.25)),
            "q75": float(np.quantile(values, 0.75)),
            "share_in_2_4": float(np.mean((values > 2) & (values < 4)))}


def run_panel(panel: str) -> tuple[list[dict], dict]:
    """Table 5 rows and data description of one panel."""
    returns, info = load_panel(panel)
    returns = returns.loc[config.HILL_START:]
    estimates = parallel.run_tasks(
        tails.tail_indices, [(returns[name].to_numpy(),) for name in returns.columns])
    persistence = float(np.median([e["persistence"] for e in estimates]))
    rows = [{"panel": panel, "series": kind, "n_series": returns.shape[1],
             "n_days": len(returns), **summarise(np.array([e[kind] for e in estimates])),
             "median_persistence": persistence} for kind in ("raw", "garch")]
    info.update({"hill_first_date": returns.index[0].date().isoformat(),
                 "hill_rows": len(returns)})
    return rows, info


def comparisons(rows: list[dict]) -> list[dict]:
    """Table 5 medians, quartiles and shares against the paper."""
    out = []
    for row in rows:
        reference = paper_values.T5_RAW if row["series"] == "raw" else paper_values.T5_GARCH
        median, q25, q75, share = reference[row["panel"]]
        label = f"{PANEL_NAMES[row['panel']]}, {row['series']}"
        out += [
            reporting.comparison_row(f"median Hill, {label}", row["median"], median),
            reporting.comparison_row(f"25% quantile, {label}", row["q25"], q25),
            reporting.comparison_row(f"75% quantile, {label}", row["q75"], q75),
            reporting.comparison_row(f"share in (2,4), {label}", row["share_in_2_4"],
                                     share, half_width=0.005),
        ]
        if row["series"] == "garch":
            out.append(reporting.comparison_row(
                f"GARCH persistence, {PANEL_NAMES[row['panel']]}",
                row["median_persistence"], paper_values.T5_PERSISTENCE, half_width=0.005))
    return out


def plot(rows: list[dict]) -> None:
    """Median and interquartile range of the tail index by panel."""
    figure, axis = plt.subplots(figsize=(8, 4))
    for offset, kind, label in ((-0.1, "raw", "raw returns"),
                                (0.1, "garch", "GARCH innovations")):
        chosen = [r for r in rows if r["series"] == kind]
        x = np.arange(len(chosen)) + offset
        median = np.array([r["median"] for r in chosen])
        errors = [median - [r["q25"] for r in chosen], [r["q75"] for r in chosen] - median]
        axis.errorbar(x, median, yerr=errors, fmt="o", capsize=4, label=label)
    axis.axhline(4.0, color="grey", linestyle="--", label="finite fourth moment")
    axis.set_xticks(range(len(PANEL_NAMES)), PANEL_NAMES.values())
    axis.set_ylabel("Hill estimate (median, interquartile range)")
    axis.set_title("Tail index of daily portfolio returns, 1990-2026")
    axis.legend()
    reporting.save_figure(figure, "exp8_tail_index")


def main() -> None:
    """Reproduce Table 5."""
    rows, infos = [], []
    for panel in PANEL_NAMES:
        panel_rows, info = run_panel(panel)
        rows += panel_rows
        infos.append(info)
        print(info)
    comparison = comparisons(rows)
    reporting.save_table(rows, "exp8_table5")
    reporting.save_json({"panels": infos}, "exp8_data")
    reporting.save_table(comparison, "exp8_comparison")
    plot(rows)
    reporting.print_summary(comparison)


if __name__ == "__main__":
    main()
