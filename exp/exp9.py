"""Out-of-sample GMV backtest on the French portfolios (Tables 6 and 7)."""

import matplotlib.pyplot as plt
import numpy as np

from data.data_loader import load_panel
from src import backtest, config, paper_values, parallel, reporting

PANEL_NAMES = {"ind10": "10 industries", "ind49": "49 industries",
               "sbm25": "25 size/BM", "sbm100": "95 size/BM"}
DESIGNS = {"main": config.BT_MAIN, "stress": config.BT_STRESS}


def evaluate(returns: np.ndarray, window: int) -> dict:
    """Backtest and analysis of one setting."""
    result = backtest.run_setting(returns, window)
    analysis = backtest.analyse_setting(result)
    analysis["rebalances"] = len(result["F"])
    analysis["oos_days"] = len(result["oos"])
    return analysis


def run_all() -> tuple[dict, list[dict]]:
    """Analyses of all settings, keyed by (panel, window), and the data description."""
    panels = {name: load_panel(name) for name in PANEL_NAMES}
    settings = [s for design in DESIGNS.values() for s in design]
    analyses = parallel.run_tasks(
        evaluate, [(panels[panel][0].to_numpy(), window) for panel, window in settings])
    return dict(zip(settings, analyses)), [info for _, info in panels.values()]


def table6(analyses: dict) -> list[dict]:
    """Annualized realized standard deviation per setting and predictor."""
    rows = []
    for design, settings in DESIGNS.items():
        for panel, window in settings:
            a = analyses[panel, window]
            rows.append({"design": design, "panel": panel, "n": window,
                         "rebalances": a["rebalances"], "oos_days": a["oos_days"],
                         **dict(zip(config.PREDICTORS, a["sd"])),
                         "tau_F": a["tau_F"], "tau_k": a["tau_k"]})
    return rows


def consistent_spread(analysis: dict) -> float:
    """Range of realized SD (percentage points) over the consistent predictors."""
    sd = [analysis["sd"][config.PREDICTORS.index(p)] for p in config.BT_CONSISTENT]
    return float(max(sd) - min(sd))


def comparisons(analyses: dict, table7: dict) -> list[dict]:
    """Tables 6 and 7 and the statements of Section 8.3 against the paper."""
    rows = []
    for (panel, window), reference in paper_values.T6.items():
        for name, ours, value in zip(config.PREDICTORS, analyses[panel, window]["sd"],
                                     reference):
            rows.append(reporting.comparison_row(
                f"Table 6 SD, {PANEL_NAMES[panel]} n={window} {name}", ours, value,
                half_width=0.005))
    for window, value in paper_values.T6_SPREAD_IND49.items():
        rows.append(reporting.comparison_row(
            f"SD spread of consistent predictors, 49 industries n={window}",
            consistent_spread(analyses["ind49", window]), value, half_width=0.005))
    labels = ("reversals", "variance_significant", "variance_significant_by_k",
              "both_significant", "both_significant_by_k")
    for design, reference in paper_values.T7.items():
        for label, value in zip(labels, reference):
            rows.append(reporting.comparison_row(
                f"Table 7 {design}: {label}", table7[design][label], value))
    for label, key in (("variance", "pairs_variance"), ("both", "pairs_both")):
        rows.append(reporting.comparison_row(
            f"main design: distinct pairs, {label}", table7["main"][key],
            paper_values.T7_PAIRS_MAIN[label]))
    for (panel, window), examples in paper_values.T7_EXAMPLES.items():
        a = analyses[panel, window]
        for name, (sd, frob) in examples.items():
            i = config.PREDICTORS.index(name)
            label = f"{PANEL_NAMES[panel]} n={window} {name}"
            rows.append(reporting.comparison_row(f"SD, {label}", a["sd"][i], sd, 0.005))
            rows.append(reporting.comparison_row(
                f"median Frobenius error, {label}", a["median_F"][i], frob, 5e-5))
    for criterion, (low, high) in paper_values.T7_TAU_RANGE.items():
        taus = [analyses[s][f"tau_{criterion}"] for s in config.BT_MAIN]
        rows.append(reporting.comparison_row(
            f"min Kendall tau of {criterion}, main design", min(taus), low, 0.005))
        rows.append(reporting.comparison_row(
            f"max Kendall tau of {criterion}, main design", max(taus), high, 0.005))
    return rows


def plot(analyses: dict) -> None:
    """Spread of consistent predictors against n and rank correlations by setting."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    windows = sorted(paper_values.T6_SPREAD_IND49)
    left.plot(windows, [consistent_spread(analyses["ind49", n]) for n in windows],
              "o-", label="replication")
    left.plot(windows, [paper_values.T6_SPREAD_IND49[n] for n in windows],
              "x--", label="paper")
    left.set_xlabel("window length n (days)")
    left.set_ylabel("range of realized SD (percentage points)")
    left.set_title("49 industries: spread of consistent predictors")
    left.legend()
    x = np.arange(len(config.BT_MAIN))
    for offset, criterion, label in ((-0.2, "F", "Frobenius error"),
                                     (0.2, "k", "condition number")):
        right.bar(x + offset, [analyses[s][f"tau_{criterion}"] for s in config.BT_MAIN],
                  width=0.4, label=label)
    right.set_xticks(x, [f"{PANEL_NAMES[p]}, {n}" for p, n in config.BT_MAIN],
                     rotation=60, ha="right", fontsize=8)
    right.set_ylabel("Kendall tau with realized-risk ranking")
    right.set_title("Main design (p/n <= 0.2)")
    right.legend()
    reporting.save_figure(figure, "exp9_backtest")


def main() -> None:
    """Reproduce Tables 6 and 7."""
    analyses, infos = run_all()
    reversals, table7 = [], {}
    for design, settings in DESIGNS.items():
        chosen = [dict(design=design, panel=p, n=n, **r)
                  for p, n in settings for r in analyses[p, n]["reversals"]]
        table7[design] = backtest.count_reversals(chosen)
        reversals += chosen
    comparison = comparisons(analyses, table7)
    reporting.save_table(table6(analyses), "exp9_table6")
    reporting.save_table([{"design": d, **counts} for d, counts in table7.items()],
                         "exp9_table7")
    reporting.save_table(reversals, "exp9_reversals")
    reporting.save_table(comparison, "exp9_comparison")
    reporting.save_json({"panels": infos}, "exp9_data")
    plot(analyses)
    reporting.print_summary(comparison)
    print(table7)


if __name__ == "__main__":
    main()
