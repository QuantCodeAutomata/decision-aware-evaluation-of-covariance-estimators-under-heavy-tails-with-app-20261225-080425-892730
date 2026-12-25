"""Simulation study of rank reversals between statistical criteria and the GMV loss.

Section 7, Table 4.
"""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic as synthetic
from src import config, paper_values, parallel, rank_study, reporting
from src.estimators import lw_intensity, oas_intensity

DESIGNS = ("one-factor", "three-factor")
LAW_NAMES = {"gauss": "Gaussian", "t3": "t3", "skewt3": "skew-t3",
             "sv_slow": "SV slow", "sv_fast": "SV fast"}
TAUS = ("F", "F_star", "k", "g2")
COUNTS = ("significant", "k_agrees", "g2_agrees", "survives_F_star")
CHUNK_REPS = 100
IMPLIED_SKEW = "skew-t3 implied covariance"


def design_sigma(design: str, p: int) -> np.ndarray:
    """Population covariance of a design (Section 7.1)."""
    seed = config.S7_SIGMA_SEED + p
    if design == "one-factor":
        return synthetic.one_factor_sigma(p, seed)
    return synthetic.three_factor_sigma(p, seed + config.S7_THREE_FACTOR_SEED_OFFSET)


def cell_sample(rng: np.random.Generator, law: str, sigma: np.ndarray,
                reps: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns of one law and the population covariance they are scored against."""
    if law == IMPLIED_SKEW:
        draw, truth = synthetic.skew_t_implied_covariance(sigma, config.S7_T_NU)
        return draw(rng, (reps, n)), truth
    return synthetic.law_sample(rng, law, sigma, reps, n), sigma


def run_cell(design: str, law: str, p: int, n: int, key: tuple[int, ...]) -> dict:
    """Simulate and analyse one (design, law, p, n) cell."""
    rng = parallel.stream(*key)
    sigma = design_sigma(design, p)
    metrics = np.concatenate([
        rank_study.replication_metrics(*cell_sample(rng, law, sigma, size, n))
        for size in parallel.split_reps(config.S7_REPS, max(1, config.S7_REPS // CHUNK_REPS))])
    assert metrics.shape == (config.S7_REPS, len(config.PREDICTORS), len(rank_study.CRITERIA))
    return {"design": design, "law": LAW_NAMES.get(law, law), "p": p, "n": n,
            **rank_study.analyse_cell(metrics, rng)}


def table4(cells: list[dict], laws: tuple[str, ...] = tuple(LAW_NAMES.values())) -> list[dict]:
    """One row per design and law: mean Kendall tau and reversal counts."""
    rows = []
    for design in DESIGNS:
        for law in laws:
            group = [c for c in cells if (c["design"], c["law"]) == (design, law)]
            significant = [r for c in group for r in c["reversals"] if r["significant"]]
            rows.append({
                "design": design, "law": law,
                **{f"tau_{name}": float(np.mean([c["tau"][name] for c in group]))
                   for name in TAUS},
                "pairs": len(group) * 36,
                **{name: sum(r[name] for r in significant) for name in COUNTS},
            })
    return rows


def pooled_summary(cells: list[dict], rows: list[dict]) -> dict:
    """Totals by regime, most reversing pairs and average decision ranks."""
    heavy = [r for r in rows if r["law"] != "Gaussian"]
    gauss = [r for r in rows if r["law"] == "Gaussian"]
    total = {name: sum(r[name] for r in heavy) for name in (*COUNTS, "pairs")}
    pairs = Counter((r["a"], r["b"]) for c in cells if c["law"] != "Gaussian"
                    for r in c["reversals"] if r["significant"])
    ranks = np.mean([c["rl_rank"] for c in cells if c["law"] != "Gaussian"], axis=0)
    return {
        "gauss_significant": sum(r["significant"] for r in gauss),
        "gauss_pairs": sum(r["pairs"] for r in gauss),
        "heavy_significant": total["significant"], "heavy_pairs": total["pairs"],
        "heavy_survive_F_star": total["survives_F_star"],
        "heavy_k_agrees": total["k_agrees"],
        "heavy_tau_F": float(np.mean([r["tau_F"] for r in heavy])),
        "gauss_tau_F": float(np.mean([r["tau_F"] for r in gauss])),
        "heavy_tau_k": float(np.mean([r["tau_k"] for r in heavy])),
        "top_pairs": {f"{a} vs {b}": count for (a, b), count in pairs.most_common()},
        "heavy_average_rank": dict(zip(config.PREDICTORS, ranks.round(3).tolist())),
    }


def mechanism_cell(nu: float, key: tuple[int, ...]) -> dict:
    """Intensities and median S and LW criteria at p = 30, n = 120 (Section 7.2)."""
    rng = parallel.stream(*key)
    sigma = design_sigma("one-factor", config.S72_P)
    law = "gauss" if np.isinf(nu) else f"t{nu:.0f}"
    x = synthetic.law_sample(rng, law, sigma, config.S72_REPS, config.S72_N)
    medians = np.median(rank_study.replication_metrics(x, sigma), axis=0)
    row = {"nu": nu, "rho_LW": float(np.median([lw_intensity(s)[0] for s in x])),
           "rho_OAS": float(np.median([oas_intensity(s) for s in x]))}
    for name in ("S", "LW"):
        values = medians[config.PREDICTORS.index(name)]
        row.update({f"{name}_{c}": float(values[i])
                    for i, c in enumerate(rank_study.CRITERIA) if c in ("RL", "F", "k")})
    return row


def comparisons(rows: list[dict], summary: dict, mechanism: list[dict]) -> list[dict]:
    """Rows comparing Table 4 and Section 7 with the paper."""
    compare = reporting.comparison_row
    out = []
    names = tuple(f"tau_{t}" for t in TAUS) + COUNTS
    for row in rows:
        paper = paper_values.T4[(row["design"], row["law"])]
        out += [compare(f"{name}, {row['design']}, {row['law']}", row[name], value)
                for name, value in zip(names, paper)]
    out += [
        compare("Gaussian significant reversals (of 432)", summary["gauss_significant"], 4),
        compare("heavy-tailed significant reversals (of 1728)",
                summary["heavy_significant"], 283),
        compare("surviving F*", summary["heavy_survive_F_star"], 216),
        compare("ordered correctly by k", summary["heavy_k_agrees"], 184),
        compare("mean tau F, heavy", summary["heavy_tau_F"], 0.50),
        compare("mean tau F, Gaussian", summary["gauss_tau_F"], 0.67),
        compare("mean tau k, heavy", summary["heavy_tau_k"], 0.72),
    ]
    out += [compare(f"average decision rank {name}, heavy",
                    summary["heavy_average_rank"][name], value)
            for name, value in paper_values.T4_AVG_RANK_HEAVY.items()]
    out += [compare(f"reversals {a} vs {b}", summary["top_pairs"].get(f"{a} vs {b}", 0), value)
            for (a, b), value in paper_values.T4_TOP_PAIRS.items()]
    for row in mechanism:
        out.append(compare(f"Section 7.2 LW intensity, nu={row['nu']}", row["rho_LW"],
                           paper_values.S72_LW_INTENSITY[row["nu"]]))
        out.append(compare(f"Section 7.2 OAS intensity, nu={row['nu']}", row["rho_OAS"],
                           paper_values.S72_OAS_INTENSITY))
    t3 = mechanism[-1]
    out += [compare(f"Section 7.2 {name} {c}, t3", t3[f"{name}_{c}"], value)
            for name, block in paper_values.S72_T3.items() for c, value in block.items()]
    return out


def plot(rows: list[dict]) -> None:
    """Significant reversals and mean rank correlations by design and law."""
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    labels = [f"{r['design']}\n{r['law']}" for r in rows]
    x = np.arange(len(rows))
    axes[0].bar(x, [r["significant"] for r in rows])
    axes[0].set_ylabel("significant reversals")
    axes[0].set_title("Frobenius error versus decision loss (p in {10, 30}, n in {60, 120, 250})")
    for i, name in enumerate(TAUS):
        axes[1].bar(x + 0.2 * i - 0.3, [r[f"tau_{name}"] for r in rows], 0.2, label=name)
    axes[1].set_ylabel("mean Kendall tau with RL")
    axes[1].set_xticks(x, labels, fontsize=7)
    axes[1].set_xlabel("design / return law")
    axes[1].legend(ncol=4)
    reporting.save_figure(figure, "exp7_rank_reversals")


def main() -> None:
    """Reproduce Table 4 and the mechanism check of Section 7.2."""
    conditions = [{"design": d, "p": p, "condition_number": float(np.linalg.cond(design_sigma(d, p)))}
                  for d in DESIGNS for p in config.S7_PS]
    print(pd.DataFrame(conditions).to_string(index=False), flush=True)
    tasks = [(design, law, p, n, (7, i, j, p, n))
             for i, design in enumerate(DESIGNS) for j, law in enumerate(config.S7_LAWS)
             for p in config.S7_PS for n in config.S7_NS]
    cells = parallel.run_tasks(run_cell, tasks)
    rows = table4(cells)
    summary = pooled_summary(cells, rows)
    mechanism = parallel.run_tasks(
        mechanism_cell, [(nu, (7, 72, i)) for i, nu in enumerate(config.S72_NUS)])
    detail = [{"design": c["design"], "law": c["law"], "p": c["p"], "n": c["n"],
               "predictor": name,
               **{f"median_{crit}": c["medians"][i, j]
                  for j, crit in enumerate(rank_study.CRITERIA)}}
              for c in cells for i, name in enumerate(config.PREDICTORS)]
    implied = parallel.run_tasks(
        run_cell, [(design, IMPLIED_SKEW, p, n, (7, 9, i, p, n))
                   for i, design in enumerate(DESIGNS)
                   for p in config.S7_PS for n in config.S7_NS])
    reporting.save_table(table4(implied, (IMPLIED_SKEW,)), "exp7_skew_construction")
    comparison = comparisons(rows, summary, mechanism)
    reporting.save_table(conditions, "exp7_condition_numbers")
    reporting.save_table(detail, "exp7_cell_medians")
    reporting.save_table(rows, "exp7_table4")
    reporting.save_table(mechanism, "exp7_section72_mechanism")
    reporting.save_json(summary, "exp7_summary")
    reporting.save_table(comparison, "exp7_comparison")
    plot(rows)
    reporting.print_summary(comparison)
    print(summary)


if __name__ == "__main__":
    main()
