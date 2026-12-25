"""Decay of the Ledoit-Wolf intensity and the shrunk mean-loss constant K_LW.

Proposition 5.1 and Table 10.
"""

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as synthetic
from src import config, paper_values, parallel, reporting, shrinkage, theory

STATISTICS = (*shrinkage.INTENSITIES, "RL_S", "RL_LW")


def label(kappa: float) -> str:
    """Name of a return law."""
    return "Gaussian" if np.isinf(kappa) else f"t{kappa:g}"


def statistics_chunk(kappa: float, n: int, reps: int, key: tuple[int, ...]) -> np.ndarray:
    """Shrinkage statistics of ``reps`` samples of size ``n``."""
    rng = parallel.stream(*key)
    sigma = synthetic.one_factor_sigma(config.T10_P, config.T2_SIGMA_SEED)
    draw = synthetic.elliptical(sigma, kappa)
    x = np.concatenate(list(synthetic.iid_blocks(rng, draw, reps, n)), axis=1)
    return shrinkage.shrinkage_statistics(x, sigma)


def run_cell(kappa: float, n: int, key: tuple[int, ...]) -> dict:
    """Medians of the intensities and means of the losses in one cell."""
    reps = config.T10_REPS_LARGE if n >= 16_000 else config.T10_REPS
    pieces = parallel.split_reps(reps, 4 * config.N_WORKERS)
    tasks = [(kappa, n, size, (*key, i)) for i, size in enumerate(pieces)]
    values = np.concatenate(parallel.run_tasks(statistics_chunk, tasks))
    assert values.shape == (reps, len(STATISTICS))
    cell = {"law": label(kappa), "kappa": kappa, "n": n, "reps": reps}
    for i, name in enumerate(shrinkage.INTENSITIES):
        cell[f"median_{name}"] = float(np.median(values[:, i]))
    for i, name in enumerate(("S", "LW"), start=len(shrinkage.INTENSITIES)):
        cell[f"mean_RL_{name}"] = float(values[:, i].mean())
        cell[f"median_RL_{name}"] = float(np.median(values[:, i]))
    return cell


def slope_rows(cells: list[dict]) -> list[dict]:
    """Table 10: fitted and theoretical slopes and the LW/OAS intensity ratio."""
    rows = []
    for kappa in config.T10_KAPPAS:
        part = [c for c in cells if c["kappa"] == kappa]
        ns = tuple(c["n"] for c in part)
        row = {"law": label(kappa), "kappa": kappa,
               "theory_LW": shrinkage.theoretical_slope(kappa)}
        for name in shrinkage.INTENSITIES:
            row[f"slope_{name}"] = shrinkage.loglog_slope(
                ns, np.array([c[f"median_{name}"] for c in part]))
        row["LW_over_OAS_first_n"] = part[0]["median_LW"] / part[0]["median_OAS"]
        rows.append(row)
    return rows


def constant_rows() -> list[dict]:
    """K and K_LW by integrating the cost of one shock (same draws for both)."""
    sigma = synthetic.one_factor_sigma(config.T10_P, config.T2_SIGMA_SEED)
    normals = parallel.stream(config.SEED, 10, 99).standard_normal(
        (config.T10_K_DRAWS, config.T10_P))
    rows = []
    for kappa in config.T10_KAPPAS:
        if np.isinf(kappa):
            continue
        marks = np.sqrt((kappa - 2) / kappa) * normals @ np.linalg.cholesky(sigma).T
        k_s, k_lw = theory.shrunk_shock_constants(sigma, kappa, marks)
        rows.append({"kappa": kappa, "K": k_s, "K_LW": k_lw, "K_LW_over_K": k_lw / k_s})
    return rows


def scaled_loss_rows(cells: list[dict]) -> list[dict]:
    """n^(a-1) E[RL_n] of S and LW, a = kappa/2, and the LW gain in mean loss."""
    rows = []
    for c in cells:
        if np.isinf(c["kappa"]):
            continue
        scale = c["n"] ** (c["kappa"] / 2 - 1)
        rows.append({"kappa": c["kappa"], "n": c["n"],
                     "scaled_S": scale * c["mean_RL_S"], "scaled_LW": scale * c["mean_RL_LW"],
                     "mean_gain_LW": 1 - c["mean_RL_LW"] / c["mean_RL_S"]})
    return rows


def gain_row(kappa: float, replications: str, values: np.ndarray) -> dict:
    """Scaled mean losses and the LW gain at the largest n for one set of replications."""
    scale = config.T10_NS[-1] ** (kappa / 2 - 1)
    loss_s, loss_lw = (values[:, STATISTICS.index(name)] for name in ("RL_S", "RL_LW"))
    return {"law": label(kappa), "replications": replications, "reps": len(values),
            "scaled_S": scale * loss_s.mean(), "scaled_LW": scale * loss_lw.mean(),
            "mean_gain_LW": 1 - loss_lw.mean() / loss_s.mean(),
            "median_paired_gain_LW": float(np.median(1 - loss_lw / loss_s))}


def seed_sensitivity() -> list[dict]:
    """Spread of the scaled mean losses over independent sets of replications."""
    rows = []
    for j, kappa in enumerate(k for k in config.T10_KAPPAS if not np.isinf(k)):
        sets = []
        for k in range(config.T10_CHECK_SETS):
            pieces = parallel.split_reps(config.T10_REPS_LARGE, 4 * config.N_WORKERS)
            tasks = [(kappa, config.T10_NS[-1], size, (10, 500 + k, j, i))
                     for i, size in enumerate(pieces)]
            sets.append(np.concatenate(parallel.run_tasks(statistics_chunk, tasks)))
        rows += [gain_row(kappa, f"set {k + 1}", values) for k, values in enumerate(sets)]
        rows.append(gain_row(kappa, "pooled", np.concatenate(sets)))
    return rows


def comparisons(slopes: list[dict], constants: list[dict], losses: list[dict]) -> list[dict]:
    """Rows comparing Table 10 and Section 5.1 with the paper."""
    compare = reporting.comparison_row
    out = []
    for row in slopes:
        kappa = row["kappa"]
        out += [compare(f"slope {name}, {row['law']}", row[f"slope_{name}"],
                        paper_values.T10_SLOPES[name][kappa])
                for name in shrinkage.INTENSITIES]
        out.append(compare(f"LW/OAS intensity at n=250, {row['law']}",
                           row["LW_over_OAS_first_n"], paper_values.T10_RATIO[kappa]))
    for row in constants:
        paper_k, paper_lw = paper_values.T10_K[row["kappa"]]
        name = label(row["kappa"])
        out += [compare(f"K, {name}", row["K"], paper_k),
                compare(f"K_LW, {name}", row["K_LW"], paper_lw),
                compare(f"K_LW/K, {name}", row["K_LW_over_K"], paper_lw / paper_k)]
    for row in losses:
        if row["n"] == config.T10_NS[-1]:
            paper_s, paper_lw = paper_values.T10_LOSS[row["kappa"]]
            name = label(row["kappa"])
            out += [compare(f"n^(a-1) E[RL] S at n=16000, {name}", row["scaled_S"], paper_s),
                    compare(f"n^(a-1) E[RL] LW at n=16000, {name}", row["scaled_LW"], paper_lw)]
        if row["kappa"] == 3.0 and row["n"] in paper_values.LW_GAIN_KAPPA3:
            out.append(compare(f"mean-loss gain of LW, t3, n={row['n']}", row["mean_gain_LW"],
                               paper_values.LW_GAIN_KAPPA3[row["n"]]))
    return out


def plot(cells: list[dict]) -> None:
    """Median intensity against n by law, one panel per estimator."""
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for axis, name in zip(axes.ravel(), shrinkage.INTENSITIES):
        for kappa in config.T10_KAPPAS:
            part = [c for c in cells if c["kappa"] == kappa]
            axis.loglog([c["n"] for c in part], [c[f"median_{name}"] for c in part],
                        marker="o", label=label(kappa))
        axis.set_title(name)
        axis.set_ylabel("median intensity" if name in ("LW", "OAS") else "median ||Sh-S||/||S||")
    for axis in axes[1]:
        axis.set_xlabel("n")
    axes[0, 0].legend()
    reporting.save_figure(figure, "exp10_intensity")


def main() -> None:
    """Reproduce Table 10."""
    cells = [run_cell(kappa, n, (10, i, n))
             for i, kappa in enumerate(config.T10_KAPPAS) for n in config.T10_NS]
    slopes = slope_rows(cells)
    constants = constant_rows()
    losses = scaled_loss_rows(cells)
    comparison = comparisons(slopes, constants, losses)
    reporting.save_table(cells, "exp10_cells")
    reporting.save_table(slopes, "exp10_table10_slopes")
    reporting.save_table(constants, "exp10_table10_constants")
    reporting.save_table(losses, "exp10_scaled_loss")
    reporting.save_table(seed_sensitivity(), "exp10_seed_sensitivity")
    reporting.save_table(comparison, "exp10_comparison")
    plot(cells)
    reporting.print_summary(comparison)


if __name__ == "__main__":
    main()
