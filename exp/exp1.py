"""Mean decision loss of the sample covariance under heavy tails (Table 1, Theorem 3.4)."""

import time

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as synthetic
from src import config, decision, moments, paper_values, parallel, reporting, theory

DESIGNS = ("symmetric", "skewed")


def simulate_losses(kappa: float, skewed: bool, n: int, reps: int, key: tuple[int, ...]) -> np.ndarray:
    """Relative decision losses of ``reps`` samples of size ``n``."""
    rng = parallel.stream(*key)
    draw = synthetic.scale_mixture(synthetic.table1_correlation(), kappa, skewed)
    sigma = synthetic.table1_population(kappa, skewed)
    covs = moments.covariances(synthetic.iid_blocks(rng, draw, reps, n))
    return decision.relative_loss(covs, sigma)


def limiting_constant(kappa: float, skewed: bool, key: tuple[int, ...]) -> tuple[float, float]:
    """K of Theorem 3.4 and its Monte Carlo standard error."""
    rng = parallel.stream(*key)
    factor = np.linalg.cholesky(synthetic.table1_correlation())

    def draw_y(m: int) -> np.ndarray:
        z = rng.standard_normal((m, config.T1_P)) @ factor.T
        return synthetic.skewed_base(z) if skewed else z

    return theory.shock_constant(synthetic.table1_population(kappa, skewed), kappa, draw_y)


def run_cell(kappa: float, design: str, n: int, reps: int, key: tuple[int, ...]) -> dict:
    """Mean, standard error and median of the scaled loss at one sample size."""
    skewed = design == "skewed"
    pieces = parallel.split_reps(reps, 4 * config.N_WORKERS)
    tasks = [(kappa, skewed, n, size, (*key, i)) for i, size in enumerate(pieces)]
    losses = np.concatenate(parallel.run_tasks(simulate_losses, tasks))
    a = kappa / 2
    return {
        "design": design, "kappa": kappa, "n": n, "reps": reps,
        "scaled_mean_loss": n ** (a - 1) * losses.mean(),
        "standard_error": n ** (a - 1) * losses.std(ddof=1) / np.sqrt(reps),
        "scaled_median_loss": n ** (2 * (kappa - 2) / kappa) * np.median(losses),
    }


def seed_sensitivity() -> list[dict]:
    """Scaled mean loss of selected cells on independent seeds."""
    rows = []
    for j, (design, kappa, n) in enumerate(config.T1_CHECK_CELLS):
        values = [run_cell(kappa, design, n, config.T1_REPS, (1, 900 + k, j))["scaled_mean_loss"]
                  for k in range(config.T1_CHECK_SETS)]
        paper = paper_values.T1_SIM[(design, kappa)][config.T1_NS.index(n)]
        rows.append({"design": design, "kappa": kappa, "n": n, "sets": len(values),
                     "reps_per_set": config.T1_REPS, "min": min(values),
                     "median": float(np.median(values)), "max": max(values),
                     "pooled": float(np.mean(values)), "paper": paper})
    return rows


def excess_over_constant(cells: list[dict]) -> list[dict]:
    """Rows comparing the deviation from K at the largest common n (per cent) with Section 3.3."""
    rows = []
    n = config.T1_NS[-1]
    for cell in (c for c in cells if c["n"] == n and c["kappa"] != 3.0):
        design, kappa = cell["design"], cell["kappa"]
        paper = 100 * (paper_values.T1_SIM[(design, kappa)][config.T1_NS.index(n)]
                       / paper_values.T1_K[(design, kappa)] - 1)
        rows.append(reporting.comparison_row(
            f"per cent above K, {design}, kappa={kappa}, n={n}",
            100 * (cell["ratio_to_K"] - 1), paper,
            stated_range=paper_values.T1_EXCESS_RANGE if kappa == 2.5 else None))
    return rows


def plot(cells: list[dict], constants: dict) -> None:
    """Scaled mean loss against n with the limiting constant K."""
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for row, design in enumerate(DESIGNS):
        for col, kappa in enumerate(config.T1_KAPPAS):
            axis = axes[row, col]
            part = [c for c in cells if c["design"] == design and c["kappa"] == kappa]
            ns = [c["n"] for c in part]
            axis.errorbar(ns, [c["scaled_mean_loss"] for c in part],
                          yerr=[c["standard_error"] for c in part], marker="o", label="replication")
            axis.plot(ns, paper_values.T1_SIM[(design, kappa)], "s--", label="paper")
            axis.axhline(constants[(design, kappa)], color="k", lw=0.8, label="K")
            axis.set_xscale("log")
            axis.set_title(f"{design}, kappa = {kappa}")
            axis.set_xlabel("n")
            axis.set_ylabel(r"$n^{a-1} E[RL_n]$")
    axes[0, 0].legend()
    figure.tight_layout()
    reporting.save_figure(figure, "exp1_table1_convergence")


def main() -> None:
    """Reproduce Table 1."""
    start = time.time()
    cells, constants, comparison, constant_rows = [], {}, [], []
    for d, design in enumerate(DESIGNS):
        for k, kappa in enumerate(config.T1_KAPPAS):
            value, error = limiting_constant(kappa, design == "skewed", (1, d, k, 99))
            constants[(design, kappa)] = value
            constant_rows.append({"design": design, "kappa": kappa, "K": value,
                                  "K_standard_error": error,
                                  "K_paper": paper_values.T1_K[(design, kappa)]})
            comparison.append(reporting.comparison_row(
                f"K, {design}, kappa={kappa}", value, paper_values.T1_K[(design, kappa)]))
            ns = config.T1_NS + config.T1_NS_EXTRA.get(kappa, ())
            for i, n in enumerate(ns):
                reps = config.T1_REPS_LARGE if n > config.T1_NS[-1] else config.T1_REPS
                cell = run_cell(kappa, design, n, reps, (1, d, k, i))
                cell["K"] = value
                cell["ratio_to_K"] = cell["scaled_mean_loss"] / value
                cells.append(cell)
                comparison.append(reporting.comparison_row(
                    f"n^(a-1) E[RL], {design}, kappa={kappa}, n={n}",
                    cell["scaled_mean_loss"], paper_values.T1_SIM[(design, kappa)][i]))
                print(f"{design} kappa={kappa} n={n}: {cell['scaled_mean_loss']:.3f} "
                      f"(K={value:.3f}) [{time.time() - start:.0f}s]", flush=True)
    comparison.extend(excess_over_constant(cells))
    reporting.save_table(cells, "exp1_table1_simulation")
    reporting.save_table(constant_rows, "exp1_table1_constants")
    reporting.save_table(comparison, "exp1_comparison")
    reporting.save_table(seed_sensitivity(), "exp1_seed_sensitivity")
    plot(cells, constants)
    reporting.print_summary(comparison)


if __name__ == "__main__":
    main()
