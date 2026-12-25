"""Finite-fourth-moment benchmark n E[RL_n] -> (p-1) E[tau^2] (Corollary B.1)."""

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as synthetic
from src import config, decision, moments, paper_values, parallel, reporting


def simulate_losses(nu: float, n: int, reps: int, key: tuple[int, ...]) -> np.ndarray:
    """Relative decision losses of ``reps`` elliptical samples of size ``n``."""
    rng = parallel.stream(*key)
    sigma = synthetic.ridge_sigma(config.CB_P, config.SEED)
    draw = synthetic.elliptical(sigma, nu)
    covs = moments.covariances(synthetic.iid_blocks(rng, draw, reps, n))
    return decision.relative_loss(covs, sigma)


def predicted_constant(nu: float) -> float:
    """(p-1) E[tau^2], with E[tau^2] = (nu-2)/(nu-4) for t_nu and 1 for Gaussian returns."""
    second = 1.0 if np.isinf(nu) else (nu - 2) / (nu - 4)
    return (config.CB_P - 1) * second


def run_cell(nu: float, n: int, reps: int, key: tuple[int, ...]) -> dict:
    """n times the mean loss at one sample size."""
    pieces = parallel.split_reps(reps, 4 * config.N_WORKERS)
    tasks = [(nu, n, size, (*key, i)) for i, size in enumerate(pieces)]
    losses = np.concatenate(parallel.run_tasks(simulate_losses, tasks))
    return {
        "law": "Gaussian" if np.isinf(nu) else f"t{nu:g}", "nu": nu, "n": n, "reps": reps,
        "n_mean_loss": n * losses.mean(),
        "standard_error": n * losses.std(ddof=1) / np.sqrt(reps),
        "predicted": predicted_constant(nu),
    }


def plot(cells: list[dict]) -> None:
    """n E[RL_n] against n with the predicted constants."""
    figure, axis = plt.subplots(figsize=(6.5, 4))
    for nu in config.CB_NU:
        part = [c for c in cells if c["nu"] == nu]
        line = axis.errorbar([c["n"] for c in part], [c["n_mean_loss"] for c in part],
                             yerr=[c["standard_error"] for c in part], marker="o",
                             label=f"{part[0]['law']}, replication")
        axis.plot([c["n"] for c in part], paper_values.CB_SIM[nu], "s--",
                  color=line[0].get_color(), label=f"{part[0]['law']}, paper")
        axis.axhline(predicted_constant(nu), color=line[0].get_color(), lw=0.8)
    axis.set_xscale("log")
    axis.set_xlabel("n")
    axis.set_ylabel(r"$n E[RL_n]$")
    axis.set_title("Corollary B.1: convergence to (p-1) E[tau^2]")
    axis.legend()
    reporting.save_figure(figure, "exp2_elliptical_benchmark")


def main() -> None:
    """Reproduce the Appendix B simulation."""
    cells, comparison = [], []
    for j, nu in enumerate(config.CB_NU):
        for i, n in enumerate(config.CB_NS):
            cell = run_cell(nu, n, config.CB_REPS[n], (2, j, i))
            cells.append(cell)
            comparison.append(reporting.comparison_row(
                f"n E[RL], {cell['law']}, n={n}", cell["n_mean_loss"], paper_values.CB_SIM[nu][i]))
    reporting.save_table(cells, "exp2_corollary_b1")
    reporting.save_table(comparison, "exp2_comparison")
    plot(cells)
    reporting.print_summary(comparison)


if __name__ == "__main__":
    main()
