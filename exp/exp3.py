"""Mean decision loss under stochastic volatility and the effective sample size (Theorem 4.2)."""

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as synthetic
from src import config, moments, paper_values, parallel, reporting, volatility


def simulate_paths(beta: float, gamma: float, n: int, reps: int,
                   key: tuple[int, ...]) -> np.ndarray:
    """(RL_n, 1/n_eff, h_bar_n) of ``reps`` paths, shape (3, reps).

    The loss depends on the data only through the whitened returns, so R = I.
    """
    rng = parallel.stream(*key)
    identity = np.eye(config.SV_P)
    blocks = synthetic.sv_return_blocks(rng, reps, n, identity, beta, gamma, config.SV_BURN)
    return moments.loss_and_sample_size(blocks, identity)


def run_cell(beta: float, gamma: float, n: int, reps: int, key: tuple[int, ...]) -> dict:
    """Mean loss, mean inverse effective sample size, their ratio and the bounds."""
    pieces = parallel.split_reps(reps, 4 * config.N_WORKERS)
    tasks = [(beta, gamma, n, size, (*key, i)) for i, size in enumerate(pieces)]
    loss, inverse_neff, mean_h = np.concatenate(
        parallel.run_tasks(simulate_paths, tasks), axis=1)
    p, a = config.SV_P, config.SV_KAPPA / 2
    floor = config.SV_OMEGA / (1 - beta)
    upper_term = np.mean((1 + mean_h / floor) * (inverse_neff + 1.0 / n**2))
    lower = (p - 1) / (324 * p * (p + 2)) * inverse_neff.mean()
    assert lower <= loss.mean(), "lower bound of Theorem 4.2 violated"
    return {
        "beta": beta, "gamma": gamma, "n": n, "reps": reps,
        **moments.ratio_summary(loss, inverse_neff, n, p, a),
        "lower_bound": lower, "upper_bound_term": upper_term,
        "loss_over_upper_term": loss.mean() / upper_term,
    }


def plot(cells: list[dict]) -> None:
    """Ratio to (p-1) E[1/n_eff] and the scaled mean loss against n."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for beta in config.SV_BETAS:
        part = [c for c in cells if c["beta"] == beta]
        ns = [c["n"] for c in part]
        line = axes[0].errorbar(ns, [c["ratio"] for c in part],
                                yerr=[c["ratio_se"] for c in part], marker="o",
                                label=f"beta = {beta}, replication")
        axes[0].plot(ns, paper_values.ESS_RATIO[beta], "s--", color=line[0].get_color(),
                     label=f"beta = {beta}, paper")
        axes[1].plot(ns, [c["scaled_mean_loss"] for c in part], "o-", label=f"beta = {beta}")
    axes[0].set_ylabel(r"$E[RL_n] / ((p-1) E[1/n_{eff}])$")
    axes[0].set_title("Effective-sample-size approximation")
    axes[1].set_ylabel(r"$n^{a-1} E[RL_n]$")
    axes[1].set_title("Rate of Theorem 4.2")
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlabel("n")
        axis.legend(fontsize=8)
    figure.tight_layout()
    reporting.save_figure(figure, "exp3_effective_sample_size")


def main() -> None:
    """Reproduce the Section 4.1 simulation."""
    cells, comparison = [], []
    for b, beta in enumerate(config.SV_BETAS):
        gamma = volatility.solve_gamma(beta, config.SV_KAPPA)
        comparison.append(reporting.comparison_row(
            f"gamma, beta={beta}", gamma, paper_values.SV_GAMMA[beta], half_width=5e-5))
        for i, n in enumerate(config.ESS_NS):
            cell = run_cell(beta, gamma, n, config.ESS_REPS, (3, b, i))
            cells.append(cell)
            comparison.append(reporting.comparison_row(
                f"E[RL]/((p-1)E[1/n_eff]), beta={beta}, n={n}", cell["ratio"],
                paper_values.ESS_RATIO[beta][i]))
    reporting.save_table(cells, "exp3_effective_sample_size")
    reporting.save_table(comparison, "exp3_comparison")
    plot(cells)
    reporting.print_summary(comparison)


if __name__ == "__main__":
    main()
