"""Mean-loss constant under volatility clustering and GARCH feedback (Tables 8 and 9)."""

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as synthetic
from src import (config, inference, moments, paper_values, parallel, reporting, theory,
                 volatility)

A = config.SV_KAPPA / 2


def cluster_constant(beta: float, gamma: float, key: tuple[int, ...]) -> dict:
    """K_dep = C_+ (Eh)^(-a) int E[F(I + y T_0) - F(I + y T_1)] a y^(-a-1) dy (Conjecture C.1)."""
    rng = parallel.stream(*key)
    h = synthetic.stationary_volatility(
        rng, config.KDEP_GOLDIE_CHAINS,
        config.KDEP_GOLDIE_PATHS // config.KDEP_GOLDIE_CHAINS, config.KDEP_GOLDIE_THIN,
        beta, gamma, config.SV_BURN)
    multipliers = beta + gamma * rng.standard_normal(config.KDEP_GOLDIE_DRAWS) ** 2
    c_plus = theory.goldie_constant(h, multipliers, A)
    mean_h = volatility.mean_volatility(beta, gamma)
    head, tail, lags, residual = synthetic.cluster_sums(
        rng, config.KDEP_CLUSTERS, config.SV_P, beta, gamma, config.KDEP_TRUNC,
        config.KDEP_MAX_LAG)
    integral = theory.cluster_integral(head, tail, A)
    return {"C_plus": c_plus, "Eh": mean_h, "Eh_simulated": float(h.mean()),
            "cluster_integral": integral, "K_dep": c_plus * mean_h ** (-A) * integral,
            "lags": lags, "largest_dropped_product": residual}


def simulate_paths(model: str, beta: float, gamma: float, n: int, reps: int,
                   correlation: np.ndarray, key: tuple[int, ...]) -> np.ndarray:
    """(RL_n, 1/n_eff, h_bar_n) of ``reps`` paths of the SV or GARCH model."""
    rng = parallel.stream(*key)
    if model == "SV":
        blocks = synthetic.sv_return_blocks(rng, reps, n, np.linalg.cholesky(correlation),
                                            beta, gamma, config.SV_BURN)
    else:
        blocks = synthetic.garch_return_blocks(rng, reps, n, correlation, beta, gamma,
                                               config.SV_BURN)
    return moments.loss_and_sample_size(blocks, correlation)


def run_cell(model: str, beta: float, gamma: float, n: int, reps: int,
             correlation: np.ndarray, key: tuple[int, ...]) -> dict:
    """Aggregate statistics of one (model, beta, n) cell."""
    pieces = parallel.split_reps(reps, max(4 * config.N_WORKERS, reps // 100))
    tasks = [(model, beta, gamma, n, size, correlation, (*key, i))
             for i, size in enumerate(pieces)]
    loss, inverse_neff, _ = np.concatenate(
        parallel.run_tasks(simulate_paths, tasks), axis=1)
    return {"model": model, "beta": beta, "n": n, "reps": reps,
            **moments.ratio_summary(loss, inverse_neff, n, config.SV_P, A)}


def size_chunk(beta: float, gamma: float, reps: int, correlation: np.ndarray,
               key: tuple[int, ...]) -> np.ndarray:
    """Rejections (subsampled test, block bootstrap) under GARCH feedback."""
    rng = parallel.stream(*key)
    w_a, w_b = inference.equal_variance_portfolios(
        correlation, synthetic.second_portfolio_draw(config.SEED_GARCH_DESIGN, config.SV_P))
    blocks = synthetic.garch_return_blocks(rng, reps, config.T9_SIZE_N, correlation, beta,
                                           gamma, config.SV_BURN)
    d = np.concatenate([(x @ w_a) ** 2 - (x @ w_b) ** 2 for _, x in blocks], axis=1)
    assert d.shape == (reps, config.T9_SIZE_N)
    return np.array([[inference.subsampled_sn_test(row)["reject"],
                      inference.circular_block_bootstrap_reject(row, rng)] for row in d])


def test_size(beta: float, gamma: float, correlation: np.ndarray,
              key: tuple[int, ...]) -> dict[str, float]:
    """Null rejection rates at the nominal 5% level (Appendix C.10)."""
    pieces = parallel.split_reps(config.T9_SIZE_REPS, 5 * config.N_WORKERS)
    tasks = [(beta, gamma, size, correlation, (*key, i)) for i, size in enumerate(pieces)]
    rejections = np.concatenate(parallel.run_tasks(size_chunk, tasks))
    return {"beta": beta, "n": config.T9_SIZE_N, "reps": len(rejections),
            "FMP": float(rejections[:, 0].mean()), "CBB": float(rejections[:, 1].mean())}


def size_sensitivity(beta: float, gamma: float, correlation: np.ndarray,
                     key: tuple[int, ...], paper: dict[str, float]) -> list[dict]:
    """Spread of the rejection rates over independent sets of replications."""
    sets = [test_size(beta, gamma, correlation, (*key, k))
            for k in range(config.T9_SIZE_CHECK_SETS)]
    rows = []
    for test in ("FMP", "CBB"):
        rates = [s[test] for s in sets]
        rows.append({"beta": beta, "test": test, "sets": len(rates),
                     "reps_per_set": config.T9_SIZE_REPS, "min": min(rates), "max": max(rates),
                     "pooled": float(np.mean(rates)), "paper": paper[test]})
    return rows


def ratio_sensitivity(correlation: np.ndarray) -> list[dict]:
    """Spread of the GARCH loss ratio of selected cells over independent seeds."""
    rows = []
    for j, (beta, n) in enumerate(config.T9_RATIO_CHECK_CELLS):
        gamma = volatility.solve_gamma(beta, config.SV_KAPPA)
        ratios = [run_cell("GARCH", beta, gamma, n, config.T9_REPS[n], correlation,
                           (4, 4, j, k))["ratio"] for k in range(config.T9_RATIO_CHECK_SETS)]
        low, high = paper_values.T9[beta]["ratio_range"]
        rows.append({"beta": beta, "n": n, "sets": len(ratios), "reps_per_set": config.T9_REPS[n],
                     "min": min(ratios), "max": max(ratios), "pooled": float(np.mean(ratios)),
                     "paper_low": low, "paper_high": high})
    return rows


def plot(cells: list[dict], constants: dict[float, float]) -> None:
    """Scaled mean loss against n for both models, with K_dep."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, beta in zip(axes, config.SV_BETAS):
        for model, marker in (("SV", "o"), ("GARCH", "s")):
            part = [c for c in cells if c["model"] == model and c["beta"] == beta]
            axis.errorbar([c["n"] for c in part], [c["scaled_mean_loss"] for c in part],
                          yerr=[c["scaled_mean_loss_se"] for c in part], marker=marker,
                          label=f"{model}, simulated")
        axis.axhline(constants[beta], color="black", linestyle="--", label="K_dep (SV)")
        axis.set_xscale("log")
        axis.set_xlabel("n")
        axis.set_title(f"beta = {beta}")
        axis.legend(fontsize=8)
    axes[0].set_ylabel(r"$n^{a-1} E[RL_n]$")
    figure.tight_layout()
    reporting.save_figure(figure, "exp4_clustering")


def comparisons(beta: float, constant: dict, cells: list[dict], size: dict) -> list[dict]:
    """Rows comparing Tables 8 and 9 and the test sizes with the paper."""
    t8, t9 = paper_values.T8[beta], paper_values.T9[beta]
    row = reporting.comparison_row
    rows = [
        row(f"C_+, beta={beta}", constant["C_plus"], t8["C_plus"], 0.005),
        row(f"Eh, beta={beta}", constant["Eh"], t8["Eh"], 5e-4),
        row(f"K_dep, beta={beta}", constant["K_dep"], t8["K_dep"], 2 * t8["K_dep_sd"]),
    ]
    for model, table, values in (("SV", "Table 8", t8), ("GARCH", "Table 9", t9)):
        part = [c for c in cells if c["model"] == model and c["beta"] == beta]
        for i, cell in enumerate(part):
            half = 2 * values["sim_se_last"] if i == len(part) - 1 else 0.0
            rows.append(row(f"{table} n^(a-1)E[RL], beta={beta}, n={cell['n']}",
                            cell["scaled_mean_loss"], values["sim"][i], half))
    low, high = t9["ratio_range"]
    for cell in (c for c in cells if c["model"] == "GARCH" and c["beta"] == beta):
        rows.append(row(f"Table 9 ratio to (p-1)E[1/n_eff], beta={beta}, n={cell['n']}",
                        cell["ratio"], (low + high) / 2, (high - low) / 2, (low, high)))
    for test in ("FMP", "CBB"):
        rows.append(row(f"GARCH rejection rate {test}, beta={beta}", size[test],
                        paper_values.T9_SIZE[beta][test]))
    return rows


def main() -> None:
    """Reproduce Appendix C.9 (Table 8) and Appendix C.10 (Table 9)."""
    correlation = synthetic.one_factor_sigma(config.SV_P, config.SEED_GARCH_DESIGN)
    cells, constants, sizes, comparison, k_dep = [], [], [], [], {}
    size_seeds = []
    for b, beta in enumerate(config.SV_BETAS):
        gamma = volatility.solve_gamma(beta, config.SV_KAPPA)
        seeds = parallel.run_tasks(
            cluster_constant, [(beta, gamma, (4, 0, b, s)) for s in range(config.KDEP_N_SEEDS)])
        constant = {key: float(np.mean([s[key] for s in seeds])) for key in seeds[0]}
        constant["K_dep_sd"] = float(np.std([s["K_dep"] for s in seeds], ddof=1))
        constants.append({"beta": beta, "gamma": gamma, **constant})
        k_dep[beta] = constant["K_dep"]
        beta_cells = []
        for i, n in enumerate(config.T8_NS):
            for m, (model, reps) in enumerate((("SV", config.T8_REPS[n]),
                                               ("GARCH", config.T9_REPS[n]))):
                beta_cells.append(run_cell(model, beta, gamma, n, reps, correlation,
                                           (4, 1, b, i, m)))
                print(beta_cells[-1], flush=True)
        sizes.append(test_size(beta, gamma, correlation, (4, 2, b)))
        size_seeds.extend(size_sensitivity(beta, gamma, correlation, (4, 3, b),
                                           paper_values.T9_SIZE[beta]))
        cells.extend(beta_cells)
        comparison.extend(comparisons(beta, constant, beta_cells, sizes[-1]))
    reporting.save_table(constants, "exp4_constants")
    reporting.save_table(cells, "exp4_scaled_loss")
    reporting.save_table(sizes, "exp4_test_size")
    reporting.save_table(size_seeds, "exp4_test_size_seeds")
    reporting.save_table(comparison, "exp4_comparison")
    reporting.save_table(ratio_sensitivity(correlation), "exp4_ratio_seeds")
    plot(cells, k_dep)
    reporting.print_summary(comparison)


if __name__ == "__main__":
    main()
