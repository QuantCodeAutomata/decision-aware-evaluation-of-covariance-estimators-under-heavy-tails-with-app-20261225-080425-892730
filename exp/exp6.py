"""Size of tests of equal realized variance under infinite-variance loss differentials.

Table 3 and Lemma 6.1.
"""

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as synthetic
from src import (config, inference, paper_values, parallel, reporting, volatility)

TESTS = ("HAC-DM", "CBB", "FMP", "Centred")


def size_chunk(gamma: float, n: int, skewed: bool, reps: int,
               key: tuple[int, ...]) -> np.ndarray:
    """Rejections of the four tests in ``reps`` samples under H0, shape (reps, 4)."""
    rng = parallel.stream(*key)
    loadings, psi = synthetic.factor_innovations()
    covariance = np.outer(loadings, loadings) + np.diag(psi)
    w_a, w_b = inference.equal_variance_portfolios(
        covariance, synthetic.second_portfolio_draw(config.T3_DESIGN_SEED, config.T3_P))
    paths = np.concatenate(list(synthetic.stochastic_volatility_blocks(
        rng, reps, n, config.T3_BETA, gamma, config.SV_BURN)), axis=1)
    assert paths.shape == (reps, n)
    rejections = np.empty((reps, len(TESTS)), dtype=bool)
    for r, h in enumerate(paths):
        z = synthetic.draw_factor_innovations(rng, (n,), loadings, psi, skewed)
        d = h * ((z @ w_a) ** 2 - (z @ w_b) ** 2)  # X_t = sqrt(h_t) Z_t
        rejections[r] = (
            inference.hac_dm_pvalue(d) < config.NOMINAL_LEVEL,
            inference.circular_block_bootstrap_reject(d, rng),
            inference.subsampled_sn_test(d)["reject"],
            inference.subsampled_sn_test(d, centred=True)["reject"],
        )
    return rejections


def run_cell(kappa: float, gamma: float, design: str, n: int, key: tuple[int, ...]) -> dict:
    """Rejection rates of one (kappa, design, n) cell."""
    pieces = parallel.split_reps(config.T3_REPS, 5 * config.N_WORKERS)
    tasks = [(gamma, n, design == "skewed", size, (*key, i)) for i, size in enumerate(pieces)]
    rejections = np.concatenate(parallel.run_tasks(size_chunk, tasks))
    assert len(rejections) == config.T3_REPS
    rates = rejections.mean(axis=0)
    return {"kappa": kappa, "design": design, "n": n, "reps": config.T3_REPS,
            "block": inference.subsample_block(n),
            **{test: float(rate) for test, rate in zip(TESTS, rates)}}


def seed_sensitivity(gammas: dict[float, float]) -> list[dict]:
    """Spread of the rejection rates (per cent) of selected cells over independent seeds."""
    rows = []
    for j, (kappa, design, n) in enumerate(config.T3_CHECK_CELLS):
        sets = [run_cell(kappa, gammas[kappa], design, n, (6, 9, k, j))
                for k in range(config.T3_CHECK_SETS)]
        index = config.T3_NS.index(n)
        for test in TESTS:
            rates = [100 * s[test] for s in sets]
            rows.append({"kappa": kappa, "design": design, "n": n, "test": test,
                         "sets": len(rates), "reps_per_set": config.T3_REPS, "min": min(rates),
                         "max": max(rates), "pooled": float(np.mean(rates)),
                         "paper": paper_values.T3[(kappa, design)][test][index]})
    return rows


def comparisons(cells: list[dict]) -> list[dict]:
    """Rows comparing Table 3 with the paper; rates in per cent."""
    rows = []
    for cell in cells:
        paper = paper_values.T3[(cell["kappa"], cell["design"])]
        index = config.T3_NS.index(cell["n"])
        for test in TESTS:
            value = paper[test][index]
            # reported for reference: two Monte Carlo standard errors of the difference
            # of two size estimates; the verdict does not use it
            half = 200 * np.sqrt(2 * value / 100 * (1 - value / 100) / config.T3_REPS)
            row = reporting.comparison_row(
                f"{test}, kappa={cell['kappa']}, {cell['design']}, n={cell['n']}",
                100 * cell[test], value, stated_range=paper_values.T3_RANGES[test])
            rows.append(row | {"mc_half_width": half})
    return rows


def plot(cells: list[dict]) -> None:
    """Rejection rates by test and cell."""
    figure, axis = plt.subplots(figsize=(10, 4))
    labels = [f"{c['kappa']}\n{c['design'][:4]}\n{c['n']}" for c in cells]
    x = np.arange(len(cells))
    for i, test in enumerate(TESTS):
        axis.bar(x + 0.2 * i - 0.3, [100 * c[test] for c in cells], 0.2, label=test)
    axis.axhline(100 * config.NOMINAL_LEVEL, color="black", linestyle="--")
    axis.set_xticks(x, labels, fontsize=8)
    axis.set_xlabel("kappa / design / n")
    axis.set_ylabel("rejection rate under H0 (%)")
    axis.set_title("Size of tests of equal realized variance (nominal 5%)")
    axis.legend()
    reporting.save_figure(figure, "exp6_test_size")


def main() -> None:
    """Reproduce Table 3."""
    cells, gammas = [], []
    for k, kappa in enumerate(config.T3_KAPPAS):
        gamma = volatility.solve_gamma(config.T3_BETA, kappa)
        gammas.append({"kappa": kappa, "beta": config.T3_BETA, "gamma": gamma})
        for s, design in enumerate(("symmetric", "skewed")):
            for i, n in enumerate(config.T3_NS):
                cells.append(run_cell(kappa, gamma, design, n, (6, k, s, i)))
                print(cells[-1], flush=True)
    comparison = comparisons(cells)
    reporting.save_table(cells, "exp6_table3_size")
    reporting.save_table(gammas, "exp6_gamma")
    reporting.save_table(comparison, "exp6_comparison")
    reporting.save_table(seed_sensitivity({g["kappa"]: g["gamma"] for g in gammas}),
                         "exp6_seed_sensitivity")
    plot(cells)
    reporting.print_summary(comparison)


if __name__ == "__main__":
    main()
