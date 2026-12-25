"""Second-order comparison of Ledoit-Wolf shrinkage and the sample covariance.

Table 2, Theorem 5.2 and Proposition 5.3.
"""

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as synthetic
from src import (config, decision, estimators, paper_values, parallel, reporting, theory)


def paired_losses(sigma: np.ndarray, nu: float, n: int, reps: int,
                  key: tuple[int, ...]) -> np.ndarray:
    """(RL_S, RL_LW) of ``reps`` samples of length n, shape (2, reps)."""
    rng = parallel.stream(*key)
    draw = synthetic.elliptical(sigma, nu)
    losses = np.empty((2, reps))
    for r in range(reps):
        rho, s, m = estimators.lw_intensity(draw(rng, (n,)))
        shrunk = rho * m * np.eye(len(sigma)) + (1.0 - rho) * s
        losses[:, r] = decision.relative_loss(np.stack([s, shrunk]), sigma)
    return losses


def scaled_difference(sigma: np.ndarray, nu: float, n: int, reps: int,
                      key: tuple[int, ...]) -> dict:
    """Summary of Q_n = r_n (RL_S - RL_LW) / RL_S in one cell."""
    pieces = parallel.split_reps(reps, 10 * config.N_WORKERS)
    tasks = [(sigma, nu, n, size, (*key, i)) for i, size in enumerate(pieces)]
    loss_s, loss_lw = np.concatenate(parallel.run_tasks(paired_losses, tasks), axis=1)
    assert len(loss_s) == reps
    gain = (loss_s - loss_lw) / loss_s
    rate = np.sqrt(n) if np.isinf(nu) else n ** ((nu - 2) / nu)  # Theorem 5.2
    q25, median, q75 = np.quantile(rate * gain, [0.25, 0.5, 0.75])
    cell = {"kappa": nu, "n": n, "reps": reps, "Q_median": median, "Q_iqr": q75 - q25,
            "P_LW_better": float(np.mean(loss_lw < loss_s)),
            "median_gain": float(np.median(gain)),
            "mean_RL_S": float(loss_s.mean()), "mean_RL_LW": float(loss_lw.mean())}
    if not np.isinf(nu):
        # the same statistic with r_n = n / a_n, a_n = (c n)^(1/a) of X = sigma Z
        scale = theory.tail_constant(nu) ** (2 / nu) * (nu - 2) / nu
        cell["Q_iqr_over_tail_scale"] = cell["Q_iqr"] / scale
    return cell


def gaussian_gain_sensitivity(sigma: np.ndarray) -> list[dict]:
    """Spread of the Gaussian median LW gain at the largest n over independent sets."""
    n, reps = max(config.T2_NS), config.T2_REPS_LARGE
    gains = []
    for k in range(config.T2_CHECK_SETS):
        pieces = parallel.split_reps(reps, 10)
        tasks = [(sigma, float("inf"), n, size, (5, 700 + k, i)) for i, size in enumerate(pieces)]
        loss_s, loss_lw = np.concatenate(parallel.run_tasks(paired_losses, tasks), axis=1)
        gains.append((loss_s - loss_lw) / loss_s)
    rows = [{"replications": f"set {k + 1}", "reps": reps,
             "median_gain": float(np.median(g))} for k, g in enumerate(gains)]
    pooled = np.concatenate(gains)
    return rows + [{"replications": "pooled", "reps": len(pooled),
                    "median_gain": float(np.median(pooled))}]


def limit_chunk(sigma: np.ndarray, nu: float, draws: int, key: tuple[int, ...]) -> np.ndarray:
    """Draws of R* from its LePage representation."""
    rng = parallel.stream(*key)
    gaussian = synthetic.elliptical(sigma, float("inf"))
    arrivals, marks = synthetic.lepage_points(rng, draws, config.T2_LEPAGE_TERMS, gaussian)
    remainder = gaussian(rng, (draws, config.T2_TAIL_BLOCKS))
    return theory.second_order_limit(sigma, nu, arrivals, marks, remainder)


def limit_law(sigma: np.ndarray, nu: float, key: tuple[int, ...]) -> dict:
    """P(R* > 0), median and interquartile range of the limit."""
    pieces = parallel.split_reps(config.T2_LIMIT_DRAWS,
                                 config.T2_LIMIT_DRAWS // config.T2_LIMIT_CHUNK)
    tasks = [(sigma, nu, size, (*key, i)) for i, size in enumerate(pieces)]
    values = np.concatenate(parallel.run_tasks(limit_chunk, tasks))
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    scale = theory.tail_constant(nu) ** (2 / nu) * (nu - 2) / nu
    return {"kappa": nu, "draws": len(values), "P_positive": float(np.mean(values > 0)),
            "median": median, "iqr": q75 - q25, "median_over_tail_scale": median / scale,
            "iqr_over_tail_scale": (q75 - q25) / scale}


def sign_chunk(sigma: np.ndarray, skewed: bool, draws: int, key: tuple[int, ...]) -> int:
    """Number of LePage draws with N < 0."""
    rng = parallel.stream(*key)
    if skewed:
        draw, covariance = synthetic.centred_skew_marks(sigma)
    else:
        draw, covariance = synthetic.elliptical(sigma, float("inf")), sigma
    arrivals, marks = synthetic.lepage_points(rng, draws, config.P53_TERMS, draw)
    return int(np.sum(theory.sign_statistic(covariance, config.P53_NU, arrivals, marks) < 0))


def sign_probability(sigma: np.ndarray, skewed: bool, key: tuple[int, ...]) -> dict:
    """P(N < 0) with its binomial standard error (Proposition 5.3)."""
    pieces = parallel.split_reps(config.P53_DRAWS, config.P53_DRAWS // config.T2_LIMIT_CHUNK)
    tasks = [(sigma, skewed, size, (*key, i)) for i, size in enumerate(pieces)]
    probability = sum(parallel.run_tasks(sign_chunk, tasks)) / config.P53_DRAWS
    return {"marks": "skewed" if skewed else "gaussian", "draws": config.P53_DRAWS,
            "P_negative": probability,
            "standard_error": float(np.sqrt(probability * (1 - probability) / config.P53_DRAWS))}


def sign_sensitivity(sigma: np.ndarray) -> list[dict]:
    """P(N < 0) for the skewed marks on independent sets of LePage draws."""
    values = [sign_probability(sigma, True, (5, 3, k))["P_negative"]
              for k in range(config.T2_CHECK_SETS)]
    return [{"marks": "skewed", "sets": len(values), "draws_per_set": config.P53_DRAWS,
             "min": min(values), "max": max(values), "pooled": float(np.mean(values)),
             "paper": paper_values.P53["skewed"]}]


def plot(cells: list[dict], limits: list[dict]) -> None:
    """IQR of Q_n and P(LW better) against n."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for nu in config.T2_KAPPAS:
        part = [c for c in cells if c["kappa"] == nu]
        label = "Gaussian" if np.isinf(nu) else f"kappa = {nu}"
        ns = [c["n"] for c in part]
        line = axes[0].plot(ns, [c["Q_iqr"] for c in part], marker="o", label=label)[0]
        for limit in (v for v in limits if v["kappa"] == nu):
            axes[0].axhline(limit["iqr"], color=line.get_color(), linestyle=":")
        axes[1].plot(ns, [c["P_LW_better"] for c in part], marker="o", label=label)
    axes[1].axhline(0.5, color="black", linewidth=0.8)
    for axis, title in zip(axes, ("IQR of Q_n (dotted: limit R*)", "P(RL_LW < RL_S)")):
        axis.set_xscale("log")
        axis.set_xlabel("n")
        axis.set_title(title)
        axis.legend(fontsize=8)
    figure.tight_layout()
    reporting.save_figure(figure, "exp5_second_order")


def comparisons(cells: list[dict], limits: list[dict], signs: list[dict]) -> list[dict]:
    """Rows comparing Table 2 and Proposition 5.3 with the paper."""
    row = reporting.comparison_row
    rows = []
    for nu in config.T2_KAPPAS:
        paper, name = paper_values.T2[nu], "Gaussian" if np.isinf(nu) else f"kappa={nu}"
        part = [c for c in cells if c["kappa"] == nu]
        for limit in (v for v in limits if v["kappa"] == nu):
            p_positive, median, iqr = paper["limit"]
            rows.append(row(f"limit P(R*>0), {name}", limit["P_positive"], p_positive))
            for suffix, label in (("", "r_n of Theorem 5.2"),
                                  ("_over_tail_scale", "r_n = n / a_n")):
                rows.append(row(f"limit median, {name}, {label}", limit["median" + suffix],
                                median, 0.1 * iqr))
                rows.append(row(f"limit IQR, {name}, {label}", limit["iqr" + suffix], iqr))
        for i, cell in enumerate(part):
            rows.append(row(f"IQR of Q_n, {name}, n={cell['n']}", cell["Q_iqr"], paper["iqr"][i]))
            if "Q_iqr_over_tail_scale" in cell:
                rows.append(row(f"IQR of Q_n, {name}, n={cell['n']}, r_n = n / a_n",
                                cell["Q_iqr_over_tail_scale"], paper["iqr"][i]))
            rows.append(row(f"P(LW<S), {name}, n={cell['n']}", cell["P_LW_better"],
                            paper["p_win"][i]))
        for label, cell, value in (("250", part[0], paper["gain"][0]),
                                   ("16000", part[-1], paper["gain"][1])):
            rows.append(row(f"median gain, {name}, n={label}", cell["median_gain"], value))
    for sign in signs:
        rows.append(row(f"P(N<0), {sign['marks']} marks", sign["P_negative"],
                        paper_values.P53[sign["marks"]], 2 * np.sqrt(2) * paper_values.P53["se"]))
    return rows


def main() -> None:
    """Reproduce Table 2 and the sign probabilities of Proposition 5.3."""
    sigma = synthetic.one_factor_sigma(config.T2_P, config.T2_SIGMA_SEED)
    cells, limits = [], []
    for k, nu in enumerate(config.T2_KAPPAS):
        for i, n in enumerate(config.T2_NS):
            reps = config.T2_REPS_LARGE if n == max(config.T2_NS) else config.T2_REPS
            cells.append(scaled_difference(sigma, nu, n, reps, (5, 0, k, i)))
            print(cells[-1], flush=True)
        if not np.isinf(nu):
            limits.append(limit_law(sigma, nu, (5, 1, k)))
            print(limits[-1], flush=True)
    signs = [sign_probability(sigma, skewed, (5, 2, int(skewed))) for skewed in (True, False)]
    print(signs)
    comparison = comparisons(cells, limits, signs)
    reporting.save_table(cells, "exp5_table2_finite_n")
    reporting.save_table(limits, "exp5_table2_limit")
    reporting.save_table(signs, "exp5_proposition53")
    reporting.save_table(comparison, "exp5_comparison")
    reporting.save_table(gaussian_gain_sensitivity(sigma), "exp5_gaussian_gain_seeds")
    reporting.save_table(sign_sensitivity(sigma), "exp5_proposition53_seeds")
    plot(cells, limits)
    reporting.print_summary(comparison)


if __name__ == "__main__":
    main()
