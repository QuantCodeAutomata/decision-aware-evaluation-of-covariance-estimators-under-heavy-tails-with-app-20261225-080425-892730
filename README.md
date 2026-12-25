# Decision-Aware Evaluation of Covariance Estimators under Heavy Tails, with Application to Minimum-Variance Portfolios

Replication of the paper by Xavier Fonseca (2026, submitted to ACM Transactions on
Intelligent Systems and Technology).
Authors' code: <https://github.com/xavierfonsecaphd/decision-aware-gmv-heavy-tails>.

The paper studies the relative decision loss of covariance estimators that feed the global
minimum-variance (GMV) portfolio when returns are heavy tailed. This repository implements
its simulation studies and its empirical study, and compares the replicated numbers with the
paper's. The findings, verdicts and deviations are in [`results/RESULTS.md`](results/RESULTS.md).

## Experiments

| Command | Content | Paper |
|---|---|---|
| `python -m exp.exp1` | Mean decision loss of the sample covariance and the limiting constant K | Table 1, Theorem 3.4 |
| `python -m exp.exp2` | Finite-fourth-moment benchmark for n E[RL_n] | Appendix B, Corollary B.1 |
| `python -m exp.exp3` | Mean loss under stochastic volatility and effective sample size | Section 4.1, Theorem 4.2 |
| `python -m exp.exp4` | Conjectured constant K_dep and GARCH feedback | Tables 8 and 9 |
| `python -m exp.exp5` | Ledoit-Wolf shrinkage against the sample covariance, limit R* | Table 2, Theorem 5.2, Proposition 5.3 |
| `python -m exp.exp6` | Size of the tests under infinite-variance loss differentials | Table 3, Lemma 6.1 |
| `python -m exp.exp7` | Rank reversals between statistical criteria and decision loss | Section 7, Table 4 |
| `python -m exp.exp8` | Tail indices of daily portfolio returns | Table 5 |
| `python -m exp.exp9` | Out-of-sample GMV backtest of nine covariance predictors | Section 8, Tables 6 and 7 |
| `python -m exp.exp10` | Decay of the shrinkage intensity and the constant K_LW | Proposition 5.1, Table 10 |

Every experiment runs at the paper's sample sizes and, where the paper states them, its
replication counts. Each writes its tables (`.csv`, `.json`) and figures (`.png`) to
`results/`, with a `*_comparison.csv` that sets the replicated values next to the paper's.

## Setup and usage

Run from the repository root (Python 3.10 or later):

```bash
pip install -r requirements.txt
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # tests that need no download
python -m exp.exp1                      # one experiment; likewise exp2 ... exp10
./reproduce.sh                          # tests followed by all experiments
```

The experiments use 4 worker processes (`N_WORKERS` in `src/config.py`).

## Data

- Experiments 1-7 and 10 use simulated returns (`data/generate_synthetic.py`).
- Experiments 8 and 9 use the daily value-weighted portfolio returns of the
  [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
  the paper's data source (CRSP release 202610, January 1972 to October 2026). The library is
  public and needs no API key. `data/data_loader.py` downloads the archives on first use and
  caches them outside the repository (`FRENCH_CACHE_DIR`, by default the system temporary
  directory). The library is revised over time, so a later release can change the numbers.

`.env.example` lists the variable names of the QuantX Dataloader and Massive API keys; none
of the experiments calls these services.

## Layout

```
src/      estimators, decision loss, theory, inference, backtest; all parameters in config.py
exp/      one script per experiment
data/     synthetic return generators and the French Data Library loader
tests/    pytest suite
results/  aggregate tables, figures and RESULTS.md
```
