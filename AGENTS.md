# Guide for coding agents and contributors

Replication of X. Fonseca, "Decision-Aware Evaluation of Covariance Estimators under Heavy
Tails, with Application to Minimum-Variance Portfolios" (2026). Authors' code:
<https://github.com/xavierfonsecaphd/decision-aware-gmv-heavy-tails>.

## Layout

- `src/` flat library modules:
  - `config.py` all parameters; `paper_values.py` numbers reported by the paper
  - `decision.py` decision loss and criteria; `estimators.py` the nine covariance
    predictors; `shrinkage.py` shrinkage intensities
  - `theory.py`, `moments.py` limiting constants and limit laws; `volatility.py` stochastic
    volatility and GARCH recursions; `tails.py` Hill estimator and GARCH filter
  - `inference.py` subsampling, bootstrap and HAC tests; `rank_study.py` Section 7;
    `backtest.py` Section 8
  - `parallel.py` process pool and random streams; `reporting.py` tables and verdicts
- `exp/exp1.py` ... `exp/exp10.py` one script per experiment (see `README.md`)
- `data/generate_synthetic.py` simulated returns; `data/data_loader.py` French Data Library
- `tests/` pytest suite; `results/` aggregate tables, figures and `RESULTS.md`

## Commands (from the repository root)

- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest`; without downloads `python -m pytest -m "not market_data"`
- Experiments: `python -m exp.exp1` ... `python -m exp.exp10`; each runs the full paper
  configuration. `./reproduce.sh` runs the tests and all experiments.

## Conventions

- Parameters only in `src/config.py`, each with its meaning and source.
- Data only through `data/`. Downloads and caches stay outside the repository; never commit
  data or series indexed by date, only aggregate tables and `.png`/`.pdf` figures.
- Unit tests use synthetic inputs. Tests that need the downloaded portfolio returns are
  marked `market_data` and use one cached session fixture (`tests/conftest.py`).
- No experiment needs an API key. Keys, if ever used, go only in an uncommitted `.env`.
- Random streams derive from `config.SEED` through `parallel.stream`.
- A rerun overwrites the files in `results/`; the numbers and verdicts in
  `results/RESULTS.md` must then be checked against the new files and updated by hand.
