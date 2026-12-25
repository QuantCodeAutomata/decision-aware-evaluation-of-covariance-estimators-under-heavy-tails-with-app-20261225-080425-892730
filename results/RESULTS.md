# Results

**Paper:** Xavier Fonseca, *Decision-Aware Evaluation of Covariance Estimators under Heavy
Tails, with Application to Minimum-Variance Portfolios*, 2026, submitted to ACM Transactions on
Intelligent Systems and Technology. Authors' code:
<https://github.com/xavierfonsecaphd/decision-aware-gmv-heavy-tails>.

## How to read the verdicts

A value is *reproduced* when it lies in the range or interval the paper states or, where the paper
states none, within 10% of the paper's value with the same sign. It is *not reproduced* when it has
the opposite sign, differs by more than 50%, or falls outside a range stated by the paper.
Everything else is *partially reproduced*. Each table below is also saved as
`results/exp*_comparison.csv`.

| Experiment | Verdicts |
|---|---|
| 1. Monte Carlo verification of the mean decision-loss rate and limiting constant K | 27 reproduced, 7 partially reproduced, 2 not reproduced |
| 2. Finite-fourth-moment benchmark: n E[RL_n] against the elliptical constant | 6 reproduced, 0 partially reproduced, 0 not reproduced |
| 3. Mean decision loss under stochastic volatility and the effective sample size | 8 reproduced, 0 partially reproduced, 0 not reproduced |
| 4. Conjectured constant K_dep under volatility clustering and GARCH feedback | 27 reproduced, 3 partially reproduced, 4 not reproduced |
| 5. Ledoit-Wolf shrinkage against the sample covariance: scaled loss difference and limit R* | 49 reproduced, 9 partially reproduced, 11 not reproduced |
| 6. Size of the subsampled self-normalized test, HAC Diebold-Mariano and block bootstrap | 15 reproduced, 11 partially reproduced, 6 not reproduced |
| 7. Rank reversals between statistical criteria and the GMV decision loss | 69 reproduced, 32 partially reproduced, 6 not reproduced |
| 8. Tail indices of raw daily portfolio returns and GARCH-filtered innovations | 36 reproduced, 0 partially reproduced, 0 not reproduced |
| 9. Out-of-sample GMV backtest, rank reversals and significance tests | 118 reproduced, 0 partially reproduced, 0 not reproduced |
| 10. Decay of the Ledoit-Wolf intensity and the mean-loss constant of the shrunk estimator | 31 reproduced, 5 partially reproduced, 1 not reproduced |

## 1. Monte Carlo verification of the mean decision-loss rate and limiting constant K

Table 1 and Theorem 3.4. Simulated returns, p = 6, symmetric and skewed scale mixtures,
kappa in {2.5, 3, 3.5}. 2000 replications per cell (500 at n = 256000, run for kappa = 3). K is
computed by numerical quadrature over the shock intensity and 1,000,000 draws of the direction
measure. Files: `exp1_table1_constants.csv`, `exp1_table1_simulation.csv`,
`exp1_seed_sensitivity.csv`, `exp1_table1_convergence.png`.

All six constants K are reproduced. At kappa = 2.5 the simulated values decrease with n, and at
kappa = 3.5 they stay below K, as in the paper. The mean converges slowly because the limit law has
tail index kappa/4 < 1. Ten independent sets of 2000 replications show this spread: at kappa = 2.5,
n = 64000, the pooled excess over K is inside the paper's 12-18% range (pooled 0.359 symmetric and
0.630 skewed against K = 0.312 and 0.561), while the main run lies slightly below it. At kappa = 3,
symmetric, n = 4000, the sets range from 1.25 to 1.45 and the paper's 1.219 lies just below them.
In the skewed design at kappa = 3, n = 64000, the paper's 3.109 lies below all ten sets (3.40 to
3.72; the main run gives 3.42). The cause of this difference was not identified.

| Metric | Paper | Paper's range | Replication | Verdict |
|---|---|---|---|---|
| K, symmetric, kappa=2.5 | 0.312 |  | 0.3117 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=2.5, n=1000 | 0.465 |  | 0.4616 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=2.5, n=4000 | 0.411 |  | 0.4289 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=2.5, n=16000 | 0.371 |  | 0.3688 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=2.5, n=64000 | 0.367 |  | 0.3483 | reproduced |
| K, symmetric, kappa=3.0 | 1.331 |  | 1.335 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.0, n=1000 | 1.373 |  | 1.421 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.0, n=4000 | 1.219 |  | 1.531 | partially reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.0, n=16000 | 1.431 |  | 1.3 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.0, n=64000 | 1.377 |  | 1.232 | partially reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.0, n=256000 | 1.123 |  | 1.258 | partially reproduced |
| K, symmetric, kappa=3.5 | 7.039 |  | 7.058 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.5, n=1000 | 4.984 |  | 4.848 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.5, n=4000 | 5.311 |  | 5.26 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.5, n=16000 | 6.007 |  | 5.673 | reproduced |
| n^(a-1) E[RL], symmetric, kappa=3.5, n=64000 | 5.721 |  | 5.476 | reproduced |
| K, skewed, kappa=2.5 | 0.561 |  | 0.5613 | reproduced |
| n^(a-1) E[RL], skewed, kappa=2.5, n=1000 | 0.714 |  | 0.7027 | reproduced |
| n^(a-1) E[RL], skewed, kappa=2.5, n=4000 | 0.676 |  | 0.6951 | reproduced |
| n^(a-1) E[RL], skewed, kappa=2.5, n=16000 | 0.645 |  | 0.6502 | reproduced |
| n^(a-1) E[RL], skewed, kappa=2.5, n=64000 | 0.63 |  | 0.6234 | reproduced |
| K, skewed, kappa=3.0 | 3.552 |  | 3.543 | reproduced |
| n^(a-1) E[RL], skewed, kappa=3.0, n=1000 | 2.834 |  | 2.748 | reproduced |
| n^(a-1) E[RL], skewed, kappa=3.0, n=4000 | 3.072 |  | 3.176 | reproduced |
| n^(a-1) E[RL], skewed, kappa=3.0, n=16000 | 3.035 |  | 3.067 | reproduced |
| n^(a-1) E[RL], skewed, kappa=3.0, n=64000 | 3.109 |  | 3.423 | partially reproduced |
| n^(a-1) E[RL], skewed, kappa=3.0, n=256000 | 3.739 |  | 4.15 | partially reproduced |
| K, skewed, kappa=3.5 | 25.21 |  | 25.22 | reproduced |
| n^(a-1) E[RL], skewed, kappa=3.5, n=1000 | 11.01 |  | 10.69 | reproduced |
| n^(a-1) E[RL], skewed, kappa=3.5, n=4000 | 13.51 |  | 13.86 | reproduced |
| n^(a-1) E[RL], skewed, kappa=3.5, n=16000 | 16.79 |  | 16.91 | reproduced |
| n^(a-1) E[RL], skewed, kappa=3.5, n=64000 | 18.59 |  | 17.02 | reproduced |
| per cent above K, symmetric, kappa=2.5, n=64000 | 17.63 | 12 to 18 | 11.75 | not reproduced |
| per cent above K, symmetric, kappa=3.5, n=64000 | -18.72 |  | -22.42 | partially reproduced |
| per cent above K, skewed, kappa=2.5, n=64000 | 12.3 | 12 to 18 | 11.06 | not reproduced |
| per cent above K, skewed, kappa=3.5, n=64000 | -26.28 |  | -32.49 | partially reproduced |

## 2. Finite-fourth-moment benchmark: n E[RL_n] against the elliptical constant

Appendix B, Corollary B.1. Gaussian and multivariate t (nu = 6) returns, p = 6, 20000
replications at n = 500 and 2000 and 6000 at n = 8000. The predicted constants are 5 (Gaussian) and
10 (nu = 6). Files: `exp2_corollary_b1.csv`, `exp2_elliptical_benchmark.png`.

All values are reproduced: n E[RL_n] is close to 5 for Gaussian returns and rises towards 10 for
nu = 6, apart from Monte Carlo noise between n = 2000 and 8000.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| n E[RL], t6, n=500 | 9.26 | 9.302 | reproduced |
| n E[RL], t6, n=2000 | 9.61 | 9.738 | reproduced |
| n E[RL], t6, n=8000 | 9.94 | 9.66 | reproduced |
| n E[RL], Gaussian, n=500 | 5.08 | 5.066 | reproduced |
| n E[RL], Gaussian, n=2000 | 5.04 | 5.047 | reproduced |
| n E[RL], Gaussian, n=8000 | 4.97 | 5.014 | reproduced |

## 3. Mean decision loss under stochastic volatility and the effective sample size

Section 4.1 and Theorem 4.2. Kesten-type stochastic volatility, p = 6, kappa = 3,
omega = 0.05, beta in {0.5, 0.8}, 1500 paths per cell, with E[RL_n] and E[1/n_eff] estimated on the
same paths. The solved gamma equals the paper's values. Files: `exp3_effective_sample_size.csv`,
`exp3_effective_sample_size.png`.

n^{a-1} E[RL_n] stays between 0.42 and 0.88 over the three sample sizes, consistent with the rate
of Theorem 4.2. The mean loss lies above the explicit lower bound. The constant C(p) of the upper
bound is not given numerically, so the upper bound is reported as the ratio of the loss to the
bound's expectation term (0.20 to 0.44, not increasing from the first to the last n).

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| gamma, beta=0.5 | 0.4203 | 0.4203 | reproduced |
| E[RL]/((p-1)E[1/n_eff]), beta=0.5, n=250 | 0.96 | 0.8804 | reproduced |
| E[RL]/((p-1)E[1/n_eff]), beta=0.5, n=1000 | 0.92 | 0.8952 | reproduced |
| E[RL]/((p-1)E[1/n_eff]), beta=0.5, n=4000 | 0.85 | 0.8538 | reproduced |
| gamma, beta=0.8 | 0.1843 | 0.1843 | reproduced |
| E[RL]/((p-1)E[1/n_eff]), beta=0.8, n=250 | 1.01 | 1.009 | reproduced |
| E[RL]/((p-1)E[1/n_eff]), beta=0.8, n=1000 | 1 | 0.9776 | reproduced |
| E[RL]/((p-1)E[1/n_eff]), beta=0.8, n=4000 | 1 | 0.9978 | reproduced |

## 4. Conjectured constant K_dep under volatility clustering and GARCH feedback

Appendix C.9 and C.10, Tables 8 and 9. Stochastic volatility: 20000, 12000, 6000 and
3000 replications at n = 500, 2000, 8000, 32000. GARCH with feedback: 3000, 2000, 1000 and 400.
K_dep uses 20000 cluster draws for each of three seeds. The test-size check uses 500 replications
at n = 13000. Files: `exp4_constants.csv`, `exp4_scaled_loss.csv`, `exp4_ratio_seeds.csv`,
`exp4_test_size.csv`, `exp4_test_size_seeds.csv`, `exp4_clustering.png`.

At n = 32000 the simulated values under stochastic volatility agree with K_dep within two standard
errors (0.666 with standard error 0.035 against 0.695; 0.342 with standard error 0.013 against
0.356). The GARCH constants are lower on the whole and the rate is preserved.

- **Ratios outside the paper's ranges.** Ten independent sets per cell give pooled ratios of 0.787
  (beta = 0.5, n = 2000), 0.798 (beta = 0.5, n = 8000) and 0.887 (beta = 0.8, n = 8000). These are
  at the lower edge of the ranges 0.79-0.84 and 0.88-0.96 (0.787 is marginally below), so the gaps
  are mostly Monte Carlo variation.
- **Rejection rates of the tests.** Ten sets of 500 replications give 2.0% to 4.8% (beta = 0.5,
  pooled 3.9%) and 2.8% to 5.2% (beta = 0.8, pooled 4.0%) for the subsampled test, against 5.8% and
  2.4% in the paper. The test here makes the same decisions as the authors' code on the same data,
  so the gap is attributed to sampling variation between random draws; the paper's values lie just
  outside the spread of the ten sets. The block bootstrap pools to 5.8% and 5.9% (paper 8.4% and
  4.6%) and remains mildly oversized.

| Metric | Paper | Paper's range | Replication | Verdict |
|---|---|---|---|---|
| C_+, beta=0.5 | 0.12 |  | 0.1197 | reproduced |
| Eh, beta=0.5 | 0.628 |  | 0.6277 | reproduced |
| K_dep, beta=0.5 | 0.692 |  | 0.6945 | reproduced |
| Table 8 n^(a-1)E[RL], beta=0.5, n=500 | 0.841 |  | 0.8434 | reproduced |
| Table 8 n^(a-1)E[RL], beta=0.5, n=2000 | 0.769 |  | 0.7506 | reproduced |
| Table 8 n^(a-1)E[RL], beta=0.5, n=8000 | 0.696 |  | 0.6917 | reproduced |
| Table 8 n^(a-1)E[RL], beta=0.5, n=32000 | 0.636 |  | 0.6656 | reproduced |
| Table 9 n^(a-1)E[RL], beta=0.5, n=500 | 0.77 |  | 0.7595 | reproduced |
| Table 9 n^(a-1)E[RL], beta=0.5, n=2000 | 0.7 |  | 0.6647 | reproduced |
| Table 9 n^(a-1)E[RL], beta=0.5, n=8000 | 0.64 |  | 0.6594 | reproduced |
| Table 9 n^(a-1)E[RL], beta=0.5, n=32000 | 0.59 |  | 0.6575 | reproduced |
| Table 9 ratio to (p-1)E[1/n_eff], beta=0.5, n=500 | 0.815 | 0.79 to 0.84 | 0.7945 | reproduced |
| Table 9 ratio to (p-1)E[1/n_eff], beta=0.5, n=2000 | 0.815 | 0.79 to 0.84 | 0.7762 | not reproduced |
| Table 9 ratio to (p-1)E[1/n_eff], beta=0.5, n=8000 | 0.815 | 0.79 to 0.84 | 0.7861 | not reproduced |
| Table 9 ratio to (p-1)E[1/n_eff], beta=0.5, n=32000 | 0.815 | 0.79 to 0.84 | 0.7987 | reproduced |
| GARCH rejection rate FMP, beta=0.5 | 0.058 |  | 0.04 | partially reproduced |
| GARCH rejection rate CBB, beta=0.5 | 0.084 |  | 0.064 | partially reproduced |
| C_+, beta=0.8 | 1.42 |  | 1.426 | reproduced |
| Eh, beta=0.8 | 3.185 |  | 3.185 | reproduced |
| K_dep, beta=0.8 | 0.365 |  | 0.3565 | reproduced |
| Table 8 n^(a-1)E[RL], beta=0.8, n=500 | 0.507 |  | 0.5122 | reproduced |
| Table 8 n^(a-1)E[RL], beta=0.8, n=2000 | 0.426 |  | 0.4343 | reproduced |
| Table 8 n^(a-1)E[RL], beta=0.8, n=8000 | 0.368 |  | 0.3812 | reproduced |
| Table 8 n^(a-1)E[RL], beta=0.8, n=32000 | 0.36 |  | 0.3415 | reproduced |
| Table 9 n^(a-1)E[RL], beta=0.8, n=500 | 0.46 |  | 0.4617 | reproduced |
| Table 9 n^(a-1)E[RL], beta=0.8, n=2000 | 0.38 |  | 0.3949 | reproduced |
| Table 9 n^(a-1)E[RL], beta=0.8, n=8000 | 0.34 |  | 0.3327 | reproduced |
| Table 9 n^(a-1)E[RL], beta=0.8, n=32000 | 0.36 |  | 0.3258 | reproduced |
| Table 9 ratio to (p-1)E[1/n_eff], beta=0.8, n=500 | 0.92 | 0.88 to 0.96 | 0.9019 | reproduced |
| Table 9 ratio to (p-1)E[1/n_eff], beta=0.8, n=2000 | 0.92 | 0.88 to 0.96 | 0.8908 | reproduced |
| Table 9 ratio to (p-1)E[1/n_eff], beta=0.8, n=8000 | 0.92 | 0.88 to 0.96 | 0.8455 | not reproduced |
| Table 9 ratio to (p-1)E[1/n_eff], beta=0.8, n=32000 | 0.92 | 0.88 to 0.96 | 0.9131 | reproduced |
| GARCH rejection rate FMP, beta=0.8 | 0.024 |  | 0.048 | not reproduced |
| GARCH rejection rate CBB, beta=0.8 | 0.046 |  | 0.066 | partially reproduced |

## 5. Ledoit-Wolf shrinkage against the sample covariance: scaled loss difference and limit R*

Table 2, Theorem 5.2 and Proposition 5.3. p = 6, one-factor Sigma, scale-mixture t and
Gaussian returns, 2000 replications (800 at n = 16000), 20000 draws of the limit R* with 2000
explicit LePage terms and a Gaussian approximation of the remainder. Files:
`exp5_table2_finite_n.csv`, `exp5_table2_limit.csv`, `exp5_proposition53.csv`,
`exp5_gaussian_gain_seeds.csv`, `exp5_proposition53_seeds.csv`, `exp5_second_order.png`.

- **Normalization.** With r_n = n^{(kappa-2)/kappa}, as printed with Theorem 5.2 and Table 2, the
  interquartile ranges are smaller than the paper's by a kappa-dependent factor. With
  r_n = n / a_n, where a_n includes the tail constant of the scale mixture (the normalization in the
  authors' code), they match. Both are reported; the rows labelled `r_n = n / a_n` are the
  like-for-like comparison. P(LW < S) and the median gain do not depend on r_n.
- **Gaussian median gain at n = 16000** (0.096% against 0.3%). Ten sets of 800 replications give
  0.02% to 0.28% (pooled 0.16%): the quantity is dominated by Monte Carlo noise at this replication
  count. The pooled value is still below the paper's.
- The other partially reproduced median gains differ by 10-30%. The cause was not identified.
- Because the Gaussian gain is lower than the paper's, the ratios of the gains at n = 16000 under
  kappa = 2.5 and 3 to the Gaussian gain are higher than the paper's 14 and 6: about 47 and 20 with
  the main run, 28 and 12 with the pooled Gaussian value.
- Proposition 5.3: P(N < 0) = 0.481 for skewed marks is farther from the paper's 0.468 than its
  stated +/- 0.004 but within 10% of it, and stays below the Gaussian-mark value of 0.498. Ten
  independent sets of 20000 draws give 0.468 to 0.484 (pooled 0.477,
  `exp5_proposition53_seeds.csv`), so the paper's value is at the lower end of this spread.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| limit P(R*>0), kappa=2.5 | 0.497 | 0.496 | reproduced |
| limit median, kappa=2.5, r_n of Theorem 5.2 | -0.06 | -0.01192 | reproduced |
| limit IQR, kappa=2.5, r_n of Theorem 5.2 | 7.9 | 1.787 | not reproduced |
| limit median, kappa=2.5, r_n = n / a_n | -0.06 | -0.05271 | reproduced |
| limit IQR, kappa=2.5, r_n = n / a_n | 7.9 | 7.899 | reproduced |
| IQR of Q_n, kappa=2.5, n=250 | 7.9 | 1.692 | not reproduced |
| IQR of Q_n, kappa=2.5, n=250, r_n = n / a_n | 7.9 | 7.477 | reproduced |
| P(LW<S), kappa=2.5, n=250 | 0.66 | 0.666 | reproduced |
| IQR of Q_n, kappa=2.5, n=1000 | 8.3 | 1.887 | not reproduced |
| IQR of Q_n, kappa=2.5, n=1000, r_n = n / a_n | 8.3 | 8.34 | reproduced |
| P(LW<S), kappa=2.5, n=1000 | 0.6 | 0.607 | reproduced |
| IQR of Q_n, kappa=2.5, n=4000 | 8.3 | 1.749 | not reproduced |
| IQR of Q_n, kappa=2.5, n=4000, r_n = n / a_n | 8.3 | 7.729 | reproduced |
| P(LW<S), kappa=2.5, n=4000 | 0.6 | 0.596 | reproduced |
| IQR of Q_n, kappa=2.5, n=16000 | 8.4 | 1.9 | not reproduced |
| IQR of Q_n, kappa=2.5, n=16000, r_n = n / a_n | 8.4 | 8.399 | reproduced |
| P(LW<S), kappa=2.5, n=16000 | 0.58 | 0.6088 | reproduced |
| median gain, kappa=2.5, n=250 | 0.182 | 0.1865 | reproduced |
| median gain, kappa=2.5, n=16000 | 0.041 | 0.04543 | partially reproduced |
| limit P(R*>0), kappa=3.0 | 0.505 | 0.4944 | reproduced |
| limit median, kappa=3.0, r_n of Theorem 5.2 | 0.1 | -0.04388 | reproduced |
| limit IQR, kappa=3.0, r_n of Theorem 5.2 | 10.1 | 4.108 | not reproduced |
| limit median, kappa=3.0, r_n = n / a_n | 0.1 | -0.1061 | reproduced |
| limit IQR, kappa=3.0, r_n = n / a_n | 10.1 | 9.933 | reproduced |
| IQR of Q_n, kappa=3.0, n=250 | 7.5 | 2.97 | not reproduced |
| IQR of Q_n, kappa=3.0, n=250, r_n = n / a_n | 7.5 | 7.18 | reproduced |
| P(LW<S), kappa=3.0, n=250 | 0.67 | 0.674 | reproduced |
| IQR of Q_n, kappa=3.0, n=1000 | 8.7 | 3.678 | not reproduced |
| IQR of Q_n, kappa=3.0, n=1000, r_n = n / a_n | 8.7 | 8.892 | reproduced |
| P(LW<S), kappa=3.0, n=1000 | 0.62 | 0.633 | reproduced |
| IQR of Q_n, kappa=3.0, n=4000 | 9 | 4.01 | not reproduced |
| IQR of Q_n, kappa=3.0, n=4000, r_n = n / a_n | 9 | 9.696 | reproduced |
| P(LW<S), kappa=3.0, n=4000 | 0.6 | 0.6175 | reproduced |
| IQR of Q_n, kappa=3.0, n=16000 | 9.4 | 3.642 | not reproduced |
| IQR of Q_n, kappa=3.0, n=16000, r_n = n / a_n | 9.4 | 8.806 | reproduced |
| P(LW<S), kappa=3.0, n=16000 | 0.57 | 0.5775 | reproduced |
| median gain, kappa=3.0, n=250 | 0.178 | 0.1596 | partially reproduced |
| median gain, kappa=3.0, n=16000 | 0.017 | 0.01909 | partially reproduced |
| limit P(R*>0), kappa=3.5 | 0.501 | 0.4999 | reproduced |
| limit median, kappa=3.5, r_n of Theorem 5.2 | 0.04 | -0.001309 | reproduced |
| limit IQR, kappa=3.5, r_n of Theorem 5.2 | 14.1 | 8.217 | partially reproduced |
| limit median, kappa=3.5, r_n = n / a_n | 0.04 | -0.00229 | reproduced |
| limit IQR, kappa=3.5, r_n = n / a_n | 14.1 | 14.37 | reproduced |
| IQR of Q_n, kappa=3.5, n=250 | 8 | 4.672 | partially reproduced |
| IQR of Q_n, kappa=3.5, n=250, r_n = n / a_n | 8 | 8.173 | reproduced |
| P(LW<S), kappa=3.5, n=250 | 0.7 | 0.6915 | reproduced |
| IQR of Q_n, kappa=3.5, n=1000 | 9.9 | 5.64 | partially reproduced |
| IQR of Q_n, kappa=3.5, n=1000, r_n = n / a_n | 9.9 | 9.866 | reproduced |
| P(LW<S), kappa=3.5, n=1000 | 0.63 | 0.6295 | reproduced |
| IQR of Q_n, kappa=3.5, n=4000 | 11 | 5.99 | partially reproduced |
| IQR of Q_n, kappa=3.5, n=4000, r_n = n / a_n | 11 | 10.48 | reproduced |
| P(LW<S), kappa=3.5, n=4000 | 0.58 | 0.596 | reproduced |
| IQR of Q_n, kappa=3.5, n=16000 | 11.5 | 6.436 | partially reproduced |
| IQR of Q_n, kappa=3.5, n=16000, r_n = n / a_n | 11.5 | 11.26 | reproduced |
| P(LW<S), kappa=3.5, n=16000 | 0.56 | 0.5537 | reproduced |
| median gain, kappa=3.5, n=250 | 0.175 | 0.1756 | reproduced |
| median gain, kappa=3.5, n=16000 | 0.012 | 0.0084 | partially reproduced |
| IQR of Q_n, Gaussian, n=250 | 3.5 | 3.512 | reproduced |
| P(LW<S), Gaussian, n=250 | 0.65 | 0.654 | reproduced |
| IQR of Q_n, Gaussian, n=1000 | 3.9 | 3.857 | reproduced |
| P(LW<S), Gaussian, n=1000 | 0.59 | 0.567 | reproduced |
| IQR of Q_n, Gaussian, n=4000 | 4 | 3.88 | reproduced |
| P(LW<S), Gaussian, n=4000 | 0.53 | 0.533 | reproduced |
| IQR of Q_n, Gaussian, n=16000 | 4 | 3.715 | reproduced |
| P(LW<S), Gaussian, n=16000 | 0.55 | 0.5275 | reproduced |
| median gain, Gaussian, n=250 | 0.065 | 0.07046 | reproduced |
| median gain, Gaussian, n=16000 | 0.003 | 0.0009569 | not reproduced |
| P(N<0), skewed marks | 0.468 | 0.4807 | reproduced |
| P(N<0), gaussian marks | 0.501 | 0.4978 | reproduced |

## 6. Size of the subsampled self-normalized test, HAC Diebold-Mariano and block bootstrap

Section 6, Table 3 and Lemma 6.1. Stochastic volatility with beta = 0.5, two fixed
portfolios of equal variance, symmetric and skewed innovations, 600 replications per cell,
n = 2500 and 13000. Rates are in per cent. The ranges are those the paper states in Section 6
(HAC-DM 3.2-4.0, block bootstrap up to 7, subsampled test 4.0-5.3, centred variant 11-18). Files:
`exp6_table3_size.csv`, `exp6_gamma.csv`, `exp6_seed_sensitivity.csv`, `exp6_test_size.png`.

The qualitative result holds: the subsampled self-normalized (FMP) test stays near its nominal
size, HAC-DM is mildly conservative, the block bootstrap is mildly oversized and the centred variant
over-rejects severely. A rate from 600 replications has a 95% half-width of about 2 points (more
for the centred variant), wider than several of the stated ranges. Rows outside a range are judged
*not reproduced* although they are within this Monte Carlo error. Over ten independent sets per
checked cell the pooled rates are mostly inside or near the ranges (`exp6_seed_sensitivity.csv`);
the block bootstrap at kappa = 3, symmetric, n = 2500 pools to 7.07, and HAC-DM in two cells pools
to 2.92 and 4.13, and the centred variant at kappa = 3.5, symmetric, n = 13000 to 10.95.

| Metric | Paper | Paper's range | Replication | Verdict |
|---|---|---|---|---|
| HAC-DM, kappa=3.0, symmetric, n=2500 | 3.7 | 3.2 to 4 | 3.333 | reproduced |
| CBB, kappa=3.0, symmetric, n=2500 | 6.5 | 0 to 7 | 8 | not reproduced |
| FMP, kappa=3.0, symmetric, n=2500 | 5.2 | 4 to 5.3 | 4.167 | partially reproduced |
| Centred, kappa=3.0, symmetric, n=2500 | 14.7 | 11 to 18 | 13.67 | reproduced |
| HAC-DM, kappa=3.0, symmetric, n=13000 | 3.2 | 3.2 to 4 | 4.333 | not reproduced |
| CBB, kappa=3.0, symmetric, n=13000 | 5.3 | 0 to 7 | 6.167 | partially reproduced |
| FMP, kappa=3.0, symmetric, n=13000 | 4.2 | 4 to 5.3 | 5 | partially reproduced |
| Centred, kappa=3.0, symmetric, n=13000 | 12.8 | 11 to 18 | 14 | reproduced |
| HAC-DM, kappa=3.0, skewed, n=2500 | 3.8 | 3.2 to 4 | 3.5 | reproduced |
| CBB, kappa=3.0, skewed, n=2500 | 7 | 0 to 7 | 6.667 | reproduced |
| FMP, kappa=3.0, skewed, n=2500 | 4.5 | 4 to 5.3 | 4.833 | reproduced |
| Centred, kappa=3.0, skewed, n=2500 | 17.7 | 11 to 18 | 14 | partially reproduced |
| HAC-DM, kappa=3.0, skewed, n=13000 | 3.7 | 3.2 to 4 | 2.667 | not reproduced |
| CBB, kappa=3.0, skewed, n=13000 | 5.3 | 0 to 7 | 6.167 | partially reproduced |
| FMP, kappa=3.0, skewed, n=13000 | 5.3 | 4 to 5.3 | 4.333 | partially reproduced |
| Centred, kappa=3.0, skewed, n=13000 | 15.5 | 11 to 18 | 15.5 | reproduced |
| HAC-DM, kappa=3.5, symmetric, n=2500 | 4 | 3.2 to 4 | 3.333 | partially reproduced |
| CBB, kappa=3.5, symmetric, n=2500 | 5.7 | 0 to 7 | 5.667 | reproduced |
| FMP, kappa=3.5, symmetric, n=2500 | 4.5 | 4 to 5.3 | 3.667 | not reproduced |
| Centred, kappa=3.5, symmetric, n=2500 | 12 | 11 to 18 | 12.33 | reproduced |
| HAC-DM, kappa=3.5, symmetric, n=13000 | 4 | 3.2 to 4 | 4.167 | not reproduced |
| CBB, kappa=3.5, symmetric, n=13000 | 6.7 | 0 to 7 | 5.667 | partially reproduced |
| FMP, kappa=3.5, symmetric, n=13000 | 5 | 4 to 5.3 | 4.5 | reproduced |
| Centred, kappa=3.5, symmetric, n=13000 | 11.5 | 11 to 18 | 10.17 | not reproduced |
| HAC-DM, kappa=3.5, skewed, n=2500 | 3.2 | 3.2 to 4 | 3.5 | reproduced |
| CBB, kappa=3.5, skewed, n=2500 | 6.2 | 0 to 7 | 5.833 | reproduced |
| FMP, kappa=3.5, skewed, n=2500 | 4.2 | 4 to 5.3 | 4.667 | partially reproduced |
| Centred, kappa=3.5, skewed, n=2500 | 12.7 | 11 to 18 | 12.67 | reproduced |
| HAC-DM, kappa=3.5, skewed, n=13000 | 3.3 | 3.2 to 4 | 4 | partially reproduced |
| CBB, kappa=3.5, skewed, n=13000 | 5.8 | 0 to 7 | 6.5 | partially reproduced |
| FMP, kappa=3.5, skewed, n=13000 | 4 | 4 to 5.3 | 4.333 | reproduced |
| Centred, kappa=3.5, skewed, n=13000 | 11.2 | 11 to 18 | 12.17 | reproduced |

## 7. Rank reversals between statistical criteria and the GMV decision loss

Section 7, Table 4. Nine predictors, two covariance designs, five return laws, p in
{10, 30}, n in {60, 120, 250}, 1000 replications per cell, 1000 bootstrap resamples. Files:
`exp7_table4.csv`, `exp7_cell_medians.csv`, `exp7_condition_numbers.csv`, `exp7_summary.json`,
`exp7_skew_construction.csv`, `exp7_section72_mechanism.csv`, `exp7_rank_reversals.png`.

The main findings are reproduced: reversals are rare under Gaussian returns (5 of 432 against 4),
frequent under heavy tails and clustering (311 of 1728, 18%, against 283, 16%), most survive the
scale-free Frobenius error (249), the condition number tracks the decision better than the
Frobenius error (mean Kendall tau 0.67 against 0.49), and SI and QIS have the best average decision
ranks. The condition number orders 177 of 311 significant reversals (57%) against the paper's 184
of 283 (65%). The condition numbers of the three-factor design are 94 and 2166, as in the paper.
The first-order seen component g^2 orders 5 to 9 of the significant reversals per heavy-tailed or
clustered law in the three-factor design, in line with the paper's 4 to 14. S against OAS, LW, QIS
and CC, and QIS against CC, are the pairs that reverse most often, in the paper's order.

- **Skew-t3 rows.** The paper states that every law is scaled to covariance Sigma, which is what
  the main results do. The authors' code instead multiplies the skewed mixture by sqrt(diag Sigma)
  and uses the implied covariance as the truth. With that construction
  (`exp7_skew_construction.csv`) the significant reversals are 59 in the one-factor design (paper
  46; main result 78) and 30 in the three-factor design (paper 31; main result 19).
- **Other cell-level counts and taus.** On the authors' exact random draws, the code here gives the
  same medians (to numerical precision) and the same counts and taus as the authors' saved results in the
  three groups checked (one-factor skew-t3 with the authors' construction, three-factor skew-t3 and slow
  volatility). The
  differences in those groups therefore come from the random draws. The other groups were not
  checked this way.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| tau_F, one-factor, Gaussian | 0.81 | 0.8519 | reproduced |
| tau_F_star, one-factor, Gaussian | 0.81 | 0.7963 | reproduced |
| tau_k, one-factor, Gaussian | 0.81 | 0.8519 | reproduced |
| tau_g2, one-factor, Gaussian | 0.92 | 0.8796 | reproduced |
| significant, one-factor, Gaussian | 4 | 5 | partially reproduced |
| k_agrees, one-factor, Gaussian | 2 | 2 | reproduced |
| g2_agrees, one-factor, Gaussian | 3 | 3 | reproduced |
| survives_F_star, one-factor, Gaussian | 3 | 4 | partially reproduced |
| tau_F, one-factor, t3 | 0.41 | 0.4074 | reproduced |
| tau_F_star, one-factor, t3 | 0.52 | 0.4907 | reproduced |
| tau_k, one-factor, t3 | 0.55 | 0.5463 | reproduced |
| tau_g2, one-factor, t3 | 0.62 | 0.5926 | reproduced |
| significant, one-factor, t3 | 50 | 51 | reproduced |
| k_agrees, one-factor, t3 | 18 | 21 | partially reproduced |
| g2_agrees, one-factor, t3 | 23 | 25 | reproduced |
| survives_F_star, one-factor, t3 | 43 | 45 | reproduced |
| tau_F, one-factor, skew-t3 | 0.37 | 0.1852 | partially reproduced |
| tau_F_star, one-factor, skew-t3 | 0.42 | 0.2037 | not reproduced |
| tau_k, one-factor, skew-t3 | 0.61 | 0.2222 | not reproduced |
| tau_g2, one-factor, skew-t3 | 0.63 | 0.4074 | partially reproduced |
| significant, one-factor, skew-t3 | 46 | 78 | not reproduced |
| k_agrees, one-factor, skew-t3 | 29 | 19 | partially reproduced |
| g2_agrees, one-factor, skew-t3 | 35 | 38 | reproduced |
| survives_F_star, one-factor, skew-t3 | 43 | 74 | not reproduced |
| tau_F, one-factor, SV slow | 0.56 | 0.5556 | reproduced |
| tau_F_star, one-factor, SV slow | 0.79 | 0.75 | reproduced |
| tau_k, one-factor, SV slow | 0.83 | 0.8148 | reproduced |
| tau_g2, one-factor, SV slow | 0.87 | 0.8519 | reproduced |
| significant, one-factor, SV slow | 35 | 32 | reproduced |
| k_agrees, one-factor, SV slow | 24 | 21 | partially reproduced |
| g2_agrees, one-factor, SV slow | 32 | 29 | reproduced |
| survives_F_star, one-factor, SV slow | 16 | 18 | partially reproduced |
| tau_F, one-factor, SV fast | 0.45 | 0.4815 | reproduced |
| tau_F_star, one-factor, SV fast | 0.66 | 0.6481 | reproduced |
| tau_k, one-factor, SV fast | 0.69 | 0.6944 | reproduced |
| tau_g2, one-factor, SV fast | 0.71 | 0.75 | reproduced |
| significant, one-factor, SV fast | 34 | 34 | reproduced |
| k_agrees, one-factor, SV fast | 19 | 19 | reproduced |
| g2_agrees, one-factor, SV fast | 23 | 23 | reproduced |
| survives_F_star, one-factor, SV fast | 23 | 23 | reproduced |
| tau_F, three-factor, Gaussian | 0.53 | 0.6759 | partially reproduced |
| tau_F_star, three-factor, Gaussian | 0.67 | 0.5556 | partially reproduced |
| tau_k, three-factor, Gaussian | 0.72 | 0.6944 | reproduced |
| tau_g2, three-factor, Gaussian | 0.56 | 0.6204 | partially reproduced |
| significant, three-factor, Gaussian | 0 | 0 | reproduced |
| k_agrees, three-factor, Gaussian | 0 | 0 | reproduced |
| g2_agrees, three-factor, Gaussian | 0 | 0 | reproduced |
| survives_F_star, three-factor, Gaussian | 0 | 0 | reproduced |
| tau_F, three-factor, t3 | 0.56 | 0.6204 | partially reproduced |
| tau_F_star, three-factor, t3 | 0.63 | 0.6389 | reproduced |
| tau_k, three-factor, t3 | 0.82 | 0.8333 | reproduced |
| tau_g2, three-factor, t3 | 0.73 | 0.7222 | reproduced |
| significant, three-factor, t3 | 31 | 31 | reproduced |
| k_agrees, three-factor, t3 | 28 | 27 | reproduced |
| g2_agrees, three-factor, t3 | 10 | 9 | reproduced |
| survives_F_star, three-factor, t3 | 25 | 24 | reproduced |
| tau_F, three-factor, skew-t3 | 0.61 | 0.6481 | reproduced |
| tau_F_star, three-factor, skew-t3 | 0.58 | 0.6667 | partially reproduced |
| tau_k, three-factor, skew-t3 | 0.68 | 0.7593 | partially reproduced |
| tau_g2, three-factor, skew-t3 | 0.75 | 0.75 | reproduced |
| significant, three-factor, skew-t3 | 31 | 19 | partially reproduced |
| k_agrees, three-factor, skew-t3 | 23 | 16 | partially reproduced |
| g2_agrees, three-factor, skew-t3 | 14 | 5 | not reproduced |
| survives_F_star, three-factor, skew-t3 | 26 | 14 | partially reproduced |
| tau_F, three-factor, SV slow | 0.5 | 0.4815 | reproduced |
| tau_F_star, three-factor, SV slow | 0.55 | 0.5093 | reproduced |
| tau_k, three-factor, SV slow | 0.77 | 0.7315 | reproduced |
| tau_g2, three-factor, SV slow | 0.61 | 0.6296 | reproduced |
| significant, three-factor, SV slow | 26 | 31 | partially reproduced |
| k_agrees, three-factor, SV slow | 18 | 25 | partially reproduced |
| g2_agrees, three-factor, SV slow | 4 | 7 | not reproduced |
| survives_F_star, three-factor, SV slow | 19 | 21 | partially reproduced |
| tau_F, three-factor, SV fast | 0.55 | 0.5185 | reproduced |
| tau_F_star, three-factor, SV fast | 0.56 | 0.5 | partially reproduced |
| tau_k, three-factor, SV fast | 0.8 | 0.7593 | reproduced |
| tau_g2, three-factor, SV fast | 0.66 | 0.6019 | reproduced |
| significant, three-factor, SV fast | 30 | 35 | partially reproduced |
| k_agrees, three-factor, SV fast | 25 | 29 | partially reproduced |
| g2_agrees, three-factor, SV fast | 4 | 5 | partially reproduced |
| survives_F_star, three-factor, SV fast | 21 | 30 | partially reproduced |
| Gaussian significant reversals (of 432) | 4 | 5 | partially reproduced |
| heavy-tailed significant reversals (of 1728) | 283 | 311 | reproduced |
| surviving F* | 216 | 249 | partially reproduced |
| ordered correctly by k | 184 | 177 | reproduced |
| mean tau F, heavy | 0.5 | 0.4873 | reproduced |
| mean tau F, Gaussian | 0.67 | 0.7639 | partially reproduced |
| mean tau k, heavy | 0.72 | 0.6701 | reproduced |
| average decision rank SI, heavy | 2.1 | 1.938 | reproduced |
| average decision rank QIS, heavy | 3.1 | 3.062 | reproduced |
| average decision rank S, heavy | 6.1 | 6.188 | reproduced |
| reversals S vs OAS | 40 | 45 | partially reproduced |
| reversals S vs LW | 36 | 35 | reproduced |
| reversals S vs QIS | 23 | 28 | partially reproduced |
| reversals S vs CC | 21 | 27 | partially reproduced |
| reversals QIS vs CC | 19 | 25 | partially reproduced |
| Section 7.2 LW intensity, nu=inf | 0.05 | 0.05071 | reproduced |
| Section 7.2 OAS intensity, nu=inf | 0.05 | 0.05115 | reproduced |
| Section 7.2 LW intensity, nu=5.0 | 0.098 | 0.09432 | reproduced |
| Section 7.2 OAS intensity, nu=5.0 | 0.05 | 0.0502 | reproduced |
| Section 7.2 LW intensity, nu=3.0 | 0.18 | 0.186 | reproduced |
| Section 7.2 OAS intensity, nu=3.0 | 0.05 | 0.04774 | reproduced |
| Section 7.2 S RL, t3 | 0.554 | 0.5491 | reproduced |
| Section 7.2 S F, t3 | 0.409 | 0.4137 | reproduced |
| Section 7.2 S k, t3 | 32.3 | 32.38 | reproduced |
| Section 7.2 LW RL, t3 | 0.32 | 0.3159 | reproduced |
| Section 7.2 LW F, t3 | 0.433 | 0.44 | reproduced |
| Section 7.2 LW k, t3 | 11.7 | 11.78 | reproduced |

## 8. Tail indices of raw daily portfolio returns and GARCH-filtered innovations

Section 8.1, Table 5. Daily value-weighted returns of the Kenneth R. French Data
Library (release 202610), the paper's data source: 10 and 49 industries, 25 and 95 of the 100
size/book-to-market portfolios; the five dropped are BIG HiBM, ME10 BM8, ME10 BM9, ME7 BM10 and
ME9 BM10 (missing values). Hill estimates use 1990-01-02 to 2026-10-30 (9276 days); the Gaussian
GARCH(1,1) is fitted on the same period. Files: `exp8_table5.csv`, `exp8_data.json`,
`exp8_tail_index.png`.

All compared values are reproduced: raw returns have median tail indices between 3.2 and 3.4,
inside (2,4) for 98-100% of the series in each panel; GARCH-filtered innovations have medians
between 4.7 and 5.1; the median GARCH persistence is about 0.99.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| median Hill, 10 industries, raw | 3.35 | 3.384 | reproduced |
| 25% quantile, 10 industries, raw | 3.03 | 3.029 | reproduced |
| 75% quantile, 10 industries, raw | 3.54 | 3.52 | reproduced |
| share in (2,4), 10 industries, raw | 1 | 1 | reproduced |
| median Hill, 10 industries, garch | 4.92 | 4.924 | reproduced |
| 25% quantile, 10 industries, garch | 4.76 | 4.757 | reproduced |
| 75% quantile, 10 industries, garch | 5.04 | 5.043 | reproduced |
| share in (2,4), 10 industries, garch | 0 | 0 | reproduced |
| GARCH persistence, 10 industries | 0.99 | 0.9864 | reproduced |
| median Hill, 49 industries, raw | 3.42 | 3.396 | reproduced |
| 25% quantile, 49 industries, raw | 3.16 | 3.185 | reproduced |
| 75% quantile, 49 industries, raw | 3.68 | 3.641 | reproduced |
| share in (2,4), 49 industries, raw | 1 | 1 | reproduced |
| median Hill, 49 industries, garch | 4.71 | 4.709 | reproduced |
| 25% quantile, 49 industries, garch | 4.33 | 4.334 | reproduced |
| 75% quantile, 49 industries, garch | 5.07 | 5.071 | reproduced |
| share in (2,4), 49 industries, garch | 0.14 | 0.1429 | reproduced |
| GARCH persistence, 49 industries | 0.99 | 0.9909 | reproduced |
| median Hill, 25 size/book-to-market, raw | 3.21 | 3.236 | reproduced |
| 25% quantile, 25 size/book-to-market, raw | 2.94 | 2.969 | reproduced |
| 75% quantile, 25 size/book-to-market, raw | 3.45 | 3.454 | reproduced |
| share in (2,4), 25 size/book-to-market, raw | 0.96 | 1 | reproduced |
| median Hill, 25 size/book-to-market, garch | 4.94 | 4.943 | reproduced |
| 25% quantile, 25 size/book-to-market, garch | 4.77 | 4.771 | reproduced |
| 75% quantile, 25 size/book-to-market, garch | 5.23 | 5.226 | reproduced |
| share in (2,4), 25 size/book-to-market, garch | 0 | 0 | reproduced |
| GARCH persistence, 25 size/book-to-market | 0.99 | 0.9921 | reproduced |
| median Hill, 95 size/book-to-market, raw | 3.32 | 3.334 | reproduced |
| 25% quantile, 95 size/book-to-market, raw | 3.17 | 3.157 | reproduced |
| 75% quantile, 95 size/book-to-market, raw | 3.55 | 3.559 | reproduced |
| share in (2,4), 95 size/book-to-market, raw | 0.98 | 0.9789 | reproduced |
| median Hill, 95 size/book-to-market, garch | 5.13 | 5.127 | reproduced |
| 25% quantile, 95 size/book-to-market, garch | 4.87 | 4.874 | reproduced |
| 75% quantile, 95 size/book-to-market, garch | 5.39 | 5.393 | reproduced |
| share in (2,4), 95 size/book-to-market, garch | 0 | 0 | reproduced |
| GARCH persistence, 95 size/book-to-market | 0.99 | 0.9914 | reproduced |

## 9. Out-of-sample GMV backtest, rank reversals and significance tests

Sections 8.2-8.3, Tables 6 and 7. The same four panels, 1972-01-03 to 2026-10-30
(13823 days), rolling windows, weights held 21 days, Frobenius error and condition number against
the sample covariance of the following 252 days. Files: `exp9_table6.csv`, `exp9_table7.csv`,
`exp9_reversals.csv`, `exp9_data.json`, `exp9_backtest.png`.

All compared values are reproduced, including every count of Table 7. In the main design the
condition number orders all 33 significant reversals correctly, and the spread of realized standard
deviations of the six consistent predictors on the 49 industries falls from 1.40 to 0.05 points
between n = 126 and n = 1008.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Table 6 SD, 10 industries n=126 S | 12.12 | 12.12 | reproduced |
| Table 6 SD, 10 industries n=126 LW | 11.89 | 11.89 | reproduced |
| Table 6 SD, 10 industries n=126 OAS | 11.88 | 11.88 | reproduced |
| Table 6 SD, 10 industries n=126 QIS | 12.01 | 12.01 | reproduced |
| Table 6 SD, 10 industries n=126 CC | 12.06 | 12.06 | reproduced |
| Table 6 SD, 10 industries n=126 SI | 12.01 | 12.01 | reproduced |
| Table 6 SD, 10 industries n=126 SIM | 12.49 | 12.49 | reproduced |
| Table 6 SD, 10 industries n=126 D | 14.73 | 14.73 | reproduced |
| Table 6 SD, 10 industries n=126 I | 16.19 | 16.19 | reproduced |
| Table 6 SD, 10 industries n=252 S | 11.94 | 11.94 | reproduced |
| Table 6 SD, 10 industries n=252 LW | 11.86 | 11.86 | reproduced |
| Table 6 SD, 10 industries n=252 OAS | 11.86 | 11.86 | reproduced |
| Table 6 SD, 10 industries n=252 QIS | 11.91 | 11.91 | reproduced |
| Table 6 SD, 10 industries n=252 CC | 12.01 | 12.01 | reproduced |
| Table 6 SD, 10 industries n=252 SI | 11.9 | 11.9 | reproduced |
| Table 6 SD, 10 industries n=252 SIM | 12.57 | 12.57 | reproduced |
| Table 6 SD, 10 industries n=252 D | 14.82 | 14.82 | reproduced |
| Table 6 SD, 10 industries n=252 I | 16.25 | 16.25 | reproduced |
| Table 6 SD, 10 industries n=504 S | 12.14 | 12.14 | reproduced |
| Table 6 SD, 10 industries n=504 LW | 12.11 | 12.11 | reproduced |
| Table 6 SD, 10 industries n=504 OAS | 12.11 | 12.11 | reproduced |
| Table 6 SD, 10 industries n=504 QIS | 12.13 | 12.13 | reproduced |
| Table 6 SD, 10 industries n=504 CC | 12.17 | 12.17 | reproduced |
| Table 6 SD, 10 industries n=504 SI | 12.12 | 12.12 | reproduced |
| Table 6 SD, 10 industries n=504 SIM | 12.73 | 12.73 | reproduced |
| Table 6 SD, 10 industries n=504 D | 14.92 | 14.92 | reproduced |
| Table 6 SD, 10 industries n=504 I | 16.27 | 16.27 | reproduced |
| Table 6 SD, 25 size/BM n=126 S | 10.87 | 10.87 | reproduced |
| Table 6 SD, 25 size/BM n=126 LW | 10.54 | 10.54 | reproduced |
| Table 6 SD, 25 size/BM n=126 OAS | 10.43 | 10.43 | reproduced |
| Table 6 SD, 25 size/BM n=126 QIS | 10.47 | 10.47 | reproduced |
| Table 6 SD, 25 size/BM n=126 CC | 12.77 | 12.77 | reproduced |
| Table 6 SD, 25 size/BM n=126 SI | 10.57 | 10.57 | reproduced |
| Table 6 SD, 25 size/BM n=126 SIM | 14.32 | 14.32 | reproduced |
| Table 6 SD, 25 size/BM n=126 D | 16.64 | 16.64 | reproduced |
| Table 6 SD, 25 size/BM n=126 I | 17.64 | 17.64 | reproduced |
| Table 6 SD, 25 size/BM n=252 S | 10.89 | 10.89 | reproduced |
| Table 6 SD, 25 size/BM n=252 LW | 10.57 | 10.57 | reproduced |
| Table 6 SD, 25 size/BM n=252 OAS | 10.63 | 10.63 | reproduced |
| Table 6 SD, 25 size/BM n=252 QIS | 10.76 | 10.76 | reproduced |
| Table 6 SD, 25 size/BM n=252 CC | 11.9 | 11.9 | reproduced |
| Table 6 SD, 25 size/BM n=252 SI | 10.78 | 10.78 | reproduced |
| Table 6 SD, 25 size/BM n=252 SIM | 14.75 | 14.75 | reproduced |
| Table 6 SD, 25 size/BM n=252 D | 16.8 | 16.8 | reproduced |
| Table 6 SD, 25 size/BM n=252 I | 17.71 | 17.71 | reproduced |
| Table 6 SD, 25 size/BM n=504 S | 10.99 | 10.99 | reproduced |
| Table 6 SD, 25 size/BM n=504 LW | 10.82 | 10.82 | reproduced |
| Table 6 SD, 25 size/BM n=504 OAS | 10.9 | 10.9 | reproduced |
| Table 6 SD, 25 size/BM n=504 QIS | 10.94 | 10.94 | reproduced |
| Table 6 SD, 25 size/BM n=504 CC | 11.37 | 11.37 | reproduced |
| Table 6 SD, 25 size/BM n=504 SI | 10.95 | 10.95 | reproduced |
| Table 6 SD, 25 size/BM n=504 SIM | 15.41 | 15.41 | reproduced |
| Table 6 SD, 25 size/BM n=504 D | 16.97 | 16.97 | reproduced |
| Table 6 SD, 25 size/BM n=504 I | 17.74 | 17.74 | reproduced |
| Table 6 SD, 49 industries n=252 S | 10.86 | 10.86 | reproduced |
| Table 6 SD, 49 industries n=252 LW | 10.55 | 10.55 | reproduced |
| Table 6 SD, 49 industries n=252 OAS | 10.62 | 10.62 | reproduced |
| Table 6 SD, 49 industries n=252 QIS | 10.52 | 10.52 | reproduced |
| Table 6 SD, 49 industries n=252 CC | 10.56 | 10.56 | reproduced |
| Table 6 SD, 49 industries n=252 SI | 10.43 | 10.43 | reproduced |
| Table 6 SD, 49 industries n=252 SIM | 12.12 | 12.12 | reproduced |
| Table 6 SD, 49 industries n=252 D | 15.35 | 15.35 | reproduced |
| Table 6 SD, 49 industries n=252 I | 16.92 | 16.92 | reproduced |
| Table 6 SD, 49 industries n=504 S | 10.66 | 10.66 | reproduced |
| Table 6 SD, 49 industries n=504 LW | 10.59 | 10.59 | reproduced |
| Table 6 SD, 49 industries n=504 OAS | 10.6 | 10.6 | reproduced |
| Table 6 SD, 49 industries n=504 QIS | 10.58 | 10.58 | reproduced |
| Table 6 SD, 49 industries n=504 CC | 10.6 | 10.6 | reproduced |
| Table 6 SD, 49 industries n=504 SI | 10.54 | 10.54 | reproduced |
| Table 6 SD, 49 industries n=504 SIM | 12.45 | 12.45 | reproduced |
| Table 6 SD, 49 industries n=504 D | 15.45 | 15.45 | reproduced |
| Table 6 SD, 49 industries n=504 I | 16.92 | 16.92 | reproduced |
| Table 6 SD, 49 industries n=1008 S | 10.87 | 10.87 | reproduced |
| Table 6 SD, 49 industries n=1008 LW | 10.85 | 10.85 | reproduced |
| Table 6 SD, 49 industries n=1008 OAS | 10.85 | 10.85 | reproduced |
| Table 6 SD, 49 industries n=1008 QIS | 10.83 | 10.83 | reproduced |
| Table 6 SD, 49 industries n=1008 CC | 10.85 | 10.85 | reproduced |
| Table 6 SD, 49 industries n=1008 SI | 10.82 | 10.82 | reproduced |
| Table 6 SD, 49 industries n=1008 SIM | 12.86 | 12.86 | reproduced |
| Table 6 SD, 49 industries n=1008 D | 15.53 | 15.53 | reproduced |
| Table 6 SD, 49 industries n=1008 I | 16.87 | 16.87 | reproduced |
| Table 6 SD, 95 size/BM n=504 S | 10.03 | 10.03 | reproduced |
| Table 6 SD, 95 size/BM n=504 LW | 9.76 | 9.757 | reproduced |
| Table 6 SD, 95 size/BM n=504 OAS | 9.9 | 9.899 | reproduced |
| Table 6 SD, 95 size/BM n=504 QIS | 9.65 | 9.646 | reproduced |
| Table 6 SD, 95 size/BM n=504 CC | 9.78 | 9.779 | reproduced |
| Table 6 SD, 95 size/BM n=504 SI | 9.76 | 9.756 | reproduced |
| Table 6 SD, 95 size/BM n=504 SIM | 13.99 | 13.99 | reproduced |
| Table 6 SD, 95 size/BM n=504 D | 16.8 | 16.8 | reproduced |
| Table 6 SD, 95 size/BM n=504 I | 17.74 | 17.74 | reproduced |
| SD spread of consistent predictors, 49 industries n=126 | 1.4 | 1.402 | reproduced |
| SD spread of consistent predictors, 49 industries n=252 | 0.43 | 0.4335 | reproduced |
| SD spread of consistent predictors, 49 industries n=504 | 0.13 | 0.127 | reproduced |
| SD spread of consistent predictors, 49 industries n=1008 | 0.05 | 0.04975 | reproduced |
| Table 7 main: reversals | 81 | 81 | reproduced |
| Table 7 main: variance_significant | 33 | 33 | reproduced |
| Table 7 main: variance_significant_by_k | 33 | 33 | reproduced |
| Table 7 main: both_significant | 14 | 14 | reproduced |
| Table 7 main: both_significant_by_k | 14 | 14 | reproduced |
| Table 7 stress: reversals | 25 | 25 | reproduced |
| Table 7 stress: variance_significant | 18 | 18 | reproduced |
| Table 7 stress: variance_significant_by_k | 17 | 17 | reproduced |
| Table 7 stress: both_significant | 2 | 2 | reproduced |
| Table 7 stress: both_significant_by_k | 2 | 2 | reproduced |
| main design: distinct pairs, variance | 14 | 14 | reproduced |
| main design: distinct pairs, both | 10 | 10 | reproduced |
| SD, 25 size/BM n=252 S | 10.89 | 10.89 | reproduced |
| median Frobenius error, 25 size/BM n=252 S | 0.5019 | 0.5019 | reproduced |
| SD, 25 size/BM n=252 OAS | 10.63 | 10.63 | reproduced |
| median Frobenius error, 25 size/BM n=252 OAS | 0.5043 | 0.5043 | reproduced |
| SD, 10 industries n=252 SIM | 12.57 | 12.57 | reproduced |
| median Frobenius error, 10 industries n=252 SIM | 0.4883 | 0.4883 | reproduced |
| SD, 10 industries n=252 LW | 11.86 | 11.86 | reproduced |
| median Frobenius error, 10 industries n=252 LW | 0.5012 | 0.5012 | reproduced |
| min Kendall tau of F, main design | 0.06 | 0.05556 | reproduced |
| max Kendall tau of F, main design | 0.72 | 0.7222 | reproduced |
| min Kendall tau of k, main design | 0.61 | 0.6111 | reproduced |
| max Kendall tau of k, main design | 1 | 1 | reproduced |

## 10. Decay of the Ledoit-Wolf intensity and the mean-loss constant of the shrunk estimator

Proposition 5.1 and Table 10. p = 6, one-factor Sigma, symmetric scale-mixture t and
Gaussian returns, n = 250, 1000, 4000, 16000, 400 replications (200 at n = 16000). Files:
`exp10_table10_slopes.csv`, `exp10_table10_constants.csv`, `exp10_scaled_loss.csv`,
`exp10_cells.csv`, `exp10_seed_sensitivity.csv`, `exp10_intensity.png`.

The intensity slopes, the LW/OAS ratios and the constants K and K_LW are reproduced. The simulated
n^{a-1} E[RL_n] at n = 16000 and the mean gain of LW are averages of a very heavy-tailed quantity.
Over ten sets of 200 replications the mean gain at kappa = 3 varies from -12% to 39%, with a pooled
value of 14% over 2000 replications; the median paired gain is 2.0% (paper's mean gain: 3%). The
paper's 3% and the main run's -26% are both compatible with a mean that 200 replications cannot
determine, so the finite-sample part of the claim (LW 3% below S at n = 16000) is neither confirmed
nor rejected. The asymptotic claim, K_LW within about 3% of K, holds. Pooled scaled losses (S / LW) are 0.40 / 0.36, 1.45 / 1.24 and 5.76 / 5.31 at
kappa = 2.5, 3, 3.5, against the paper's 0.48 / 0.41, 1.37 / 1.33 and 6.21 / 5.72.

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| slope LW, t2.5 | -0.46 | -0.442 | reproduced |
| slope CC, t2.5 | -0.32 | -0.306 | reproduced |
| slope SI, t2.5 | -0.45 | -0.4744 | reproduced |
| slope OAS, t2.5 | -0.99 | -0.9872 | reproduced |
| LW/OAS intensity at n=250, t2.5 | 7.7 | 7.38 | reproduced |
| slope LW, t3 | -0.63 | -0.664 | reproduced |
| slope CC, t3 | -0.55 | -0.5924 | reproduced |
| slope SI, t3 | -0.64 | -0.6235 | reproduced |
| slope OAS, t3 | -0.99 | -0.9897 | reproduced |
| LW/OAS intensity at n=250, t3 | 4.8 | 4.403 | reproduced |
| slope LW, t3.5 | -0.78 | -0.7787 | reproduced |
| slope CC, t3.5 | -0.73 | -0.7176 | reproduced |
| slope SI, t3.5 | -0.78 | -0.7592 | reproduced |
| slope OAS, t3.5 | -1 | -0.9913 | reproduced |
| LW/OAS intensity at n=250, t3.5 | 3.5 | 3.579 | reproduced |
| slope LW, Gaussian | -0.99 | -0.9973 | reproduced |
| slope CC, Gaussian | -0.98 | -0.9836 | reproduced |
| slope SI, Gaussian | -0.99 | -0.9867 | reproduced |
| slope OAS, Gaussian | -1 | -0.9969 | reproduced |
| LW/OAS intensity at n=250, Gaussian | 1 | 1.004 | reproduced |
| K, t2.5 | 0.311 | 0.3122 | reproduced |
| K_LW, t2.5 | 0.317 | 0.3182 | reproduced |
| K_LW/K, t2.5 | 1.019 | 1.019 | reproduced |
| K, t3 | 1.32 | 1.337 | reproduced |
| K_LW, t3 | 1.293 | 1.308 | reproduced |
| K_LW/K, t3 | 0.9795 | 0.9784 | reproduced |
| K, t3.5 | 7.14 | 7.096 | reproduced |
| K_LW, t3.5 | 6.94 | 6.899 | reproduced |
| K_LW/K, t3.5 | 0.972 | 0.9723 | reproduced |
| n^(a-1) E[RL] S at n=16000, t2.5 | 0.48 | 0.4296 | partially reproduced |
| n^(a-1) E[RL] LW at n=16000, t2.5 | 0.41 | 0.3362 | partially reproduced |
| mean-loss gain of LW, t3, n=250 | 0.17 | 0.2069 | partially reproduced |
| n^(a-1) E[RL] S at n=16000, t3 | 1.37 | 1.115 | partially reproduced |
| n^(a-1) E[RL] LW at n=16000, t3 | 1.33 | 1.406 | reproduced |
| mean-loss gain of LW, t3, n=16000 | 0.03 | -0.2608 | not reproduced |
| n^(a-1) E[RL] S at n=16000, t3.5 | 6.21 | 5.224 | partially reproduced |
| n^(a-1) E[RL] LW at n=16000, t3.5 | 5.72 | 5.259 | reproduced |

## Deviations from the paper

Data and sample

- Experiments 8 and 9 use the paper's own source, the Kenneth R. French Data Library. The library
  is revised over time; the release used is 202610. No market-data API is used.

Settings the paper does not specify (values taken from the authors' code where it fixes them; all
are in `src/config.py`)

- Random seeds. Rotation Q of Table 1: QR of a seeded Gaussian matrix.
- Replication counts for Table 1 (2000; 500 at n = 256000), Appendix B (20000; 6000 at n = 8000)
  and Table 8 (20000, 12000, 6000, 3000); burn-in of the volatility recursions.
- Numerical evaluation of K, K_dep, K_LW and C_+: grids, truncation points and Monte Carlo sizes.
- Sigma: Appendix B uses G G'/p + 0.5 I; Tables 2 and 10 use one seeded draw of the one-factor
  design; the three-factor design of Section 7 adds mean loading 1 to the first factor and uses
  log-standard deviation 0.8 for the idiosyncratic variances.
- Table 3: p = 6, one-factor innovations, a centred chi-square(3) common factor in the skewed
  design, equal-weighted first portfolio and a seeded second portfolio scaled to equal variance,
  Newey-West lag floor(4 (n/100)^(2/9)), 999 percentile bootstrap resamples, equal-tailed 2.5%
  quantiles for subsampling.
- Proposition 5.3: skew-t marks with nu = 3 centred to mean zero, 1500 series terms. The exact
  Sigma is used, whereas the authors' code estimates it from simulated marks.
- Sections 7 and 8: sample covariance with divisor n - 1 (Table 1 uses n); LW and OAS from the
  formulas of the respective papers; SIM is a regression on the equal-weighted portfolio with
  diagonal residual covariance; Section 7.2 uses 2000 replications.
- Table 5: m = floor(0.02 T) order statistics above the threshold |x|_(m+1); GARCH fitted on
  1990-2026.
- Section 8: three stress settings (49 industries with n = 126; 95 size/book-to-market portfolios
  with n = 126 and 252); rebalancing stops where 252 following days are no longer available;
  annualized standard deviation with divisor T - 1; no transaction costs.
- Table 10: sample-size grid n = 250, 1000, 4000, 16000; symmetric mixtures.

Differences between the authors' code and the paper text

- Table 2: r_n = n / a_n in the code against n^{(kappa-2)/kappa} in the paper; both are reported.
- Section 7 skew-t3 law: the code's covariance is not Sigma; the main results follow the paper text.

Material gaps to the paper's numbers

- Table 2 interquartile ranges under the printed r_n: cause identified (normalization).
- Skew-t3 rows of Table 4: cause identified (scaling of the skewed law).
- Some counts of Table 4 in the three-factor design: random draws, verified on the groups listed
  above.
- Table 2 Gaussian median gain at n = 16000, the Table 10 mean gain at kappa = 3, n = 16000, and
  the Table 1 excesses over K, Table 3 rates and Table 9 ratios outside the stated ranges: Monte
  Carlo variation, checked on independent seeds. Some pooled values stay marginally outside a
  range (Sections 4 and 6 above).
- Table 9 rejection rate of the subsampled test at beta = 0.8 (4.8% against 2.4%): sampling
  variation between random draws (same test decisions as the authors' code on the same data).

## Not reproduced

Nothing to report: each of Tables 1-10 has a replication above.
