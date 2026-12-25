"""Experiment parameters.

"not specified in the paper" marks a value the paper leaves open; where the
authors' published code (REPO) fixes it, that value is used.
"""

REPO = "https://github.com/xavierfonsecaphd/decision-aware-gmv-heavy-tails"

# ---- common ---------------------------------------------------------------
SEED = 20261214  # base seed of all random streams (not specified in the paper)
N_WORKERS = 4  # worker processes
CHUNK = 100_000  # rows simulated per chunk, bounds memory
NOMINAL_LEVEL = 0.05  # nominal test level (paper Section 6)

# ---- Table 1 (Theorem 3.4) ------------------------------------------------
T1_P = 6  # dimension (Table 1 caption)
T1_KAPPAS = (2.5, 3.0, 3.5)  # tail indices (Table 1)
T1_SKEW_DELTA = 5.0 / 26.0**0.5  # skewness parameter (Table 1 caption)
T1_EIG_RANGE = (1.0, 5.0)  # evenly spaced eigenvalues before unit-diagonal rescaling (Table 1)
T1_ROTATION_SEED = 7  # seed of the QR rotation Q (not specified in the paper; REPO)
T1_NS = (1_000, 4_000, 16_000, 64_000)  # sample sizes (Table 1)
T1_NS_EXTRA = {3.0: (256_000,)}  # additional sample size by kappa (Table 1)
T1_REPS = 2_000  # replications per cell (not specified in the paper; REPO)
T1_REPS_LARGE = 500  # replications at n = 256000 (not specified in the paper; REPO)
T1_K_DRAWS = 1_000_000  # draws of Y for the direction measure in K (not specified; REPO)
T1_CHECK_CELLS = (("symmetric", 3.0, 4_000), ("symmetric", 3.0, 64_000), ("skewed", 3.0, 64_000),
                  ("symmetric", 2.5, 64_000), ("skewed", 2.5, 64_000))  # cells rerun on independent seeds (not in the paper)
T1_CHECK_SETS = 10  # independent sets per checked cell (not in the paper)
T1_K_GRID = 801  # grid points in the direction cosine c (not specified; REPO)

# ---- finite fourth moment benchmark (Corollary B.1) -------------------------
CB_P = 6  # dimension (Appendix B)
CB_NS = (500, 2_000, 8_000)  # sample sizes (Appendix B)
CB_NU = (6.0, float("inf"))  # t degrees of freedom; inf is Gaussian (Appendix B)
CB_REPS = {500: 20_000, 2_000: 20_000, 8_000: 6_000}  # per n (not specified; REPO)
CB_SIGMA_RIDGE = 0.5  # Sigma = G G'/p + ridge I (not specified in the paper; REPO)

# ---- stochastic volatility (Assumption 3, Section 4) ------------------------
SV_P = 6  # dimension (Section 4.1)
SV_KAPPA = 3.0  # tail index, E[A^(kappa/2)] = 1 (Section 4.1)
SV_OMEGA = 0.05  # volatility intercept (Section 4.1)
SV_BETAS = (0.5, 0.8)  # persistence (Section 4.1)
SV_BURN = 3_000  # burn-in steps (not specified in the paper; REPO)
SV_QUAD_NODES = 200  # Gauss-Hermite nodes for E[A^a] (not specified in the paper)

# ---- Section 4.1 effective sample size ------------------------------------
ESS_NS = (250, 1_000, 4_000)  # sample sizes (Section 4.1)
ESS_REPS = 1_500  # paths per cell (Section 4.1)

# ---- Tables 8 and 9 (Conjecture C.1, GARCH feedback) -------------------------
T9_RATIO_CHECK_CELLS = ((0.5, 2_000), (0.5, 8_000), (0.8, 8_000))  # (beta, n) rerun on independent seeds (not in the paper)
T9_RATIO_CHECK_SETS = 10  # independent sets per rerun cell (not in the paper)
KDEP_CLUSTERS = 20_000  # cluster draws per seed (not specified in the paper; REPO)
KDEP_Y_POINTS = 64  # log-spaced grid in y (not specified in the paper; REPO)
KDEP_Y_RANGE = (1e-5, 1e5)  # truncation of y (not specified in the paper; REPO)
KDEP_N_SEEDS = 3  # seeds averaged (Appendix C.9)
KDEP_TRUNC = 1e-12  # cluster terms with Pi_j y below this are dropped (not specified)
KDEP_MAX_LAG = 3_000  # longest cluster sequence (not specified in the paper)
KDEP_GOLDIE_PATHS = 2_000_000  # stationary draws for C_+ (not specified; REPO)
KDEP_GOLDIE_DRAWS = 4_000_000  # draws of A for E[A^a log A] (not specified; REPO)
T8_NS = (500, 2_000, 8_000, 32_000)  # sample sizes (Table 8)
T8_REPS = {500: 20_000, 2_000: 12_000, 8_000: 6_000, 32_000: 3_000}  # (REPO)
T9_REPS = {500: 3_000, 2_000: 2_000, 8_000: 1_000, 32_000: 400}  # (Appendix C.10)
T9_SIZE_N = 13_000  # sample size of the test-size check (Appendix C.10)
T9_SIZE_REPS = 500  # replications of the test-size check (Appendix C.10)
T9_SIZE_CHECK_SETS = 10  # independent sets of T9_SIZE_REPS replications for the test size (not in the paper)
SEED_GARCH_DESIGN = 7  # one-factor R and portfolios under GARCH (not specified in the paper; REPO)
KDEP_GOLDIE_CHAINS = 10_000  # parallel recursions for C_+ (not specified in the paper)
KDEP_GOLDIE_THIN = 20  # steps between retained draws (not specified in the paper)

# ---- Table 2 and Proposition 5.3 ------------------------------------------
T2_P = 6  # dimension (Table 2)
T2_KAPPAS = (2.5, 3.0, 3.5, float("inf"))  # inf is Gaussian (Table 2)
T2_NS = (250, 1_000, 4_000, 16_000)  # sample sizes (Table 2)
T2_REPS = 2_000  # replications (Table 2)
T2_REPS_LARGE = 800  # replications at n = 16000 (Table 2)
T2_SIGMA_SEED = 7  # one-factor Sigma seed (not specified in the paper; REPO)
T2_LIMIT_CHUNK = 250  # draws of R* held in memory at once (computational)
T2_LIMIT_DRAWS = 20_000  # draws of the limit R* (not specified in the paper)
T2_LEPAGE_TERMS = 2_000  # explicit LePage terms (not specified in the paper; REPO)
T2_CHECK_SETS = 10  # independent sets of the Gaussian cell at the largest n (not in the paper)
T2_TAIL_BLOCKS = 40  # Gaussian blocks approximating the series remainder (not specified)
P53_DRAWS = 20_000  # LePage draws (Proposition 5.3)
P53_TERMS = 1_500  # LePage terms (not specified in the paper; REPO)
P53_NU = 3.0  # tail index of the marks' scale mixture (not specified in the paper; REPO)

# ---- one-factor design (Section 7.1) -------------------------------------
OF_LOADING = (0.5, 1.5)  # uniform range of factor loadings (Section 7.1)
OF_IDIO = (0.5, 2.0)  # uniform range of idiosyncratic variances (Section 7.1)

# ---- Table 3 (test size) ---------------------------------------------------
T3_P = 6  # dimension (not specified in the paper; REPO)
T3_BETA = 0.5  # volatility persistence (Section 6)
T3_KAPPAS = (3.0, 3.5)  # tail indices (Table 3)
T3_NS = (2_500, 13_000)  # sample sizes (Table 3)
T3_REPS = 600  # replications per cell (Table 3)
T3_DESIGN_SEED = 5  # factor model of the innovations (not specified in the paper; REPO)
T3_LOADING = (0.5, 1.5)  # uniform range of loadings and specific variances (REPO)
T3_WB_RANGE = (-0.2, 0.6)  # raw weights of the second portfolio (not specified; REPO)
T3_SKEW_DF = 3  # chi-square degrees of freedom of the skewed factor (not specified; REPO)
T3_CHECK_CELLS = ((3.0, "symmetric", 2_500), (3.0, "symmetric", 13_000), (3.0, "skewed", 13_000),
                  (3.5, "symmetric", 2_500), (3.5, "symmetric", 13_000))  # cells rerun on independent seeds (not in the paper)
T3_CHECK_SETS = 10  # independent sets of T3_REPS replications per rerun cell (not in the paper)
BOOT_BLOCK = 21  # circular block length in days (Section 6)
BOOT_REPS = 999  # bootstrap resamples (not specified in the paper; REPO)
SUB_BLOCK_FACTOR = 1.5  # block length floor(factor sqrt(n)) (Section 6)

# ---- Section 7 rank-reversal study (Table 4) -------------------------------
S7_PS = (10, 30)  # dimensions (Section 7.1)
S7_NS = (60, 120, 250)  # sample sizes (Section 7.1)
S7_REPS = 1_000  # replications per cell (Section 7.1)
S7_BOOT = 1_000  # bootstrap resamples (Section 7.1)
S7_T_NU = 3.0  # degrees of freedom of t and skew-t laws (Section 7.1)
S7_THREE_FACTOR_STRENGTH = (2.0, 1.0, 0.5)  # factor strengths (Section 7.1)
S7_THREE_FACTOR_SHIFT = (1.0, 0.0, 0.0)  # mean loadings (not specified in the paper; REPO)
S7_THREE_FACTOR_LOGSD = 0.8  # log sd of idiosyncratic variances (not specified; REPO)
S7_SV_BURN = 2_000  # burn-in (not specified in the paper; REPO)
S7_LAWS = ("gauss", "t3", "skewt3", "sv_slow", "sv_fast")  # return laws (Section 7.1)
S7_SV_BETA_SLOW, S7_SV_BETA_FAST = 0.8, 0.5  # slow and fast mixing (Section 7.1)
S7_SV_KAPPA = 3.0  # tail index of the volatility laws (Section 7.1)
S7_SIGMA_SEED = 100  # covariance seed is this plus p (not specified in the paper; authors' code)
S7_THREE_FACTOR_SEED_OFFSET = 7  # added for the three-factor design (authors' code)
S7_CI_LEVEL = 0.95  # bootstrap percentile interval for median differences (Section 7.1)
S72_P, S72_N, S72_REPS = 30, 120, 2_000  # mechanism check (Section 7.2; reps from REPO)
S72_NUS = (float("inf"), 5.0, 3.0)  # Gaussian, t5, t3 (Section 7.2)
PREDICTORS = ("S", "LW", "OAS", "QIS", "CC", "SI", "SIM", "D", "I")  # Section 7.1

# ---- Table 10 (Proposition 5.1) --------------------------------------------
T10_P = 6  # dimension (Table 10)
T10_KAPPAS = (2.5, 3.0, 3.5, float("inf"))  # inf is Gaussian (Table 10)
T10_NS = (250, 1_000, 4_000, 16_000)  # sample-size grid (not specified in the paper; REPO)
T10_REPS = 400  # replications (Table 10)
T10_REPS_LARGE = 200  # replications at n = 16000 (Table 10)
T10_CHECK_SETS = 10  # independent sets of T10_REPS_LARGE replications per t law (not in the paper)
T10_K_DRAWS = 40_000  # draws of Y for K_LW (not specified in the paper; REPO)
T10_U_POINTS = 90  # log-spaced shock intensities (not specified in the paper; REPO)
T10_U_RANGE = (1e-4, 1e5)  # truncation of the shock intensity (not specified; REPO)

# ---- Kenneth French data (Section 8) -----------------------------------------
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {  # panel name -> archive in the Data Library (Section 8.1)
    "ind10": "10_Industry_Portfolios_daily_CSV.zip",
    "ind49": "49_Industry_Portfolios_daily_CSV.zip",
    "sbm25": "25_Portfolios_5x5_Daily_CSV.zip",
    "sbm100": "100_Portfolios_10x10_Daily_CSV.zip",
}
SAMPLE_START = "1972-01-01"  # Section 8.1
SAMPLE_END = "2026-10-31"  # Section 8.1

# ---- Table 5 (tail indices) --------------------------------------------------
HILL_START = "1990-01-01"  # Hill estimation period (Table 5)
HILL_FRACTION = 0.02  # share of largest absolute returns (Table 5)

# ---- Tables 6 and 7 (backtest) -------------------------------------------------
BT_HOLD = 21  # holding period in days (Section 8.2)
BT_PROXY = 252  # days after rebalancing defining the covariance proxy (Section 8.2)
BT_ANNUALISE = 252  # days per year (Section 8.2)
BT_MAIN = (  # settings with p/n <= 0.2 (Section 8.2)
    ("ind10", 126), ("ind10", 252), ("ind10", 504),
    ("sbm25", 126), ("sbm25", 252), ("sbm25", 504),
    ("ind49", 252), ("ind49", 504), ("ind49", 1008),
    ("sbm100", 504),
)
BT_STRESS = (("ind49", 126), ("sbm100", 126), ("sbm100", 252))  # p/n >= 0.37 (REPO)
BT_CONSISTENT = ("S", "LW", "OAS", "QIS", "CC", "SI")  # consistent predictors (Section 8.3)
