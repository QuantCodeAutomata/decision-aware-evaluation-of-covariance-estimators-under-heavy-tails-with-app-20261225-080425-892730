"""Values reported in the paper, used only to compare against the replication."""

INF = float("inf")

# Table 1: (design, kappa) -> K and n^{a-1} E[RL_n] at increasing n
T1_K = {("symmetric", 2.5): 0.312, ("symmetric", 3.0): 1.331, ("symmetric", 3.5): 7.039,
        ("skewed", 2.5): 0.561, ("skewed", 3.0): 3.552, ("skewed", 3.5): 25.215}
T1_SIM = {
    ("symmetric", 2.5): (0.465, 0.411, 0.371, 0.367),
    ("symmetric", 3.0): (1.373, 1.219, 1.431, 1.377, 1.123),
    ("symmetric", 3.5): (4.984, 5.311, 6.007, 5.721),
    ("skewed", 2.5): (0.714, 0.676, 0.645, 0.630),
    ("skewed", 3.0): (2.834, 3.072, 3.035, 3.109, 3.739),
    ("skewed", 3.5): (11.012, 13.507, 16.792, 18.588),
}

# Corollary B.1 (Appendix B): nu -> n E[RL_n] at n = 500, 2000, 8000
CB_SIM = {6.0: (9.26, 9.61, 9.94), INF: (5.08, 5.04, 4.97)}

# Section 4.1: beta -> E[RL_n] / ((p-1) E[1/n_eff]) at n = 250, 1000, 4000
ESS_RATIO = {0.5: (0.96, 0.92, 0.85), 0.8: (1.01, 1.00, 1.00)}
SV_GAMMA = {0.5: 0.4203, 0.8: 0.1843}

# Table 8: beta -> C_+, Eh, K_dep, (s.d. over seeds), simulated values and their s.e. at n = 32000
T8 = {
    0.5: {"C_plus": 0.12, "Eh": 0.628, "K_dep": 0.692, "K_dep_sd": 0.001,
          "sim": (0.841, 0.769, 0.696, 0.636), "sim_se_last": 0.033},
    0.8: {"C_plus": 1.42, "Eh": 3.185, "K_dep": 0.365, "K_dep_sd": 0.022,
          "sim": (0.507, 0.426, 0.368, 0.360), "sim_se_last": 0.016},
}
# Table 9 (GARCH feedback): beta -> simulated values, s.e. at the last n, ratio range
T9 = {
    0.5: {"sim": (0.77, 0.70, 0.64, 0.59), "sim_se_last": 0.08, "ratio_range": (0.79, 0.84)},
    0.8: {"sim": (0.46, 0.38, 0.34, 0.36), "sim_se_last": 0.05, "ratio_range": (0.88, 0.96)},
}
T9_SIZE = {0.5: {"FMP": 0.058, "CBB": 0.084}, 0.8: {"FMP": 0.024, "CBB": 0.046}}

# Section 3.3: per cent above K at n = 64000 for kappa = 2.5
T1_EXCESS_RANGE = (12.0, 18.0)

# Table 2: kappa -> limit (P(R*>0), median, IQR), then per n = 250, 1000, 4000, 16000
T2 = {
    2.5: {"limit": (0.497, -0.06, 7.9), "iqr": (7.9, 8.3, 8.3, 8.4),
          "p_win": (0.66, 0.60, 0.60, 0.58), "gain": (0.182, 0.041)},
    3.0: {"limit": (0.505, 0.10, 10.1), "iqr": (7.5, 8.7, 9.0, 9.4),
          "p_win": (0.67, 0.62, 0.60, 0.57), "gain": (0.178, 0.017)},
    3.5: {"limit": (0.501, 0.04, 14.1), "iqr": (8.0, 9.9, 11.0, 11.5),
          "p_win": (0.70, 0.63, 0.58, 0.56), "gain": (0.175, 0.012)},
    INF: {"limit": (0.5, None, None), "iqr": (3.5, 3.9, 4.0, 4.0),
          "p_win": (0.65, 0.59, 0.53, 0.55), "gain": (0.065, 0.003)},
}
P53 = {"skewed": 0.468, "gaussian": 0.501, "se": 0.004}

# Table 3: (kappa, design) -> rejection rates (%) at n = 2500, 13000
T3 = {
    (3.0, "symmetric"): {"HAC-DM": (3.7, 3.2), "CBB": (6.5, 5.3), "FMP": (5.2, 4.2), "Centred": (14.7, 12.8)},
    (3.0, "skewed"): {"HAC-DM": (3.8, 3.7), "CBB": (7.0, 5.3), "FMP": (4.5, 5.3), "Centred": (17.7, 15.5)},
    (3.5, "symmetric"): {"HAC-DM": (4.0, 4.0), "CBB": (5.7, 6.7), "FMP": (4.5, 5.0), "Centred": (12.0, 11.5)},
    (3.5, "skewed"): {"HAC-DM": (3.2, 3.3), "CBB": (6.2, 5.8), "FMP": (4.2, 4.0), "Centred": (12.7, 11.2)},
}

# Section 6: ranges of the rejection rates (per cent) across the cells of Table 3
T3_RANGES = {"HAC-DM": (3.2, 4.0), "CBB": (0.0, 7.0), "FMP": (4.0, 5.3), "Centred": (11.0, 18.0)}

# Table 4: (design, law) -> tau_F, tau_F*, tau_k, tau_g2, reversals, by k, by g2, surviving F*
T4 = {
    ("one-factor", "Gaussian"): (0.81, 0.81, 0.81, 0.92, 4, 2, 3, 3),
    ("one-factor", "t3"): (0.41, 0.52, 0.55, 0.62, 50, 18, 23, 43),
    ("one-factor", "skew-t3"): (0.37, 0.42, 0.61, 0.63, 46, 29, 35, 43),
    ("one-factor", "SV slow"): (0.56, 0.79, 0.83, 0.87, 35, 24, 32, 16),
    ("one-factor", "SV fast"): (0.45, 0.66, 0.69, 0.71, 34, 19, 23, 23),
    ("three-factor", "Gaussian"): (0.53, 0.67, 0.72, 0.56, 0, 0, 0, 0),
    ("three-factor", "t3"): (0.56, 0.63, 0.82, 0.73, 31, 28, 10, 25),
    ("three-factor", "skew-t3"): (0.61, 0.58, 0.68, 0.75, 31, 23, 14, 26),
    ("three-factor", "SV slow"): (0.50, 0.55, 0.77, 0.61, 26, 18, 4, 19),
    ("three-factor", "SV fast"): (0.55, 0.56, 0.80, 0.66, 30, 25, 4, 21),
}
T4_TOP_PAIRS = {("S", "OAS"): 40, ("S", "LW"): 36, ("S", "QIS"): 23, ("S", "CC"): 21, ("QIS", "CC"): 19}
T4_AVG_RANK_HEAVY = {"SI": 2.1, "QIS": 3.1, "S": 6.1}
# Section 7.2 mechanism check at p = 30, n = 120
S72_LW_INTENSITY = {INF: 0.050, 5.0: 0.098, 3.0: 0.180}
S72_OAS_INTENSITY = 0.05
S72_T3 = {"S": {"RL": 0.554, "F": 0.409, "k": 32.3}, "LW": {"RL": 0.320, "F": 0.433, "k": 11.7}}

# Table 5: panel -> (median, q25, q75, share in (2,4))
T5_RAW = {"ind10": (3.35, 3.03, 3.54, 1.00), "ind49": (3.42, 3.16, 3.68, 1.00),
          "sbm25": (3.21, 2.94, 3.45, 0.96), "sbm100": (3.32, 3.17, 3.55, 0.98)}
T5_GARCH = {"ind10": (4.92, 4.76, 5.04, 0.00), "ind49": (4.71, 4.33, 5.07, 0.14),
            "sbm25": (4.94, 4.77, 5.23, 0.00), "sbm100": (5.13, 4.87, 5.39, 0.00)}
T5_PERSISTENCE = 0.99

# Table 6: (panel, n) -> annualized SD (%) in the order of config.PREDICTORS
T6 = {
    ("ind10", 126): (12.12, 11.89, 11.88, 12.01, 12.06, 12.01, 12.49, 14.73, 16.19),
    ("ind10", 252): (11.94, 11.86, 11.86, 11.91, 12.01, 11.90, 12.57, 14.82, 16.25),
    ("ind10", 504): (12.14, 12.11, 12.11, 12.13, 12.17, 12.12, 12.73, 14.92, 16.27),
    ("sbm25", 126): (10.87, 10.54, 10.43, 10.47, 12.77, 10.57, 14.32, 16.64, 17.64),
    ("sbm25", 252): (10.89, 10.57, 10.63, 10.76, 11.90, 10.78, 14.75, 16.80, 17.71),
    ("sbm25", 504): (10.99, 10.82, 10.90, 10.94, 11.37, 10.95, 15.41, 16.97, 17.74),
    ("ind49", 252): (10.86, 10.55, 10.62, 10.52, 10.56, 10.43, 12.12, 15.35, 16.92),
    ("ind49", 504): (10.66, 10.59, 10.60, 10.58, 10.60, 10.54, 12.45, 15.45, 16.92),
    ("ind49", 1008): (10.87, 10.85, 10.85, 10.83, 10.85, 10.82, 12.86, 15.53, 16.87),
    ("sbm100", 504): (10.03, 9.76, 9.90, 9.65, 9.78, 9.76, 13.99, 16.80, 17.74),
}
T6_SPREAD_IND49 = {126: 1.40, 252: 0.43, 504: 0.13, 1008: 0.05}
# Table 7: design -> reversals, significant variance gap, by k, both significant, by k
T7 = {"main": (81, 33, 33, 14, 14), "stress": (25, 18, 17, 2, 2)}
T7_PAIRS_MAIN = {"variance": 14, "both": 10}  # distinct predictor pairs
T7_EXAMPLES = {("sbm25", 252): {"S": (10.89, 0.5019), "OAS": (10.63, 0.5043)},
               ("ind10", 252): {"SIM": (12.57, 0.4883), "LW": (11.86, 0.5012)}}
# Kendall correlation with the realized-risk ranking across the main settings
T7_TAU_RANGE = {"F": (0.06, 0.72), "k": (0.61, 1.00)}

# Table 10: kappa -> fitted slopes, theory and median-intensity ratio LW/OAS at n = 250
T10_SLOPES = {
    "LW": {2.5: -0.46, 3.0: -0.63, 3.5: -0.78, INF: -0.99},
    "CC": {2.5: -0.32, 3.0: -0.55, 3.5: -0.73, INF: -0.98},
    "SI": {2.5: -0.45, 3.0: -0.64, 3.5: -0.78, INF: -0.99},
    "OAS": {2.5: -0.99, 3.0: -0.99, 3.5: -1.00, INF: -1.00},
}
T10_RATIO = {2.5: 7.7, 3.0: 4.8, 3.5: 3.5, INF: 1.0}
T10_K = {2.5: (0.311, 0.317), 3.0: (1.320, 1.293), 3.5: (7.14, 6.94)}  # (K, K_LW)
T10_LOSS = {2.5: (0.48, 0.41), 3.0: (1.37, 1.33), 3.5: (6.21, 5.72)}  # n^{a-1}E[RL] at 16000: S, LW
LW_GAIN_KAPPA3 = {250: 0.17, 16_000: 0.03}  # mean-loss reduction of LW vs S (Section 5.1)
