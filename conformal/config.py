"""All simulation settings in one place. Change values here, not inside functions."""

N = 300            # training sample size per replication (split: 150 fit / 150 calibrate)
N_TEST = 2000      # independent test set size
ALPHA = 0.10       # miscoverage level -> 90% intervals
B = 500            # Monte Carlo replications
SEED = 2026

# X regions for local (conditional) coverage
BINS = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]
BIN_LABELS = [f"[{BINS[r]}, {BINS[r+1]})" for r in range(len(BINS) - 1)]

# E2: test-error scale while calibration scale stays at 1
# NOTE: slide 12 of the proposal lists {1, 1.5, 2, 2.5, 3}; keep the two consistent.
SIGMA_TEST_VALUES = [1.0, 1.25, 1.5, 1.75, 2.0]

# Locally weighted split conformal: lower bound for rho_hat, as a fraction of mean |residual|
RHO_FLOOR_FRAC = 0.05

METHOD_ORDER = ["OLS", "Split", "LW-Split"]
COLORS = {"OLS": "#1f77b4", "Split": "#d62728", "LW-Split": "#2ca02c"}
