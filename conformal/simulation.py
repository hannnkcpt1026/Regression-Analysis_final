"""Monte Carlo drivers for the main study (S1-S4, incl. E3) and E2 (distribution shift)."""
import numpy as np
import pandas as pd
from scipy import stats

from .config import (N, N_TEST, ALPHA, B, SEED, BINS, BIN_LABELS,
                     SIGMA_TEST_VALUES, METHOD_ORDER)
from .dgp import SCENARIOS, gen_s1
from .methods import METHODS, classical_pi, split_conformal_pi


def evaluate(lo, hi, x_te, y_te):
    """Coverage / length overall and within each X region."""
    hit = (y_te >= lo) & (y_te <= hi)
    length = hi - lo
    region = np.digitize(x_te, BINS[1:-1])
    out = {"coverage": hit.mean(), "length": length.mean()}
    for r in range(len(BINS) - 1):
        mask = region == r
        out[f"cov_bin{r}"] = hit[mask].mean() if mask.any() else np.nan
        out[f"len_bin{r}"] = length[mask].mean() if mask.any() else np.nan
    return out


# ================= Main study: S1-S4 x {OLS, Split, LW-Split} =================
def one_rep(gen, rng, methods=METHODS):
    x, y = gen(N, rng)
    x_te, y_te = gen(N_TEST, rng)
    out = {}
    for name, method in methods.items():
        lo, hi = method(x, y, x_te, ALPHA, rng)
        for metric, value in evaluate(lo, hi, x_te, y_te).items():
            out[(name, metric)] = value
    return out


def summarize_reps(reps, b):
    """Rows of (method, metric) -> mean and Monte Carlo SE."""
    mean, se = reps.mean(), reps.std(ddof=1) / np.sqrt(b)
    return pd.DataFrame(
        [{"method": m, "metric": k, "mean": mean[(m, k)], "se": se[(m, k)]}
         for (m, k) in reps.columns]
    )


def run_main(b=B, seed=SEED, verbose=True):
    rng = np.random.default_rng(seed)
    frames = []
    for sname, gen in SCENARIOS.items():
        if verbose:
            print(f"  {sname} ...")
        reps = pd.DataFrame([one_rep(gen, rng) for _ in range(b)])
        frames.append(summarize_reps(reps, b).assign(scenario=sname))
    res = pd.concat(frames, ignore_index=True)
    return res[["scenario", "method", "metric", "mean", "se"]]


def main_table(res):
    """Wide table: rows = (scenario, method), cols = coverage / length (+ SE)."""
    d = res[res.metric.isin(["coverage", "length"])]
    idx = ["scenario", "method"]
    mean = d.pivot_table(index=idx, columns="metric", values="mean")
    se = d.pivot_table(index=idx, columns="metric", values="se").add_suffix("_se")
    t = mean.join(se)[["coverage", "coverage_se", "length", "length_se"]]
    order = pd.MultiIndex.from_product([sorted(res.scenario.unique()), METHOD_ORDER])
    return t.reindex([i for i in order if i in t.index])


def local_table(res, scenario="S4", prefix="cov_bin"):
    """Rows = X region, cols = method."""
    d = res[(res.scenario == scenario) & res.metric.str.startswith(prefix)].copy()
    d["X region"] = d.metric.str[-1].astype(int).map(dict(enumerate(BIN_LABELS)))
    t = d.pivot_table(index="X region", columns="method", values="mean", sort=False)
    return t[[m for m in METHOD_ORDER if m in t.columns]]


# ================= E2: distribution shift (based on S1) =================
def one_rep_e2(rng):
    x, y = gen_s1(N, rng)                     # training + calibration: sigma = 1
    x_te = rng.uniform(-1, 1, N_TEST)
    z_te = rng.normal(size=N_TEST)            # same noise draw, rescaled per sigma_test
    intervals = {
        "OLS": classical_pi(x, y, x_te, ALPHA),
        "Split": split_conformal_pi(x, y, x_te, ALPHA, rng),
    }
    rows = []
    for s in SIGMA_TEST_VALUES:
        y_te = 1 + 2 * x_te + s * z_te
        for name, (lo, hi) in intervals.items():
            hit = (y_te >= lo) & (y_te <= hi)
            rows.append({"sigma_test": s, "method": name,
                         "coverage": hit.mean(), "length": np.mean(hi - lo)})
    return rows


def run_e2(b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame([row for _ in range(b) for row in one_rep_e2(rng)])
    g = raw.groupby(["sigma_test", "method"])
    summary = g.agg(coverage=("coverage", "mean"), length=("length", "mean")).reset_index()
    summary["coverage_se"] = g["coverage"].std(ddof=1).values / np.sqrt(b)
    summary["length_se"] = g["length"].std(ddof=1).values / np.sqrt(b)
    # Theory for normal errors: half-width ~ z_{1-a/2} * 1, so coverage = 2*Phi(z/sigma) - 1
    z = stats.norm.ppf(1 - ALPHA / 2)
    summary["theory"] = 2 * stats.norm.cdf(z / summary["sigma_test"]) - 1
    return raw, summary
