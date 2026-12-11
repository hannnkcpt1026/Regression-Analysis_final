"""All figures. Each function saves one PNG and returns the Figure."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats

from .config import ALPHA, BINS, BIN_LABELS, COLORS, METHOD_ORDER, N, N_TEST
from .dgp import gen_s4, s4_true_mean, s4_true_sd
from .methods import METHODS

TARGET = 1 - ALPHA


def _target_line(ax):
    ax.axhline(TARGET, color="k", ls="--", lw=1, label=f"Nominal {TARGET:.0%}")


# S1-S4 marginal coverage and average length ----------
def plot_main(res, path, b=None):
    scen = sorted(res.scenario.unique())
    xpos = np.arange(len(scen))
    methods = [m for m in METHOD_ORDER if m in set(res.method)]
    offset = np.linspace(-0.15, 0.15, len(methods))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in [(axes[0], "coverage", "Marginal coverage"),
                              (axes[1], "length", "Average interval length")]:
        for j, m in enumerate(methods):
            d = res[(res.metric == metric) & (res.method == m)].set_index("scenario").loc[scen]
            ax.errorbar(xpos + offset[j], d["mean"], yerr=1.96 * d["se"], fmt="o",
                        color=COLORS[m], label=m, capsize=3)
        if metric == "coverage":
            _target_line(ax)
            ax.set_ylim(0.85, 0.95)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(xpos, scen)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle(f"S1-S4, B = {b} replications, n = {N}; error bars = ±1.96 MC SE", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig


# S4 local coverage and local length by X region ----------
def plot_local(cov_tab, len_tab, path):
    methods = list(cov_tab.columns)
    xpos = np.arange(len(cov_tab))
    w = 0.8 / len(methods)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, tab, title in [(axes[0], cov_tab, "S4: local coverage by X region"),
                           (axes[1], len_tab, "S4: local interval length by X region")]:
        for j, m in enumerate(methods):
            ax.bar(xpos + (j - (len(methods) - 1) / 2) * w, tab[m], w,
                   color=COLORS[m], label=m)
        if tab is cov_tab:
            _target_line(ax)
            ax.set_ylim(0, 1.22)
        else:
            ax.set_ylim(0, tab.values.max() * 1.22)
        ax.set_xticks(xpos, tab.index, rotation=15)
        ax.set_xlabel("X region")
        ax.set_title(title)
        ax.legend(fontsize=9, ncol=4, loc="upper center", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig


# one S4 data set with prediction bands vs. oracle ----------
def plot_s4_bands(seed, path, panels=(("OLS", "Split"), ("Split", "LW-Split"))):
    """Each panel overlays the listed methods on the same split (same rng state per method)."""
    rng = np.random.default_rng(seed)
    x, y = gen_s4(N, rng)
    x_te, y_te = gen_s4(N_TEST, rng)
    grid = np.linspace(-1, 1, 400)
    x_eval = np.concatenate([grid, x_te])          # one call -> same split for grid and test
    split_state = rng.bit_generator.state

    bands = {}
    for m in {m for p in panels for m in p}:
        rng.bit_generator.state = split_state      # every conformal method uses the same split
        lo, hi = METHODS[m](x, y, x_eval, ALPHA, rng)
        g, t = slice(0, len(grid)), slice(len(grid), None)
        cov = np.mean((y_te >= lo[t]) & (y_te <= hi[t]))
        bands[m] = (lo[g], hi[g], cov, np.mean(hi[t] - lo[t]))

    z = stats.norm.ppf(1 - ALPHA / 2)
    mu, sd = s4_true_mean(grid), s4_true_sd(grid)

    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.8), sharey=True)
    for ax, methods in zip(np.atleast_1d(axes), panels):
        ax.scatter(x, y, s=8, color="grey", alpha=0.6, zorder=1)
        for m in methods:
            lo, hi, cov, length = bands[m]
            ax.fill_between(grid, lo, hi, color=COLORS[m], alpha=0.2,
                            label=f"{m} (coverage {cov:.3f}, length {length:.2f})")
            ax.plot(grid, lo, color=COLORS[m], lw=1.2)
            ax.plot(grid, hi, color=COLORS[m], lw=1.2)
        ax.plot(grid, mu, "k", lw=2, label="True mean 1 + 2x")
        ax.plot(grid, mu - z * sd, "k--", lw=1.2, label="Oracle 5% / 95% quantiles")
        ax.plot(grid, mu + z * sd, "k--", lw=1.2)
        for b in BINS[1:-1]:
            ax.axvline(b, color="grey", lw=0.6, ls=":")
        ax.set_xlabel("x")
        ax.set_title(" vs. ".join(methods))
        ax.legend(fontsize=8, loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel("y")
    fig.suptitle(f"S4 heteroskedastic: {TARGET:.0%} prediction bands on one data set (n = {N})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig


# E2 coverage under distribution shift ----------
def plot_e2(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    for m in ["OLS", "Split"]:
        d = summary[summary.method == m].sort_values("sigma_test")
        ax.errorbar(d.sigma_test, d.coverage, yerr=1.96 * d.coverage_se, marker="o",
                    color=COLORS[m], capsize=3, label=m)
    th = summary.drop_duplicates("sigma_test").sort_values("sigma_test")
    s = np.linspace(th.sigma_test.min(), th.sigma_test.max(), 200)
    z = stats.norm.ppf(1 - ALPHA / 2)
    ax.plot(s, 2 * stats.norm.cdf(z / s) - 1, color="grey", lw=4, alpha=0.4,
            label=r"Theory $2\Phi(z_{0.95}/\sigma)-1$", zorder=0)
    _target_line(ax)
    ax.set_xticks(th.sigma_test)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"Test error s.d. $\sigma_{test}$ (calibration $\sigma = 1$)")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("E2: coverage under distribution shift")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    d = summary.groupby("method")["length"].mean().reindex(["OLS", "Split"])
    ax.bar(d.index, d.values, color=[COLORS[m] for m in d.index])
    for i, v in enumerate(d.values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    ax.set_ylim(0, d.max() * 1.2)
    ax.set_title("Interval length\n(identical for every $\\sigma_{test}$)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig
