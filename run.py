"""
Single entry point.

    python run.py            # everything (main study + E2 + figures)
    python run.py main       # S1-S4 with OLS / Split / LW-Split (E3 is part of this)
    python run.py e2         # distribution shift
    python run.py bands      # one-data-set band plots for S4
    python run.py replot     # redraw all figures from saved CSVs (no simulation)
    python run.py all --b 50 # quick test run with fewer replications

Outputs go to results/.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")

from conformal.config import B, SEED
from conformal import simulation as sim
from conformal import plots

OUT = "results"


def run_main(b):
    print(f"[main] S1-S4, B = {b}")
    res = sim.run_main(b=b, seed=SEED)
    res.to_csv(f"{OUT}/main_long.csv", index=False)

    table = sim.main_table(res)
    cov_tab = sim.local_table(res, "S4", "cov_bin")
    len_tab = sim.local_table(res, "S4", "len_bin")
    table.to_csv(f"{OUT}/main_table.csv")
    cov_tab.to_csv(f"{OUT}/S4_local_coverage.csv")
    len_tab.to_csv(f"{OUT}/S4_local_length.csv")

    print("\n=== Marginal coverage / length ===")
    print(table.round(4).to_string())
    print("\n=== S4 local coverage ===")
    print(cov_tab.round(3).to_string())
    print("\n=== S4 local length ===")
    print(len_tab.round(3).to_string())

    plots.plot_main(res, f"{OUT}/fig1_main.png", b=b)
    plots.plot_local(cov_tab, len_tab, f"{OUT}/fig2_S4_local.png")


def run_e2(b):
    print(f"\n[E2] distribution shift, B = {b}")
    raw, summary = sim.run_e2(b=b, seed=SEED)
    raw.to_csv(f"{OUT}/E2_all_reps.csv", index=False)
    summary.to_csv(f"{OUT}/E2_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    plots.plot_e2(summary, f"{OUT}/fig4_E2_shift.png")


def replot(b):
    """Redraw figures from saved CSVs without re-running the simulation."""
    import pandas as pd
    res = pd.read_csv(f"{OUT}/main_long.csv")
    plots.plot_main(res, f"{OUT}/fig1_main.png", b=b)
    plots.plot_local(sim.local_table(res, "S4", "cov_bin"),
                     sim.local_table(res, "S4", "len_bin"), f"{OUT}/fig2_S4_local.png")
    plots.plot_e2(pd.read_csv(f"{OUT}/E2_summary.csv"), f"{OUT}/fig4_E2_shift.png")
    run_bands()


def run_bands():
    print("\n[bands] S4 single data set")
    plots.plot_s4_bands(SEED + 1, f"{OUT}/fig3_S4_bands.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", nargs="?", default="all", choices=["all", "main", "e2", "bands", "replot"])
    p.add_argument("--b", type=int, default=B, help="Monte Carlo replications")
    args = p.parse_args()

    os.makedirs(OUT, exist_ok=True)
    if args.what in ("all", "main"):
        run_main(args.b)
    if args.what in ("all", "e2"):
        run_e2(args.b)
    if args.what in ("all", "bands"):
        run_bands()
    if args.what == "replot":
        replot(args.b)
    print(f"\nDone. Files in {OUT}/")
