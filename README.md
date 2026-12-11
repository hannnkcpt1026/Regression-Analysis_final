# Split Conformal vs. Classical OLS Prediction Intervals

Monte Carlo study of finite-sample validity, efficiency, and local coverage of prediction
intervals from Lei et al. (2018), *Distribution-Free Predictive Inference for Regression*, JASA.
STAT5006 Regression Analysis group project, NTU.

## Run

```bash
pip install -r requirements.txt
python run.py              # everything, B = 500 (about 1 minute)
python run.py all --b 50   # quick check
python run.py main | e2 | bands
python run.py replot       # redraw figures from saved CSVs, no simulation
```

All settings (n, B, alpha, seed, X regions, sigma_test grid) live in `conformal/config.py`.

## Structure

```
conformal/
  config.py      settings
  dgp.py         S1-S4 data-generating processes
  methods.py     classical OLS PI, split conformal, locally weighted split conformal
  simulation.py  one replication, Monte Carlo loops, summary tables (main study + E2)
  plots.py       all figures
run.py           single entry point -> results/
```

## Design

| | Scenario | Assumption broken for the OLS interval |
|---|---|---|
| S1 | Y = 1 + 2X + N(0,1) | none (baseline) |
| S2 | errors t3 / sqrt(3) (variance 1) | normality (heavy tails) |
| S3 | true mean adds 2X^2, fit (1, X) only | correct specification |
| S4 | sd(eps given X) = 0.3 + 1.5 abs(X) | homoskedasticity |

X ~ Unif(-1, 1), n = 300 (split: 150 fit / 150 calibrate), independent test set of 2000,
alpha = 0.1, B = 500.

Methods:
- **OLS**: Gaussian t prediction interval, fitted on all n points.
- **Split**: Algorithm 2 of Lei et al.; d = k-th smallest calibration residual, k = ceil((m+1)(1-alpha)).
- **LW-Split** (E3): Section 5.2; scores |y - mu(x)| / rho(x), rho fitted on the fitting half by a
  GCV smoothing spline of absolute residuals; interval mu(x) ± d rho(x).

E2: calibration errors N(0,1), test errors N(0, sigma_test^2), based on S1.

## Main results (B = 500)

| | OLS cov / len | Split cov / len | LW-Split cov / len |
|---|---|---|---|
| S1 | 0.899 / 3.30 | 0.900 / 3.33 | 0.901 / 3.37 |
| S2 | **0.925** / 3.22 | 0.900 / **2.79** | 0.899 / 2.83 |
| S3 | 0.900 / 3.86 | 0.901 / 3.90 | 0.900 / 3.92 |
| S4 | 0.895 / 3.73 | 0.899 / 3.84 | 0.901 / **3.54** |

- Split conformal stays at 90% in every scenario; splitting costs only ~1% length in S1.
- S2: OLS over-covers and is ~15% wider, because t3/sqrt(3) has a smaller 90% quantile than N(0,1).
- S4: marginal coverage is fine for all methods, but OLS and Split cover ~0.79 for abs(X) > 0.6 and
  ~1.00 near 0. LW-Split brings every region to 0.88-0.95 with shorter average length.
- E2: coverage drops to ~0.60 at sigma_test = 2 for both OLS and Split, matching
  2 Phi(1.645 / sigma) - 1; interval length cannot react because it is fixed by calibration data.

Figures: `results/fig1_main.png`, `fig2_S4_local.png`, `fig3_S4_bands.png`, `fig4_E2_shift.png`.

## Reference

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., and Wasserman, L. (2018).
Distribution-Free Predictive Inference for Regression. *JASA*, 113(523), 1094-1111.
