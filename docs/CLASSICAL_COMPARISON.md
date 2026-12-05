# SARIMAX and seasonal-smoothing comparison

| Item | Status |
| --- | --- |
| Protocol freeze, runner, scorer and tests | **COMPLETED** |
| Pilot (one configuration, 10-minute cap) | **PENDING** |
| Development selection and primary fits | **PENDING APPROVAL** |

No classical primary-fold metric exists yet. The tables to be reported are
defined below; none is filled from partial or projected evidence.

## Question

Are recurrent statistical states competitive once their fitting span and
seasonal specification are tuned fairly? This is Priority 3 of
[the experiment plan](NEXT_EXPERIMENTS.md#priority-3-classical-sarimax-and-seasonal-smoothing).

## Frozen protocol

Version 1 of `configs/classical_comparison.json` is committed before any
scored classical fit. A test pins its SHA-256, and `protocol_problems` checks
the folds, horizons, development blocks, SARIMAX regressors, seasonal periods
and thread budget against the executing code. Any rule change requires a new
protocol version.

### Data

The EIA-930 TEX snapshot `1e3acfa6…a5ab`, loaded only up to 1 July 2026. All
three families model natural-log demand without weather. Repaired demand
values stay in fitting and filtering inputs, as in the existing
implementations; their targets are excluded from selection and scoring.

### Families and candidates

**SARIMAX** uses the existing `SarimaxForecaster` specification: log demand
regressed on an off-day or holiday indicator and three weekly Fourier pairs,
with SARIMA errors. The plan allows orders (1,0,1) or (2,0,1), a daily
seasonal term with differencing and MA, or differencing only, and fitting spans
of 180 or 365 days: eight combinations. The two differencing-only candidates at
180 days are removed, leaving six.

| ID | Order | Seasonal order | Span |
| --- | --- | --- | ---: |
| S1 | (1,0,1) | (0,1,1)24 | 365 days |
| S2 | (2,0,1) | (0,1,1)24 | 365 days |
| S3 | (1,0,1) | (0,1,0)24 | 365 days |
| S4 | (2,0,1) | (0,1,0)24 | 365 days |
| S5 | (1,0,1) | (0,1,1)24 | 180 days |
| S6 | (2,0,1) | (0,1,1)24 | 180 days |

Estimation uses L-BFGS with at most 100 iterations, without enforcing
stationarity or invertibility, as in the existing implementation. Forecasts
come from a Kalman filter with fixed parameters that starts 60 days before the
first origin. Lognormal quantiles at the nine protocol levels come from the
Gaussian h-step variance.

**Double seasonal Holt-Winters** (Taylor 2003, periods 24 and 168, AR(1) error
adjustment) uses the existing `gridcast.models.dshw` recursion and objective:
mean absolute log error averaged over horizons 1, 24, 48 and 168. Spans of 1, 2
and 4 years (D1 to D3) are compared. Nelder-Mead runs for at most 250
iterations. The forecast filter starts 730 days before the first origin.

**Ordinary Holt-Winters** is a separate single-season comparator, not a
two-season model: additive damped trend and additive season with period 24
(E1) or 168 (E2), fitted on 365 days with statsmodels' heuristic
initialization and L-BFGS-B. A causal filter starts from the library's initial
states at the start of the fitting span and runs through every origin.

### Selection and primary fits

Selection follows the tuned Ridge and LightGBM study. Each candidate is fitted
on data before each of three development blocks (July 2023 to April 2024) and
forecasts origins inside the block, with targets before the block end. For
each family and horizon, the candidate with the lowest pooled MAE over the
three blocks is selected. Ties go to the lower candidate ID.

Eligibility requires complete, finite forecasts and converged optimizers in
all three blocks. If no candidate of a family qualifies at a horizon, the
complete candidates become eligible, and the selection record states this
fallback. `selection.json` is written and hashed before any primary fit.

Each selected candidate is then refitted on data before each fold's
`cal_start`, matching the tuned refits, and forecasts every test origin.
Parameters stay fixed after estimation. Filter states are updated only with
observations up to each origin, and forecasts never use smoothed states.

### Failures and convergence

Each optimizer has a 900-second cap. A fit that exceeds it, or raises any
error, is published as a failure bundle with its message and traceback. An
optimizer that stops at its iteration cap is recorded as unconverged; its
forecasts are kept and scored with that flag. No fit is dropped silently.

### Agreement checks

Every fit checks its forecasts at the first, middle and last origin:

- **SARIMAX:** the filtered-state mean on the log scale must match statsmodels
  `get_forecast` on the same data through the origin within 1e-6.
- **Double seasonal Holt-Winters:** indexed forecasts must match a recursion
  rerun on data truncated at the origin within 1e-8.
- **Ordinary Holt-Winters:** one-step fitted values must match the library
  within 1e-8. At each check origin, forecasts must also match a library
  model refiltered with the fitted parameters and initial states, within 1e-8,
  at horizons that are not multiples of the seasonal period.

At multiples of the period, statsmodels 0.15.0 forecasts with the seasonal
state from before its final update, while the filter uses the updated state of
the standard additive Holt-Winters forecast equation. Horizons 24, 48 and 168
are multiples of 24, so this difference is recorded for every fit rather than
used as a gate. A synthetic check measured it at about 7e-5 on the log scale.

### Scoring

Matched keys are `(fold, origin, horizon)` test keys with non-repaired targets
before the fold end and finite values. Every selected classical model, both
seasonal naive forecasts and the tuned Ridge and LightGBM forecasts must be
present on a key for it to count. The seasonal naive forecasts are
`y(origin + h - 24 * ceil(h / 24))` for daily and
`y(origin + h - 168 * ceil(h / 168))` for weekly.

Point metrics are MAE, RMSE, sMAPE, MASE with each fold's 168-hour seasonal
naive scale before `cal_start`, and skill against both naive forecasts. Slices
are fold, season, month, demand tercile from data before `cal_start`, day
(local 07:00 to 18:59) versus night, and weekday versus off-day. SARIMAX adds
nine-level pinball loss, 80/90/95% coverage and width, Winkler score, quantile
crossing and coverage by season.

Each selected classical model is compared with each naive forecast by a paired
moving-block bootstrap over UTC days within folds. Block lengths are 7, 14 and
28 days, with 500 replicates and seed 0, and effective block counts are
reported. Ridge, LightGBM and, when supplied, the neural comparison run are
scored on the same keys as context only.

The four folds were inspected by earlier studies, so results are exploratory.
Overlapping multi-hour targets and long-range dependence make the bootstrap
intervals approximate.

## Execution plan and budget

The plan has 33 development fits: six SARIMAX, three double seasonal and two
ordinary Holt-Winters candidates over three blocks. Primary fits depend on
selection, with at most 36: up to four distinct candidates per family over
four folds. Fits run serially on two Linux CPU threads in a container limited
to 2 CPUs and 6 GiB. A supervisor caps process-tree RSS at 3,072 MiB and total
wall time at 14,400 s. Hitting a cap stops the run and keeps every finished
bundle; retrying requires approval.

The pilot fits S2, the largest-state SARIMAX candidate on the longest span, on
the first development block under a 600-second cap. Its outputs are kept for
timing only.

## Commands

`python -m gridcast.experiments.classical_campaign` with no arguments prints the
frozen plan and fits nothing.

```sh
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.classical_campaign
```

## Results

**Not available.**
