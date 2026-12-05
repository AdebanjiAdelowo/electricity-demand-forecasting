# SARIMAX and seasonal-smoothing comparison

| Item | Status |
| --- | --- |
| Protocol freeze, runner, scorer and tests | **COMPLETED** |
| Linux image and preflight | **COMPLETED** 5 December 2026; preflight READY |
| Pilot (one configuration, 10-minute cap) | **COMPLETED** 5 December 2026: 316 s, converged, agreement passed |
| Development selection and primary fits | **PENDING APPROVAL**: zero scored fits |

No classical metric on development or test data exists yet. The pilot measured
cost only; its forecasts are never used for selection or scoring.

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

## Pilot and projected cost

**Environment.** The image `gridcast-classical:de0aed50f30518574768fdec0b6084be907a923e`
was layered on the approved locked image used for the neural comparison. The
layer checks out the protocol commit from a bundle, requires a clean tree and
an unchanged `uv.lock` and `pyproject.toml`, and runs `uv sync --frozen
--offline`, so no package was downloaded. Its `update.Dockerfile` is kept with
the evidence.

**Preflight.** In a container limited to 2 CPUs and 6 GiB, the preflight
returned READY with no blocking item or warning. It verified:

- the clean commit
- protocol `67136b1d…3f2d`
- the lockfile and processed snapshot
- Linux memory admission, with 4,620 MiB available
- persistent storage

A probe measured 5, 8 and 14 ms per double seasonal objective evaluation at
the 1-, 2- and 4-year spans.

**Pilot.** Run `classical_pilot_20261205T234817039292Z` fitted S2 on 8,760
hourly observations before 1 July 2023. It forecast the 2,208 origins of the
first development block at four horizons.

| Measure | Value |
| --- | ---: |
| Supervised wall time (cap 600 s) | 315.7 s |
| Optimizer | L-BFGS, 93 iterations (cap 100), 1,573 function calls, converged |
| Fit time | 303.6 s |
| Filter forecast time (8,832 rows) | 2.7 s |
| Agreement check time | 5.9 s |
| Agreement with `get_forecast` | max log-mean difference 1.8e-15 (passed) |
| Non-finite forecasts | 0 |
| Sampled peak process-tree RSS (cap 3,072 MiB) | 2,494 MiB |
| Process RSS after the fit | 504 MiB |

Peak memory comes from the likelihood optimization, not the forecasts. The
host had 23 GiB of free disk and 74% free system memory before the pilot.

### Projected full run

Each projection scales the measured S2 fit linearly with fitting span. That
is an upper bound for the other SARIMAX candidates, whose states are the same
size or smaller. Iteration counts are capped at 100, against 93 for the pilot.

| Work | Fits | Projected upper bound |
| --- | ---: | ---: |
| SARIMAX development, 365-day spans (S1 to S4) | 12 | 12 × 312 s = 62 min |
| SARIMAX development, 180-day spans (S5, S6) | 6 | 6 × 156 s = 16 min |
| SARIMAX primary refits (at most four distinct candidates × four folds) | ≤ 16 | 16 × 312 s = 83 min |
| Double seasonal Holt-Winters (250 Nelder-Mead iterations at ≤ 14 ms per evaluation, plus forecasts) | 9 + ≤ 12 | under 5 min |
| Ordinary Holt-Winters (library fit, forecasts and three library refilters per fit) | 6 + ≤ 8 | under 5 min, not measured |
| **Total** | **≤ 69** | **about 170 min**, against the 240-minute cap |

If selection picks one or two SARIMAX candidates, the primary refits drop to
4 or 8, and the projection falls to about 110 to 130 minutes.

**Memory risk.** The pilot peak was 81% of the 3,072 MiB cap. No other
candidate has a larger state or a longer span than S2. Primary refits use the
same span, so the peak should not grow, but this is not measured. A serial
worker can also retain memory between fits. If the cap is reached, the run
stops and keeps every finished bundle.

Raising the cap to 4,096 MiB would need protocol v1.1. The admission gate would
then require about 4,880 MiB of free memory in the Docker VM, more than the
4,582 MiB measured before the pilot.

**Storage.** Predictions take about 1 MB per fit, so the full run needs well
under 100 MB.

## Commands

`python -m gridcast.experiments.classical_campaign` with no arguments prints the
frozen plan and fits nothing.

```sh
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.classical_campaign
```

Approved full run, from the repository root, using the image built at the
protocol commit:

```sh
C=de0aed50f30518574768fdec0b6084be907a923e
E=$PWD/results/classical_campaign/evidence-$C
docker run -d --name gridcast-classical-run --cpus 2 --memory 6g --memory-swap 6g \
  -v "$E":/evidence gridcast-classical:$C sh -c ".venv/bin/python -m gridcast.experiments.classical_campaign \
  execute --expected-commit $C --persistent-root /evidence --authorize-primary-evaluation \
  > /evidence/terminal-stdout.json 2> /evidence/execute.stderr"
```

Inspection and scoring afterwards:

```sh
RUN_DIR=$(ls -d results/classical_campaign/evidence-$C/classical_campaign_* | tail -1)
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.classical_campaign inspect --run-dir "$RUN_DIR"
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.classical_campaign score --run-dir "$RUN_DIR" \
  --reference results/scratch/gridcast-closeout/vm-b7e2347/evidence/fair_campaign_20261203T233545447613Z/experiment/evaluation_predictions.parquet \
  --neural-run results/neural_campaign/evidence-09759e1939d9789a69594089e037e2c6673d024c/neural_campaign_20261205T212614095887Z
```

The image can be rebuilt with the commands of the
[neural comparison](NEURAL_COMPARISON.md#commands), using the
`update.Dockerfile` in `results/classical_campaign/evidence-$C/` with
`BASE=gridcast-neural:09759e1939d9789a69594089e037e2c6673d024c`.

## Results

**Not available.** Development selection, matched-key MAE, RMSE, sMAPE, MASE,
seasonal-naive skill, slices, SARIMAX interval metrics, paired seasonal-naive
bootstraps, convergence rates and agreement-check results will be added after
an approved run.
