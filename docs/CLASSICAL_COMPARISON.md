# SARIMAX and seasonal-smoothing comparison

| Item | Status |
| --- | --- |
| Protocol freeze, runner, scorer and tests | **COMPLETED** |
| Linux image and preflight | **COMPLETED** 5 December 2026; preflight READY |
| Pilot (one configuration, 10-minute cap) | **COMPLETED** 5 December 2026: 316 s, converged, agreement passed |
| Development selection and primary fits | **COMPLETED** 6 December 2026: 61 of 61 fits, no failure |
| Scoring | **COMPLETED** 6 December 2026 |

The pilot measured cost only; its forecasts are never used for selection or
scoring. [Results](#results) come from run
`classical_campaign_20261206T113836121788Z` at the protocol commit.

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

### Run

Run `classical_campaign_20261206T113836121788Z` used the image and protocol of
commit `de0aed5`, and its preflight returned READY. It completed all 33
development fits and 28 primary fits with no failure bundle, no non-finite
forecast and no missing fit. Every one of the 61 agreement checks passed.

| Measure | Value |
| --- | ---: |
| Supervised wall time (cap 14,400 s) | 4,556 s (76 min) |
| Sampled peak process-tree RSS (cap 3,072 MiB) | 2,493 MiB |
| SARIMAX fit time, development / primary | 2,338 s / 1,857 s |
| Double seasonal Holt-Winters fit time, all fits | 88 s |
| Ordinary Holt-Winters fit time, all fits | 7 s |

The run took less than half the projected 170 minutes. The projection assumed
312 s for every 365-day SARIMAX fit; measured SARIMAX fits took a median of
96 s in development and 144 s as primary refits, with a maximum of 303 s. Peak
memory matched the pilot.

### Development selection

Pooled MAE in MW over the three development blocks. A candidate was eligible
only if all three of its development fits converged.

| Family | Candidate | 1 h | 24 h | 48 h | 168 h | Converged in all blocks |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| SARIMAX | S1 | 349.8 | **2,143.5** | **3,092.0** | 4,085.0 | yes |
| SARIMAX | S2 | 307.6 | 2,617.4 | 3,227.4 | 4,126.8 | no |
| SARIMAX | S3 | 369.4 | 2,323.8 | 3,571.4 | 4,838.5 | yes |
| SARIMAX | S4 | 338.0 | 2,151.0 | 3,219.6 | 4,235.6 | yes |
| SARIMAX | S5 | 354.8 | 2,180.7 | 3,152.1 | **4,057.3** | yes |
| SARIMAX | S6 | **311.1** | 2,623.0 | 3,262.0 | 4,103.8 | yes |
| Double seasonal HW | D1 (1 year) | 440.8 | 2,106.2 | 2,980.5 | **4,038.6** | no |
| Double seasonal HW | D2 (2 years) | **432.6** | 2,085.2 | **2,979.6** | 4,054.5 | no |
| Double seasonal HW | D3 (4 years) | 433.4 | **2,080.7** | 2,982.0 | 4,061.6 | no |
| Ordinary HW | E1 (period 24) | 495.3 | 4,687.5 | 5,474.3 | 6,087.3 | yes |
| Ordinary HW | E2 (period 168) | **434.9** | **3,884.2** | **4,886.7** | **5,337.5** | yes |

Bold marks the selected candidate. S2 had the lowest development MAE at 1 hour
but was ineligible because one development fit did not converge. No double
seasonal candidate converged in all three blocks; only 1 of its 9 development
fits converged. Under the frozen fallback rule, all complete candidates became
eligible for that family, and `selection.json` records the fallback at every
horizon. Double seasonal results are therefore not tuned under the same
convergence standard as the other two families.

### Primary fits and convergence

The selected candidates gave 28 primary fits: S1, S5 and S6 for SARIMAX, D1 to
D3 for double seasonal Holt-Winters and E2 for ordinary Holt-Winters, each on
four folds.

| Family | Development fits converged | Primary fits converged |
| --- | ---: | ---: |
| SARIMAX | 16 of 18 | 8 of 12 |
| Double seasonal Holt-Winters | 1 of 9 | 4 of 12 |
| Ordinary Holt-Winters | 6 of 6 | 4 of 4 |

The unconverged SARIMAX primary fits are S1 on fold 1, S5 on fold 4 and S6 on
folds 3 and 4. statsmodels reported a failed maximum-likelihood convergence
after 60 to 100 iterations. The eight unconverged double seasonal fits stopped
at the 250-iteration Nelder-Mead cap. All unconverged fits are kept and scored
with their flag.

### Point accuracy on matched keys

All models are scored on the same `(fold, origin, horizon)` keys as the tuned
and neural comparisons: 17,492, 17,400, 17,304 and 16,824 keys at 1, 24, 48
and 168 hours. MAE in MW; Ridge and LightGBM are the tuned models and are
context only.

| Horizon | SARIMAX | Double seasonal HW | Ordinary HW | Ridge | LightGBM | Daily naive | Weekly naive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 h | 327.7 | 465.3 | 588.5 | **307.8** | 321.5 | 2,446.1 | 4,786.2 |
| 24 h | 2,315.5 | 2,260.0 | 4,799.2 | 2,251.3 | **2,189.6** | 2,443.7 | 4,796.1 |
| 48 h | 3,250.4 | 3,205.5 | 5,617.7 | 3,251.1 | **3,162.2** | 3,593.8 | 4,810.0 |
| 168 h | 4,412.7 | 4,376.4 | 6,424.5 | 4,185.0 | **3,932.3** | 4,802.1 | 4,802.1 |

| Horizon | Model | RMSE (MW) | sMAPE (%) | MASE | Skill vs daily naive |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 h | SARIMAX | 439.9 | 0.60 | 0.078 | 0.866 |
| 1 h | Double seasonal HW | 629.3 | 0.85 | 0.110 | 0.810 |
| 1 h | Ordinary HW | 840.2 | 1.06 | 0.140 | 0.759 |
| 24 h | SARIMAX | 3,278.7 | 4.19 | 0.549 | 0.052 |
| 24 h | Double seasonal HW | 3,241.4 | 4.08 | 0.536 | 0.075 |
| 24 h | Ordinary HW | 6,393.8 | 8.54 | 1.139 | -0.964 |
| 48 h | SARIMAX | 4,527.0 | 5.88 | 0.771 | 0.096 |
| 48 h | Double seasonal HW | 4,478.3 | 5.78 | 0.761 | 0.108 |
| 48 h | Ordinary HW | 7,458.1 | 10.04 | 1.333 | -0.563 |
| 168 h | SARIMAX | 5,882.1 | 7.94 | 1.048 | 0.081 |
| 168 h | Double seasonal HW | 5,808.4 | 7.86 | 1.039 | 0.089 |
| 168 h | Ordinary HW | 8,576.2 | 11.44 | 1.525 | -0.338 |

SARIMAX came within 20 MW of Ridge at 1 hour and matched Ridge at 48 hours,
but no classical model had a lower MAE than the better tuned model at any
horizon. Double seasonal Holt-Winters had the lowest classical MAE at 24, 48
and 168 hours, subject to the convergence caveat above. Ordinary Holt-Winters
was worse than daily naive at 24, 48 and 168 hours; a single season cannot
represent the daily and weekly cycles together.

### Paired comparison with seasonal naive

MAE difference in MW (model minus naive) with 95% moving-block bootstrap
intervals over 14-day blocks within folds. The 7- and 28-day blocks give the
same signs and similar widths.

| Horizon | SARIMAX vs daily naive | Double seasonal HW vs daily naive | Ordinary HW vs daily naive |
| ---: | ---: | ---: | ---: |
| 1 h | -2,118 [-2,337, -1,952] | -1,981 [-2,199, -1,820] | -1,858 [-2,071, -1,703] |
| 24 h | -128 [-189, -74] | -184 [-234, -138] | +2,356 [+2,019, +2,637] |
| 48 h | -343 [-435, -268] | -388 [-490, -308] | +2,024 [+1,715, +2,350] |
| 168 h | -389 [-568, -222] | -426 [-664, -169] | +1,622 [+1,395, +1,909] |

SARIMAX and double seasonal Holt-Winters improved on daily naive at every
horizon, with intervals that exclude zero. Against weekly naive, ordinary
Holt-Winters was indistinguishable at 24 hours (+3 MW [-465, +435]) and worse
at 48 and 168 hours.

### SARIMAX intervals

Pooled over all folds and seasons:

| Horizon | 80% coverage | 90% coverage | 95% coverage | 90% width (MW) | Pinball loss | Quantile crossing |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 h | 83.6% | 90.7% | 94.4% | 1,502 | 84.2 | 0 |
| 24 h | 85.1% | 91.8% | 95.2% | 10,878 | 610.4 | 0 |
| 48 h | 82.9% | 90.5% | 94.0% | 14,226 | 845.3 | 0 |
| 168 h | 82.8% | 90.0% | 92.9% | 21,296 | 1,184.1 | 0 |

Pooled coverage is close to nominal at every horizon, with wide intervals at
24 hours and beyond. Coverage varies by season: at 1 hour, 90% intervals
covered 87.4% of winter and 87.6% of spring targets against 95.6% in summer.
`probabilistic_sarimax.csv` gives every season and horizon.

### Interpretation and limits

Fairly tuned recurrent statistical states were competitive with the tuned
feature models at 1 to 48 hours but did not improve on them. At 168 hours,
the selected SARIMAX and double seasonal models were 190 to 230 MW worse than
Ridge and 440 to 480 MW worse than LightGBM. The four test folds were
inspected by earlier studies, so the comparison is exploratory. Overlapping
multi-hour targets and long-range dependence make the bootstrap intervals
approximate. Double seasonal results rest on mostly unconverged fits selected
by the fallback rule, and 4 of 12 SARIMAX primary fits did not converge.

### Evidence

Fit bundles, predictions, logs, `selection.json` and the score tables are kept
outside Git under
`results/classical_campaign/evidence-de0aed50f30518574768fdec0b6084be907a923e/classical_campaign_20261206T113836121788Z/`.
The `score/` directory holds `overall.csv`, `slices.csv`,
`paired_vs_naive.csv`, `probabilistic_sarimax.csv`, `fits.csv`,
`development.csv`, `neural_context.csv` and `score.json`. Scoring used the
tuned reference predictions with SHA-256 `4142228a…f6ee009`.
