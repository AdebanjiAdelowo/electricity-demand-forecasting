# GridCast

Electricity-demand forecasting on hourly ERCOT data, with chronological
backtesting, quantile forecasts, conformal intervals and a small experiment
on physically feasible synthetic energy time series.

## Forecasting

The project processes EIA-930 TEX hourly demand in MW on an explicit UTC grid.
Calendar features use America/Chicago local time and account for daylight
saving transitions. Causal demand cleaning flags repaired targets for
exclusion from evaluation. Forecast features use observed demand through the
origin, deterministic calendar information and separately labelled weather
information regimes.

Implemented models include persistence, daily and weekly seasonal naive,
seasonal profiles, Ridge, LightGBM, double seasonal Holt–Winters, SARIMAX,
and optional PyTorch GRU, TCN and N-BEATS-style networks. The core comparison
below uses five existing models without weather, evaluated on the same
four expanding test folds covering July 2024 through June 2026.

| Model | 1h MAE (MW) | 24h MAE (MW) | 48h MAE (MW) | 168h MAE (MW) |
|---|---:|---:|---:|---:|
| Persistence | 1551.89 | 2443.70 | 3593.78 | 4802.12 |
| Daily seasonal naive | 2446.13 | 2443.70 | 3593.78 | 4802.12 |
| Weekly seasonal naive | 4786.23 | 4796.07 | 4810.00 | 4802.12 |
| Ridge | 313.17 | 2234.26 | 3194.42 | 4136.95 |
| LightGBM | 329.67 | 2319.03 | 3367.39 | 4088.59 |

The [forecasting report](docs/FORECASTING_BENCHMARK_REPORT.md) explains
splits, fingerprints, metric definitions, uncertainty intervals and seasonal
error slices. Static conformal intervals undercovered at longer horizons;
nominal coverage is not guaranteed for changing, dependent demand.

### Tuned Ridge and LightGBM

A matched-feature, no-weather study selected candidates on chronological
development blocks and compared both models on identical forecast targets.
Ridge had lower MAE at 1 hour, and LightGBM had lower MAE at 24, 48 and 168 hours.
MAE and RMSE are in MW.

| Horizon | Paired targets | Ridge MAE | LightGBM MAE | Ridge RMSE | LightGBM RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 h | 17,492 | 307.84 | 321.54 | 420.13 | 435.84 |
| 24 h | 17,400 | 2,251.32 | 2,189.56 | 3,150.35 | 3,158.84 |
| 48 h | 17,304 | 3,251.07 | 3,162.16 | 4,371.90 | 4,409.43 |
| 168 h | 16,824 | 4,184.99 | 3,932.32 | 5,504.86 | 5,276.05 |

The [tuned comparison report](docs/FAIR_COMPARISON_RESULTS.md) gives the
paired uncertainty estimates, runtime and reproducibility details.

### No-weather TCN and N-BEATS-style networks

A frozen protocol (`configs/neural_comparison.json`) defines a matched
no-weather comparison of a TCN and a generic-basis N-BEATS-style network. Both
use width 32, two layers or blocks, a 168-hour lookback, pinball loss with
median point forecasts, seeds 0, 1 and 2, and at most 20 epochs. Early stopping
uses only each fold's validation period. Scoring uses the same four folds and
the `(fold, origin, horizon)` keys shared by every fit. With kernel 3 and
dilations 1 and 2, the TCN's convolutions see the last 13 hours; the full
window enters through level normalization. The
[neural comparison](docs/NEURAL_COMPARISON.md) document gives the rules,
resource caps and commands. Running the module without arguments prints the
24-fit plan and fits nothing.

All 24 fits ran on two Linux CPU threads and were scored on the same paired
targets as the tuned models. The table gives MAE in MW as the mean over three
seeds, with the seed standard deviation in brackets. Neither network matched
the tuned models at 1 hour. Half of the fits reached the 20-epoch limit, and
the folds were inspected by earlier studies, so the comparison is exploratory.

| Horizon | N-BEATS-style | TCN | Ridge | LightGBM |
| ---: | ---: | ---: | ---: | ---: |
| 1 h | 684.8 (30.6) | 577.1 (34.9) | 307.8 | 321.5 |
| 24 h | 2,290.3 (28.9) | 2,276.4 (16.9) | 2,251.3 | 2,189.6 |
| 48 h | 3,235.1 (30.8) | 3,250.8 (9.1) | 3,251.1 | 3,162.2 |
| 168 h | 3,965.3 (25.3) | 4,227.9 (30.0) | 4,185.0 | 3,932.3 |

```sh
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.neural_campaign
```

### SARIMAX and seasonal smoothing

A second frozen protocol (`configs/classical_comparison.json`) tunes six
SARIMAX candidates, double seasonal Holt-Winters with periods 24 and 168 over
1-, 2- and 4-year fitting spans, and a separate single-season damped
Holt-Winters comparator. Candidates are selected on the same development
blocks as the tuned Ridge and LightGBM study and scored on the same paired
targets. Filter states use only observations up to each forecast origin, and
every fit checks its forecasts against the library implementation.

All 61 fits completed. The table gives MAE in MW. SARIMAX came within 20 MW
of Ridge at 1 hour and matched it at 48 hours, but no classical model beat the
better tuned model at any horizon. A single-season Holt-Winters model was worse
than daily naive beyond 1 hour.

| Horizon | SARIMAX | Double seasonal HW | Single-season HW | Ridge | LightGBM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 h | 327.7 | 465.3 | 588.5 | 307.8 | 321.5 |
| 24 h | 2,315.5 | 2,260.0 | 4,799.2 | 2,251.3 | 2,189.6 |
| 48 h | 3,250.4 | 3,205.5 | 5,617.7 | 3,251.1 | 3,162.2 |
| 168 h | 4,412.7 | 4,376.4 | 6,424.5 | 4,185.0 | 3,932.3 |

Most double seasonal fits stopped at their iteration limit, and 4 of 12
SARIMAX test fits did not converge; these fits are kept and flagged. The
[classical comparison](docs/CLASSICAL_COMPARISON.md) gives selection,
convergence, paired seasonal-naive comparisons and SARIMAX interval coverage.

```sh
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.classical_campaign
```

Saved row-level forecasts include issue time, target time and observed EIA
demand. A [reviewed compact export](results/prediction_exports/20261012T163902Z/README.md)
contains good, median-ranked and poor seven-day examples for Ridge and
LightGBM at all four horizons. Its metric table independently reproduces
MAE and RMSE for all five primary models before selecting examples. The
examples are selected after evaluation and do not estimate average skill.

```sh
PYTHONPATH=src MPLCONFIGDIR=results/scratch/matplotlib \
  .venv/bin/python -m gridcast.experiments.export_predictions
```

Re-export requires the original prediction directory recorded in the manifest.
The compact export can be verified against the committed ERCOT snapshot from a
fresh checkout. The Ridge 24-hour MAEs for the good, median-ranked and poor
examples are 903.71, 2,002.78 and 7,036.82 MW, respectively.

```sh
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.check_results \
  --prediction-export results/prediction_exports/20261012T163902Z
```

With the full local archives present, use the same command without
`--prediction-export` to check the historical evidence packages.

The [weather and uncertainty study](docs/WEATHER_UNCERTAINTY_REPORT.md) adds
explicit forecast-publication gating, labelled historical/oracle weather
controls, residual-drift diagnostics and timestamp-aware online calibration.
At 168 hours, rolling calibration raised Ridge's measured 90% coverage from
82.81% to 88.62% with wider intervals. The adaptive variant performed worse
at long horizons. The validated no-weather point benchmark remains primary.

```sh
PYTHONPATH=src GRIDCAST_JOBS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MPLCONFIGDIR=results/scratch/matplotlib \
  .venv/bin/python -m gridcast.experiments.weather_uncertainty
```

## Synthetic energy experiment

The [five-bus experiment](experiments/physics_informed_synthetic_energy)
fits a Gaussian PCA model to simulated daily load and renewable windows.
It compares identical raw samples, bound clipping and an explicit
post-generation AC feasibility correction. A balanced radial solver supplies
voltages, current loading and nodal residuals; selected states are checked
independently with pandapower.

Across three sampling seeds, whole-day operating feasibility rose from 85.68%
after bound clipping to 100% after network correction. Correction reduced
diversity and did not improve the held-out simulated forecasting proxy.
This is a small simulated-network experiment with post-processing, not
physics-informed neural training or real operational energy data.
The [scientific report](docs/PHYSICS_INFORMED_SYNTHETIC_ENERGY_REPORT.md)
contains equations, quantitative comparisons, figures and limitations.

## Installation

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/) are required.
Use the repository-specific environment and lockfile:

```sh
uv sync --locked --extra dev --extra physics
```

Optional extras are `deep` (PyTorch), `serve` (API/dashboard), and `copilot`.
Add only the extras needed for the chosen task. No CUDA-only package is
required by the default environment. The documented experiment uses CPU.

## Data preparation

The fixed processed snapshot is `data/processed/ercot_hourly.parquet`, with
provenance in `data/processed/manifest.json`. The independent benchmark also
requires `data/raw/Region_TEX.xlsx` to reconstruct and verify demand cleaning.
Keep raw files outside Git. Obtain them through the implemented source loader:

```sh
# Downloads public demand and weather; rebuilds the processed snapshot.
PYTHONPATH=src .venv/bin/python -m gridcast.cli data
```

This rebuild command changes the dataset fingerprint. Retain an existing
snapshot when reproducing published numbers. Demand comes from the
[EIA Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/).
Weather attribution and source URLs are recorded in the manifest.
No real forecasting data are replaced with synthetic observations.

## Reproduce the experiments

Run from the repository root:

```sh
PYTHONPATH=src GRIDCAST_JOBS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MPLCONFIGDIR=results/scratch/matplotlib \
  .venv/bin/python -m gridcast.experiments.revalidate

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MPLCONFIGDIR=results/scratch/matplotlib \
  .venv/bin/python -m experiments.physics_informed_synthetic_energy.run

PYTHONPATH=src .venv/bin/python -m gridcast.experiments.check_results
```

Each runner creates a new timestamped results directory. It saves configuration,
random seeds, package versions, source and dataset hashes, device, timing,
predictions or network states, and quantitative tables. The physics runner
also saves PNG/SVG figures and captions. Generated outputs are excluded from
Git; the reports retain measured results and identify their local evidence.

## Tests

For all optional test paths, install the additional dependencies:

```sh
uv sync --locked --extra dev --extra physics --extra deep --extra serve --extra copilot
make test
make lint
```

Tests use deterministic synthetic fixtures, CPU and no network. Neural and
other tests run in separate Python processes because the combined PyTorch/
LightGBM test process stalled on the tested macOS environment. The suite
checks temporal leakage, DST, training boundaries, forecasting behaviour,
metrics, physical equations, operating limits, independent solver agreement,
generator shapes, deterministic sampling and failure handling.

## Limitations and research directions

ERCOT observations are revised historical data, without point-in-time revision
archives or telemetry publication-delay modelling. Future observed-weather
oracle results cannot be treated as operational forecasts. Seven-day forecast
weather also falls short of the assumed publication delay at the 168-hour
horizon. The no-weather benchmark uses demand history and calendar information. In
the [interval study](docs/INTERVAL_VALIDATION_REPORT.md), no 168-hour
candidate passed the development coverage gate. The static 90% intervals
covered 82.81% of eligible Ridge targets and 86.41% of LightGBM targets.
An audit of the snapshot's later months found no untouched window that could
test this gate. Targets from 1 to 7 July 2026 entered pooled benchmark scores.
On the inspected folds, 55-day coverage at 168 hours ranged from 61% to 97%,
so a two-month window cannot resolve a 2-point coverage tolerance. A
prospective, preregistered window of at least a year is required.
An [audit of the Open-Meteo Single Runs archive](docs/WEATHER_ARCHIVE_AUDIT.md)
found archived forecast runs for most models only from 2 April 2026. Earlier
ECMWF IFS runs are labelled hindcasts, and historical publication times are
not recorded, so the archive cannot supply issue-available weather for the
four test folds.

The illustrative feeder does not represent a deployed grid, unbalanced
three-phase behaviour or network contingencies. Its reference process rejects
infeasible simulated days. Gaussian generation does not enforce daylight
renewable availability. Correction improves the stated constraints without
establishing privacy, real-data fidelity or operational utility. Useful next
steps include a published feeder, resource-aware renewable bounds, independent
training replications and a matched training-penalty experiment.
