# Prospective weather window

| Item | Status |
| --- | --- |
| Protocol freeze (`configs/prospective_weather_window.json`, v1.0) | **COMPLETED** 7 December 2026 |
| Protocol amendment v1.1: 15-minute polling | **COMPLETED** 12 December 2026 |
| Protocol amendment v1.2: cloud availability logger | **COMPLETED** 19 December 2026; runs once merged into `main` |
| Forecast collector, tests and schedule | **COMPLETED** 7 December 2026; collecting |
| Evaluation window, 1 January to 31 December 2027 | **PENDING**: opens 1 January 2027 |
| Evaluation runner | **PENDING**: to be written and frozen before the demand download |
| EIA-930 download and single evaluation run | **PENDING**: not before 1 March 2028 |

No 2027 demand exists yet, and none may be examined before the evaluation run.

## Questions

This window serves two open items with one unseen year of data:

1. **Priority 4.** Do forecasts that were genuinely issued and public before
   each forecast origin improve the tuned no-weather Ridge and LightGBM models?
   The [archive audit](WEATHER_ARCHIVE_AUDIT.md) found no authentic issued
   forecasts for the four historical folds.
2. **168-hour intervals.** Do 168-hour 90% intervals reach nominal coverage
   within 2 percentage points? The
   [interval study](INTERVAL_VALIDATION_REPORT.md#later-window-audit-5-december-2026)
   found no untouched window that could test this.

## Frozen protocol

Version 1.0 of `configs/prospective_weather_window.json` was committed before
any 2027 forecast was issued and before any 2027 demand exists. A test pins
its SHA-256. Any change needs a new version with a dated reason, made before
the demand download.

Version 1.1, dated 12 December 2026, changes only the polling interval, from 60
to 15 minutes. It was made before the window opened. `amendment_log` in the
protocol records the reason and the previous hash.

Version 1.2, dated 19 December 2026, adds a second observer of publication
times: polls by the cloud availability logger count as observations, and the
earliest poll by either observer sets `available_at`. The assumed lag and every
evaluation rule are unchanged.

### Window and demand

- **Origins:** 1 January 2027 00:00 UTC to 1 January 2028 00:00 UTC, with
  targets before 1 January 2028. Horizons 1, 24, 48 and 168 hours.
- **Folds:** four calendar quarters, `w1` to `w4`. Each fold refits every
  model on all eligible rows before its start, with parameters fixed inside
  the fold.
- **Demand:** a new EIA-930 Region_TEX workbook downloaded no earlier than
  1 March 2028, so that revisions to late-2027 hours can settle. Repaired
  targets are excluded from scoring, as in the primary benchmark.
- **Embargo:** no EIA-930 demand timestamped on or after 1 January 2027 is
  downloaded, loaded, plotted or summarized before the evaluation run, except
  automated checks that report only row counts and missing hours.

### Weather

- **Provider:** Open-Meteo Single Runs API, CC BY 4.0. The free API is used for
  non-commercial research, as confirmed by the user on 7 December 2026.
  Attribution: weather data by Open-Meteo.com.
- **Models:** ECMWF IFS (`ecmwf_ifs`, primary) and NOAA GFS 0.13°
  (`ncep_gfs013`, secondary), every 6-hour run.
- **Variables and sites:** temperature, relative humidity and wind speed at
  the seven fixed load-centre points of the existing design. Features are the
  weighted site mean plus the cross-site temperature minimum and maximum, as
  hour-ending means within each run.
- **Run lengths:** IFS 00 and 12 UTC runs have 360 hourly values and 06 and 18
  UTC runs have 144. GFS runs have 384. A 168-hour target therefore uses the
  latest usable run that reaches it.

### Publication time

The provider's API identifies runs only by initialization time, and its
metadata reports the availability of the latest run only. The collector
therefore records its own evidence:

- **Observed:** `available_at` is the first collector poll at which the
  metadata reported the run as latest. This is an upper bound on the true
  publication time.
- **Assumed:** for a run never observed as latest, `available_at` is
  initialization plus 12 hours.
- The provider's own reported availability time is logged at every poll but
  never used as `available_at`.

A run is usable at an origin if its `available_at` is at or before the origin.
Secondary analyses use only observed availability and assumed lags of 6, 8
and 24 hours.

### Comparison

- **Models:** the candidates selected in the
  [tuned comparison](FAIR_COMPARISON_RESULTS.md): Ridge r02, r03, r04 and r04,
  and LightGBM l02, l09, l09 and l09 at 1, 24, 48 and 168 hours. The protocol
  pins the SHA-256 of the candidate definitions and of the selection record.
- **Regimes:** `none` is the matched no-weather design of the tuned study.
  `issued` adds the issued IFS features at the target hour from the latest
  usable run, through `gridcast.features.available_weather` in issued mode.
- **Training weather:** issued runs from 12 May 2026 06 UTC, when IFS Cycle
  50R1 began, under the primary availability rule. Runs before the collector
  started use the assumed lag, and this is reported.
- **Matched keys:** both regimes are scored on identical `(fold, origin,
  horizon)` keys with a non-repaired target and a usable IFS run.
- **Decision rule:** a weather benefit is reported for a model and horizon only
  if the 95% interval of the issued-minus-none MAE difference lies below zero
  for paired 7-, 14- and 28-day moving-block bootstraps (500 replicates,
  seed 0).
- **Completeness:** if fewer than 90% of window origins at a horizon have a
  usable IFS run, that horizon is reported as incomplete and no benefit is
  claimed.

### 168-hour intervals

The static conformal 90% intervals of the October 2026 benchmark, recalibrated
before each fold, and every 168-hour policy in
`configs/interval_validation_selection_2026-10.json` are scored in the `none`
regime. The gate is pooled 90% coverage within 0.02 of 0.90, with the 14-day
block bootstrap standard error reported.

## Collector

`gridcast.experiments.weather_collector` runs every 15 minutes as the user
launchd agent `com.gridcast.weather-collector`. Each poll:

1. reads the metadata of both models and appends it to `availability.jsonl`
2. fetches the latest run if it is not stored
3. backfills up to four missed runs per model, newest first, back to
   12 May 2026 06 UTC

Each response is checked for seven sites, the expected number of hours and
non-null values for every variable. Usable responses are stored
gzip-compressed with the SHA-256 of the uncompressed bytes. Failures go to
`errors.jsonl`. If the provider cannot be reached, the poll stops after one
request and is logged as offline. A run whose response arrives but fails the
checks is retried after 6 hours and marked unavailable after three failures, so
it cannot block backfill. A lock prevents overlapping polls. Collection stops
on 1 January 2028.

Polls need the Mac to be awake and online. launchd merges times missed during
sleep into one run on wake, but that can be a brief background wake without a
network connection. Runs that appear and are superseded in the meantime are
backfilled with assumed availability. `status` reports offline polls and how
many runs are observed, assumed, unavailable and missing.

### Cloud availability logger

To observe runs published while the Mac sleeps, the GitHub Actions workflow
`.github/workflows/weather-availability-log.yml` runs
`scripts/log_weather_availability.py` at minutes 7, 22, 37 and 52 of every hour.
It makes the same two metadata requests as a collector poll, downloads no
forecasts, and commits one row per model to `availability/<date>.jsonl` on the
orphan branch `weather-availability-log`. Failed requests are kept as rows
with `metadata_error`.

`sync-cloud` fetches that branch and copies its rows to
`results/prospective_weather/cloud_availability.jsonl`. `availability` then
uses the earliest poll by either observer and records which one it was in
`observed_by`. `status` reports the number of cloud rows, the time since the
last one, and how many runs the cloud logger saw first.

Limits:

- Scheduled workflows run only from the default branch, so the logger starts
  once it is merged into `main`.
- GitHub may start scheduled runs late or skip them under load. Each row keeps
  the real request time, so a late run only delays the observation.
- GitHub disables scheduled workflows in a public repository after 60 days
  without repository activity. Whether the logger's own commits count is not
  verified, so check `hours_since_last_poll` in `status` after syncing.

All output is outside Git, under `results/prospective_weather/`. The first 18
runs averaged about 12 KB each when compressed. With backfill from May 2026 and
both models, about 4,800 runs, the full collection should stay near 60 MB.

### Findings on 7 December 2026

- `ncep_gfs025` returned only null values from the Single Runs API for every
  run requested, so the secondary model is `ncep_gfs013`. It returned complete
  runs for all three variables back to 12 May 2026. The collector rejects
  responses in which any variable has no values.
- Provider-reported lags from initialization to availability were 6.2 hours
  for IFS and 5.7 hours for GFS 0.13° on the first polls.
- The first launchd poll exited cleanly.
- The agent first used a 3,600-second interval, which launchd counts in awake
  time only, so polls lagged by up to an hour after each sleep. It now uses a
  fixed minute past each hour.
- Two polls during background wake-ups without a network connection failed
  to resolve the provider's host name; nothing was stored and the runs were
  backfilled later.
- The GFS 0.13° run of 30 November 2026 12 UTC returned only null values.

### Findings on 12 December 2026

- 76 of the first 130 polls could not resolve the provider's host name,
  including all 24 on 10 December. The fixed-minute schedule did not prevent
  this, because background wakes used up the scheduled polls while offline.
- Publication times were observed for 16 of 23 IFS runs and 14 of 23 GFS runs.
  The longest observed lag was 10.6 hours, below the assumed 12 hours.
- Seven GFS 0.13° runs had no data in the archive and were still unavailable
  when requested again.
- Polling every 15 minutes records more observed times while the Mac is awake.
  It cannot help when the Mac is offline for a whole run cycle.

### Findings on 19 December 2026

- Backfill was complete: 883 of 884 IFS runs and 871 of 884 GFS runs were
  stored, the rest unavailable at the provider. The archive was about 21 MB.
- From 12 to 18 December, publication times were observed for 22 of 27 runs
  per model. Four of the five IFS misses were 18 UTC runs, published around
  00 to 03 UTC while the Mac slept. This led to the cloud logger.
- Over half of each day's polls since 14 December were offline background
  wakes.

## Commands

```sh
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.weather_collector          # plan, no network
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.weather_collector poll     # one collection cycle
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.weather_collector status   # observed, assumed and missing runs
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.weather_collector sync-cloud   # copy the cloud logger's rows
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.weather_collector archive --model ecmwf_ifs [--strict]
scripts/install_weather_collector.sh             # install or reinstall the agent
scripts/install_weather_collector.sh uninstall   # remove it
```

## Before the evaluation run

- Run `sync-cloud`, then `status`, regularly. Missed runs reduce observed coverage but not
  completeness, because the archive keeps runs.
- Write the evaluation runner and freeze it in a protocol amendment, using only
  pre-2027 demand for its tests.
- Run `sync-cloud` once more after the window closes, before building the
  archive.
- After 1 March 2028, download the workbook, record its hashes and run the
  evaluation once.
