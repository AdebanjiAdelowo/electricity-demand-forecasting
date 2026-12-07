# Weather forecast archive audit

**Outcome: NO-GO** for a weather-feature comparison on the four primary folds.
A narrow exploratory subset exists only inside the last fold; see
[Recommendation](#recommendation). No full download, model run or feature
build was made.

This audit is Priority 4 of
[the experiment plan](NEXT_EXPERIMENTS.md#priority-4-authentic-issue-available-weather).
The question is whether a forecast archive provides forecasts that were
genuinely issued and publicly available before each forecast origin, across
the folds used by the other studies. The first candidate audited is
Open-Meteo's Single Runs API.

## Method

On 5 December 2026, `gridcast.experiments.weather_archive_audit` sent 19 small
requests and stored every raw response with its URL, HTTP status, size,
SHA-256 and fetch time. The total was 217,454 bytes, under the 5 MiB budget.
The requests probed archive boundaries, fold coverage, run cycles, a repeat
fetch and the provider's metadata API. They used the Dallas-Fort Worth site
and, for the storage measurement, all seven weather sites and the three
weather variables of the existing design. Documentation claims were read from
the provider's own pages:

- the [Single Runs API](https://open-meteo.com/en/docs/single-runs-api)
- [model updates](https://open-meteo.com/en/docs/model-updates)
- the [licence](https://open-meteo.com/en/licence)
- the [terms](https://open-meteo.com/en/terms)
- [pricing](https://open-meteo.com/en/pricing)

Evidence (outside Git): `results/weather_archive_audit/20261205T235008Z/`,
`manifest.json` SHA-256 `42d0a160103a796df0bcdc8a175a2c9a05a8413c056b44f8842126c08df7c530`.

```sh
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.weather_archive_audit            # plan, no network
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.weather_archive_audit fetch      # about 0.2 MB
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.weather_archive_audit summarize --run-dir "$RUN_DIR"
```

## Findings

### Archive coverage

The documentation states that ECMWF IFS HRES single runs are available from
14 March 2024 and that "all other models" are archived from 2 April 2026. It
describes the IFS entries from 14 March 2024 as "IFS Cycle 49R1 hindcasts",
and says runs from 12 May 2026 06 UTC use Cycle 50R1.

The responses matched these boundaries:

| Request | Result |
| --- | --- |
| IFS, run 13 March 2024 00 UTC | refused: "The requested model run is not available" |
| IFS, run 14 March 2024 00 UTC | served, 192 hours |
| IFS, runs at the start of each test fold (1 July 2024, 1 January 2025, 1 July 2025 12 UTC, 1 January 2026) | served, 192 hours each, no missing values |
| IFS, run 15 May 2026 00 UTC | served |
| IFS, run 1 January 2025 03 UTC (off-cycle) | refused |
| `gfs_seamless`, runs 1 July 2025 and 1 April 2026 | refused; the error names `ncep_hrrr_conus`, the model the seamless selection resolves to for Texas |
| `gfs_seamless`, runs 2 April 2026 and 1 June 2026 | served |

**Interpretation.** The only archive covering the first three folds and
the start of the fourth is the IFS series, which the provider labels as
hindcasts. A hindcast is a forecast recomputed later; it is not the forecast
that was issued at the time. Neither the documentation nor the responses state
when real-time archiving of IFS began, or whether IFS runs between 2 April and
12 May 2026 are archived operational runs or hindcasts. For every other model,
real-time archiving starts on 2 April 2026, 90 days before the end of the last
fold.

### Initialization versus availability

The API selects a run by its initialization time only. The documentation
states that availability typically lags initialization by 4 to 6 hours for
global models and 1 to 3 hours for regional models. The responses carry no
run identifier, initialization time or availability time; only the request
parameter identifies the run.

The metadata API reports availability for the latest run only:

| Model | Latest initialization (UTC) | Availability (UTC) | Lag |
| --- | --- | --- | ---: |
| `ecmwf_ifs` | 5 Dec 2026 12:00 | 18:33 | 6.6 h |
| `ecmwf_ifs025` | 5 Dec 2026 12:00 | 19:42 | 7.7 h |
| `ncep_gfs013` | 5 Dec 2026 18:00 | 23:37 | 5.6 h |
| `ncep_gfs025` | 5 Dec 2026 12:00 | 19:26 | 7.4 h |

No record shows when an archived run became publicly available. Availability
for historical runs can only be assumed from a latency rule, not verified. The
observed lags already exceed the documented 4 to 6 hours for three of the four models.

### Horizon coverage

Served runs returned the requested lengths without missing values: 360 hours
for IFS and 384 hours for `gfs_seamless` at all seven sites. A 168-hour target
with a 12-hour availability allowance and a 6-hour run cycle needs about 186
hours of lead time, so length is not a constraint.

### Revisions

The documentation does not say whether an archived run can change. Two
fetches of the IFS run of 1 July 2024, 11 seconds apart, returned identical
forecast values; only the server's `generationtime_ms` differed. This shows
short-term stability, not the absence of later reprocessing. The terms also
disclaim accuracy and availability and allow the terms to change without
notice.

### Licence and terms

- API data are licensed under CC BY 4.0, with attribution such as "Weather
  data by Open-Meteo.com" and a link to the licence. Researchers are asked,
  not required, to cite Zippenfenig (2023), doi:10.5281/ZENODO.7970649.
- The free API may be used only for non-commercial purposes, within 10,000
  calls per day, 5,000 per hour and 600 per minute. "Public research conducted
  at public institutions" is listed as non-commercial and "undisclosed
  research at commercial entities" as commercial. Other research settings are
  not addressed, so the user must confirm which category applies before any
  acquisition.
- The pricing table marks the Single Runs API as available on the free tier.
  A pricing FAQ line says historical APIs need a paid plan; it does not name
  Single Runs, so the two statements are not fully consistent.
- The pages do not address storing archives. CC BY 4.0 permits copying and
  redistribution with attribution. The upstream services (ECMWF, NOAA and
  others) are listed with their own licences, which this audit did not
  verify.

## Storage estimate

Measured response sizes for one run at all seven sites with the three
variables:

- IFS: 82,171 bytes of JSON for 360 hours and 7,560 values
- `gfs_seamless`: 88,647 bytes for 384 hours and 8,064 values

That is about 11 bytes per value as JSON, or 4 bytes as float32.

| Acquisition | Runs | JSON | float32 values |
| --- | ---: | ---: | ---: |
| Common-key subset: IFS and `gfs_seamless`, 4 runs a day, 2 April to 30 June 2026 | 720 | about 62 MB | about 23 MB |
| IFS hindcast span, 4 runs a day, 14 March 2024 to 30 June 2026 | 3,352 | about 275 MB | about 101 MB |
| Prospective archive, per model and year, 4 runs a day | 1,460 | about 125 MB | about 45 MB |

Every option is below the 500 MB approval threshold, but acquisition still
needs approval under this plan. The pricing FAQ counts a request covering more
than two weeks or more than ten variables at one location as more than one
call. A seven-site, 15-day request may therefore count as about 7.5 calls. The
subset would use about 5,400 call units, under one day's free limit. The
hindcast span would use about 25,000, spread over at least three days. The
counting rule is the provider's FAQ and was not verified by measurement.

## Recommendation

**No-go for the four primary folds.** Authentic issued forecasts do not exist
in this archive for folds 1 to 3, or for the first three months of fold 4.
Using the IFS hindcasts would be the "hindcasts mistaken for issued forecasts"
leakage risk named in the plan. The archive also cannot document historical
availability times.

**Common-key subset, if pursued.** The subset is fold `test4` only, with
origins from 2 April 2026 12:00 UTC (the first archived run plus a 12-hour
availability allowance) to 30 June 2026 23:00 UTC. Targets must fall before
1 July 2026 and must not be repaired. A run is usable at an origin only if its
initialization is at least 12 hours earlier; the observed lags are 5.6 to 7.7
hours. Latency sensitivity would repeat this at 6, 8 and 24 hours.

That gives 2,148, 2,125, 2,101 and 1,981 origins at 1, 24, 48 and 168
hours before repaired targets are excluded. This is about 12% of the primary
matched keys, all in one spring quarter. Every comparator, including the no-weather models, would be scored on
the same subset, and the full no-weather benchmark stays unchanged. No
authentic forecasts exist for training or validation periods, so models would
learn weather effects from observations or hindcasts. That distribution
mismatch would have to be reported. The subset is too small and too
season-specific to show a weather benefit, so it is a feasibility exercise,
not evidence.

**What would resolve it.** The usable forecast archive grows from 2 April 2026.
A pre-registered later evaluation window would combine authentic issued runs
with demand data that have not been examined. It needs a fresh EIA download,
which is a protocol change requiring approval. This is the same requirement as
the [168-hour interval evidence gap](INTERVAL_VALIDATION_REPORT.md#later-window-audit-5-december-2026),
so both gaps could share one prospective window. A provider with documented
publication times for historical runs, such as an operational archive with
issue-time metadata, would remove the latency assumption. No such provider was
audited here.

**Not done.** No full download, paid API, cloud provisioning or weather-feature
model run.
