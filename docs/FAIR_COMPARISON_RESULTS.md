# Tuned Ridge and LightGBM comparison

The full campaign completed on 4 December 2026 in an ARM64 Linux VM with two
CPU threads and the frozen Python 3.12 core environment. The common no-weather
features, chronological development selection and four expanding primary folds
follow the [comparison protocol](FAIR_MODEL_COMPARISON_PROTOCOL.md).
Each metric uses identical origin, horizon and fold keys for both models,
with repaired demand targets excluded.

## Paired primary results

MAE and RMSE are in MW. The primary folds cover July 2024 through June 2026.

| Horizon | Paired targets | Ridge MAE | LightGBM MAE | Ridge RMSE | LightGBM RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 h | 17,492 | 307.84 | 321.54 | 420.13 | 435.84 |
| 24 h | 17,400 | 2,251.32 | 2,189.56 | 3,150.35 | 3,158.84 |
| 48 h | 17,304 | 3,251.07 | 3,162.16 | 4,371.90 | 4,409.43 |
| 168 h | 16,824 | 4,184.99 | 3,932.32 | 5,504.86 | 5,276.05 |

Ridge had lower MAE at 1 hour. LightGBM had lower MAE at 24, 48 and 168 hours.
Ridge had lower RMSE at 1, 24 and 48 hours, and LightGBM had lower RMSE at
168 hours.

The paired moving-block bootstrap used 7-day blocks for the intervals below.
The difference is Ridge MAE minus LightGBM MAE. These are pointwise intervals
for four previously inspected historical folds. The full archive includes
14- and 28-day sensitivity estimates.

| Horizon | MAE difference (MW) | 95% interval (MW) |
| ---: | ---: | ---: |
| 1 h | -13.70 | [-21.67, -6.67] |
| 24 h | 61.76 | [10.95, 104.47] |
| 48 h | 88.91 | [4.68, 201.11] |
| 168 h | 252.67 | [78.78, 424.28] |

## Execution and provenance

- Source commit `b7e234747a791da85e25c68d62451c811f81df21`
- Processed snapshot SHA-256 `1e3acfa6c4070d0dc69d6a2d854964f09afc42b3291221fda646c606249ca5ab`
- Lockfile SHA-256 `cdb4de095c4cf2f0de947f0fe6258f49b96d4d1fdff082566fca2d6af07ab2c8`
- Reference fingerprints in [the approved reference configuration](../configs/approved_fair_reference.json)
- Scientific configuration SHA-256 `5418e81fa00a9930248d2f1a25166eed826fc139bad06f36fc54a4e3fa805d09`

The no-fit preflight verified all inputs and persistent storage passed write,
fsync and readback. The campaign performed 204 search fits and 32 primary fits.
Supervised wall time was 568.13 s and sampled peak
process-tree RSS was 887.39 MiB.
Ridge search took 37.98 s and
LightGBM search took 464.50 s.

The campaign's inspection validated the fit bundles, required artifacts and
completion marker. The following commands inspect and export a retained run
from the repository root in the locked environment.

```sh
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.fair_campaign inspect --run-dir "$RUN_DIR"
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.fair_campaign export --run-dir "$RUN_DIR" --destination "$EXPORT_DIR"
```

Local evidence is stored outside Git under `results/scratch/gridcast-closeout/vm-b7e2347/evidence/`.
The run directory is `fair_campaign_20261203T233545447613Z/`. The lightweight archive is
`export/fair_campaign_20261203T233545447613Z_provenance.zip` with SHA-256
`cbfd9c098118766a91a90fed626c17216e07dca4757711411e88080750f288a3`. All 494 archive entries
listed in its export manifest matched their SHA-256 values.
