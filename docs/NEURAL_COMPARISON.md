# No-weather TCN and N-BEATS-style comparison

| Item | Status |
| --- | --- |
| Development smoke (one TCN fit) | **COMPLETED**, re-verified 5 December 2026 |
| Protocol freeze, runner, scorer and tests | **COMPLETED** at `4fb60739f23ce296b85a4222f3a503c4f6429721` |
| Local no-fit preflight | **COMPLETED**; blocked by design on macOS |
| Linux environment build and Linux preflight | **COMPLETED** 5 December 2026 (approved); preflight READY |
| 24-fit primary comparison | **COMPLETED** 5 December 2026 under protocol v1.2: 24 of 24 fits, full coverage |

All 24 fits completed in one uninterrupted run and were scored on matched
keys. See [Results](#results).

## Development smoke verification

The saved smoke at `results/neural_benchmarks/20261203T232032Z/` (outside Git)
was re-checked on 5 December 2026 without refitting.

- `run.json` records clean source `d92713dc65ef4b8a3d99355ab19aec63b00a4baf`,
  processed snapshot SHA-256 `1e3acfa6…a5ab`, torch 2.14.1, a TCN with width 32,
  two layers, a 168-hour lookback, seed 0, one epoch and pinball loss.
- `metrics.csv` SHA-256 `1b97a77a9f01ed2427214614b9e8b013fd072893a48ac956523d509f62ec067b`
  matches the documented value.
- Recomputing MAE and RMSE from `predictions.parquet` (SHA-256 `19b40e82…e4dc`,
  17,472 rows, all point forecasts finite) reproduces every value in `metrics.csv`
  exactly. Scored targets: 335, 312, 288 and 168 at 1, 24, 48 and 168 hours.
- `dev1.pt` SHA-256 is `04373f9e…abb6`; the training history has one epoch
  (train pinball 0.1079, validation 0.0767).
- The three empty sibling directories (`20261203T231946Z`, `…232002Z`,
  `…232021Z`) are the documented two-thread macOS attempts that crashed before
  writing output.

The smoke measures runner execution only. Its MAE near 9,000 MW reflects one
epoch on 14 days of training data and says nothing about the full comparison.
No newer neural run exists in `results/`, in the Git history or in the
retained Linux campaign evidence.

## Frozen protocol

Version 1 of `configs/neural_comparison.json` (SHA-256 `31f49659…f2a`) was
committed in `4fb6073` before any primary neural fit. Version 1.1, SHA-256
`a944f9e7fe54f876819af95d06efd0ac8ef01e7b0f1ad7301326116a73909475`, raises
only the wall-time cap from 7,200 s to 14,400 s, at the user's request on
5 December 2026, still before any primary fit. Version 1.2, SHA-256
`3e0cc29f1d3e5012afa0f013560728df615fb2dc21566e434b06c4b18f6c0f29`, lowers only
the process-tree RSS cap from 4,096 MiB to 3,584 MiB, at the user's request after
the memory admission gate blocked the first launch, also before any primary fit.
A test pins the current hash,
and `protocol_problems` checks every rule against the executing code. Any rule
change requires a new protocol version.

- **Features.** No weather. The past input is demand divided by the level (the
  mean of the 168 hours ending at the origin) plus hour, weekday and off-day
  encodings. The future input is calendar information for each target hour.
  Windows end at the origin hour. Input rows stop before 1 July 2026, so the
  later months of the snapshot are never loaded.
- **Architectures.** TCN with width 32, two residual blocks, kernel 3,
  dilations 1 and 2, and dropout 0.1. Generic-basis N-BEATS-style network with
  width 32, two blocks and three fully connected layers per block.
- **Loss and point forecast.** Mean pinball loss over nine quantile levels and
  four horizons. The point forecast is the sorted 0.5 quantile.
- **Training.** AdamW with learning rate 0.001 and weight decay 1e-5, batch 512,
  gradient clipping at 1.0 and learning-rate halving on plateau. At most 20
  epochs; early stopping with patience 3 restores the best validation state.
  Two torch threads with deterministic algorithms.
- **Seeds.** 0, 1 and 2 for both architectures, with no seed selection.
- **Splits.** The four primary expanding folds (`config.TEST_FOLDS`). Training
  origins lie in `[train_start, val_start)` with all targets before `val_start`.
  Early stopping uses origins in `[val_start, cal_start)` with all targets before
  `cal_start`. Calibration and test blocks are never fitted.
- **Scoring.** Test-block origins, targets before the fold end, non-repaired
  targets and finite values. Matched keys are the `(fold, origin, horizon)`
  rows scoreable in every completed fit. Report MAE and RMSE in MW by
  architecture, seed and horizon; per-architecture seed mean, standard deviation
  and range; per-fold fit and inference time; and training histories. The tuned
  Ridge and LightGBM primary forecasts (`evaluation_predictions.parquet`,
  SHA-256 `4142228a44f3b144c02588d12ed71b50539908de52c4fae03d19ce5a8f6ee009`) are
  scored on the same keys as context only.
- **Missing fits.** A run that stops early keeps every completed bundle. The
  scorer lists missing fits, scores only seed groups with all four folds and
  labels the result partial.

### Disclosed design properties

- With two blocks, kernel 3 and dilations 1 and 2, the TCN's convolutional
  receptive field is 13 hours. The 168-hour window enters it only through the
  level normalization. The width-32, two-layer budget is fixed by the plan, so
  this is reported rather than changed.
- Training targets keep repaired (imputed) demand values, as in the existing
  neural implementation. Repaired targets are excluded from scoring.
- All four folds were inspected by earlier studies. The comparison is
  exploratory and makes no state-of-the-art claim. Point-loss arms would need a
  separately defined objective.

## Execution plan and budget

The plan has 24 fits in a fixed serial order: N-BEATS seeds 0, 1 and 2 over
folds 1 to 4, then TCN seeds 0, 1 and 2. The budget is two Linux CPU threads, 3,584 MiB peak
process-tree RSS and 14,400 s (240 minutes) of total wall time, including
startup. A supervisor samples RSS every 0.5 s and
kills the worker's process group at either cap. The container runs with
`--cpus 2 --memory 6g --memory-swap 6g`. The memory cap is enforced by the
supervisor; the larger container limit satisfies the admission gate's 1 GiB
system margin. Hitting a cap stops the run; retrying requires approval.

### Runtime risk

A five-step probe on one local macOS thread (5 December 2026) measured 0.286 s
per 512-window TCN training batch and 0.003 s for N-BEATS-style. The folds have
73,632, 78,048, 82,392 and 86,808 training origins, or 628 batches per epoch
across the four folds. At 20 epochs and three seeds, the worst-case TCN training
time is about 10,780 s (180 minutes) on one thread, against about 110 s for
N-BEATS-style. Two Linux threads and early stopping are both expected to reduce
this, but neither effect is measured. The one-thread worst case fits inside the
240-minute cap with about 60 minutes to spare, but slower Linux throughput could
still stop the run during the TCN fits. The fixed order then keeps all
N-BEATS-style fits and whole TCN seeds already completed. The Linux preflight's probe
(`--probe-batches 5`) gives a projection; a warning appears above 80% of the cap,
and execution then requires `--accept-warnings`.

Measured outcome: the completed run used 6,141 s (102 minutes) including
startup, with TCN training at 5,858 s in total. See [Results](#results).

### Environment

The locked `deep` extra on Linux pulls torch 2.14.1 plus CUDA toolkit, cuDNN,
NCCL and Triton wheels, even for CPU use. For Linux aarch64 this is about
3.15 GB to download (torch itself is 454 MB), more once installed in the image.
Docker Desktop is currently stopped. Its disk image already occupies 12 GB, and
the host has about 38 GiB free. A CPU-only torch build from another index would
not match `uv.lock` and is not proposed.

## Local preflight evidence

At clean commit `4fb6073`, `preflight` returned BLOCKED with exactly one reason:
full execution requires the Linux container. The following checks passed:

- protocol and code agreement
- locked torch 2.14.1 and lock SHA-256 `cdb4de09…c8`
- verified processed snapshot `1e3acfa6…a5ab`
- persistent-storage write, fsync and readback
- the 24-fit plan, with zero fits executed

The record is `results/scratch/neural-closeout/local-preflight-4fb6073….json`.
A first attempt with the timing probe segfaulted (exit 139) when torch ran two
macOS threads. That matches the earlier smoke crash and is why the probe is
defined for Linux. A one-thread probe supplied the timings above.

## Linux preflight and launch attempts (5 December 2026)

The approved image `gridcast-neural:ef7cb257fcf448853f6c7f5b5ef95ce63a6aca07`
(9.83 GB) was built from a bundle of the review branch with the locked `deep`
extra. Inside a container limited to 2 CPUs and 6 GiB, the Linux preflight
returned READY with no blocking item or warning. It verified the clean commit,
protocol `a944f9e7…9475`, torch 2.14.1 on Python 3.12.16 and the snapshot.
The probe measured 0.176 s per TCN batch and 0.003 s per N-BEATS-style batch on
two threads, projecting at most 6,747 s of training for all 24 fits.

The first `execute` call re-ran admission and stopped before starting the
worker. Effective available memory was 4,332 MiB against a required 4,404 MiB:
the 4,096 MiB cap, minus 716 MiB current RSS, plus the 1,024 MiB margin.
The Docker VM has 8 GB and was shared with another project's running
containers. **Zero fits ran.** Evidence:
`results/neural_campaign/evidence-ef7cb25…/` (`linux-preflight.json`,
`attempt1-not-started.json`, `image-build.log`).

**Protocol v1.2 image.** Commit `09759e1939d9789a69594089e037e2c6673d024c`
lowers only the memory cap. Its image was layered on the approved image by
`update.Dockerfile` (kept with the evidence). The layer checks out the new commit
from a bundle, requires a clean tree and an unchanged `uv.lock` and
`pyproject.toml`, and runs `uv sync --frozen --offline`, so no package was
downloaded again.

**Attempt 2 (interrupted).** Run `neural_campaign_20261205T202731420684Z`
passed admission (4,314 MiB available against 3,896 MiB required) and
completed 17 fits. The macOS host then restarted during `tcn_s1_test2`, which
stopped Docker. This was not a cap stop: the supervisor record stayed
`incomplete`. The 17 bundles pass the hash check and are kept, unscored, in
`attempt2-interrupted.json` and the run directory. The user approved a full
rerun because the runner has no resume step.

**Attempt 3 (complete).** Run `neural_campaign_20261205T212614095887Z` started
at 21:26 UTC and finished all 24 fits at 23:08 UTC. The worker exited with code
0 after writing `worker_finished.json`, and inspection reported 24 of 24
complete bundles with full expected-key coverage. Wall time was 6,141 s against
the 14,400 s cap. The supervisor's sampled peak process-tree RSS was 1,444 MiB
against the 3,584 MiB cap, and the largest per-fit RSS was 1,433 MiB.

The supervisor record reads `terminated` with reason `process-tree RSS sensor
unavailable`. This label is a shutdown race, not a cap stop: the label was
written 4 s after `worker_finished.json`, while the exiting worker briefly
read as zero RSS, and the exit code is 0 rather than a kill signal. The commit that adds these results
changes the supervisor to wait up to 5 s for a worker reading zero RSS to exit
before using that label, with a regression test. The recorded evidence is left
unchanged.

**Reproducibility.** The 17 fits that ran in both attempts 2 and 3 produced
byte-identical `predictions.parquet` files, covering all 12 N-BEATS-style fits
and five TCN fits.

## Commands

Run the Linux steps from the repository root. They were run under the approval recorded above.

```sh
C=$(git rev-parse HEAD)
E=$PWD/results/neural_campaign/evidence-$C
B=$PWD/results/scratch/neural-closeout/build
mkdir -p "$E" "$B"
git bundle create "$B/review.bundle" review/neural-and-interval-closeout
docker build -f scripts/neural_campaign.Dockerfile --build-arg COMMIT=$C -t gridcast-neural:$C "$B"
docker run --rm --cpus 2 --memory 6g --memory-swap 6g -v "$E":/evidence gridcast-neural:$C \
  .venv/bin/python -m gridcast.experiments.neural_campaign preflight \
  --expected-commit $C --persistent-root /evidence --probe-batches 5 > "$E/linux-preflight.json"
docker run --rm --cpus 2 --memory 6g --memory-swap 6g -v "$E":/evidence gridcast-neural:$C \
  .venv/bin/python -m gridcast.experiments.neural_campaign execute \
  --expected-commit $C --persistent-root /evidence --authorize-primary-evaluation \
  > "$E/terminal.json"
```

Inspection and scoring after a run:

```sh
RUN_DIR=results/neural_campaign/evidence-09759e1939d9789a69594089e037e2c6673d024c/neural_campaign_20261205T212614095887Z
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.neural_campaign inspect --run-dir "$RUN_DIR"
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.neural_campaign score --run-dir "$RUN_DIR" \
  --reference results/scratch/gridcast-closeout/vm-b7e2347/evidence/fair_campaign_20261203T233545447613Z/experiment/evaluation_predictions.parquet
```

`python -m gridcast.experiments.neural_campaign` with no arguments prints the
frozen plan and fits nothing.

## Results

Run `neural_campaign_20261205T212614095887Z` at commit
`09759e1939d9789a69594089e037e2c6673d024c`, protocol v1.2
(`3e0cc29f…0f29`), processed snapshot `1e3acfa6…a5ab`, `uv.lock`
`cdb4de09…c8`, torch 2.14.1 and Python 3.12.16 on two Linux CPU threads.
All 24 fits are present; no fit is missing. Scores come from
`score/` in the run directory (SHA-256: `summary.csv` `3890d2fe…b3a8`,
`by_seed.csv` `1c3c9382…0d5b`, `by_fold.csv` `b4cce359…9776`,
`reference.csv` `d5bf69ac…f87d`, `timings.csv` `3fcb1b48…eac4`,
`history.csv` `c6cc9a78…6425`, `score.json` `16582263…a6af`).

### Matched-key accuracy

Every fit and both reference models are scored on the same keys: 17,492,
17,400, 17,304 and 16,824 test targets at 1, 24, 48 and 168 hours. These are
the same paired-target counts as the tuned Ridge and LightGBM comparison.
Values are MAE and RMSE in MW, as the mean over three seeds with the seed
standard deviation in brackets.

| Horizon | N-BEATS-style MAE | TCN MAE | Ridge MAE | LightGBM MAE |
| ---: | ---: | ---: | ---: | ---: |
| 1 h | 684.8 (30.6) | 577.1 (34.9) | 307.8 | 321.5 |
| 24 h | 2,290.3 (28.9) | 2,276.4 (16.9) | 2,251.3 | 2,189.6 |
| 48 h | 3,235.1 (30.8) | 3,250.8 (9.1) | 3,251.1 | 3,162.2 |
| 168 h | 3,965.3 (25.3) | 4,227.9 (30.0) | 4,185.0 | 3,932.3 |

| Horizon | N-BEATS-style RMSE | TCN RMSE | Ridge RMSE | LightGBM RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 1 h | 895.1 (37.0) | 749.7 (42.4) | 420.1 | 435.8 |
| 24 h | 3,297.2 (33.2) | 3,283.5 (18.2) | 3,150.3 | 3,158.8 |
| 48 h | 4,530.6 (59.6) | 4,529.0 (1.0) | 4,371.9 | 4,409.4 |
| 168 h | 5,363.7 (37.8) | 5,685.5 (28.8) | 5,504.9 | 5,276.0 |

Per seed (MAE / RMSE, MW):

| Model | Seed | 1 h | 24 h | 48 h | 168 h |
| --- | ---: | ---: | ---: | ---: | ---: |
| N-BEATS-style | 0 | 720.1 / 937.0 | 2,274.9 / 3,294.1 | 3,246.5 / 4,539.5 | 3,987.7 / 5,402.9 |
| N-BEATS-style | 1 | 668.7 / 881.2 | 2,323.7 / 3,331.8 | 3,258.7 / 4,585.1 | 3,937.8 / 5,327.4 |
| N-BEATS-style | 2 | 665.6 / 867.0 | 2,272.3 / 3,265.6 | 3,200.2 / 4,467.0 | 3,970.3 / 5,360.9 |
| TCN | 0 | 550.1 / 720.4 | 2,271.6 / 3,278.4 | 3,246.0 / 4,530.0 | 4,260.5 / 5,714.4 |
| TCN | 1 | 564.9 / 730.3 | 2,262.4 / 3,268.4 | 3,245.2 / 4,528.1 | 4,201.6 / 5,656.9 |
| TCN | 2 | 616.5 / 798.4 | 2,295.1 / 3,303.7 | 3,261.3 / 4,528.9 | 4,221.5 / 5,685.1 |

Seed ranges (max minus min MAE) are 55, 51, 58 and 50 MW for the
N-BEATS-style network and 66, 33, 16 and 59 MW for the TCN at 1, 24, 48 and
168 hours.

### Reading the results

- Neither network approaches the tuned models at 1 hour. The TCN's MAE is
  about 1.9 times Ridge's, and the N-BEATS-style network's about 2.2 times.
- At 24 and 48 hours both networks are within roughly 2% of Ridge's MAE and
  above LightGBM's. At 168 hours the N-BEATS-style network's MAE is between
  LightGBM's and Ridge's, and the TCN's is above both.
- The TCN beats the N-BEATS-style network at 1 hour on every seed. At 168
  hours the order reverses on every seed.
- Ridge and LightGBM are context only. No paired uncertainty was computed
  between the networks and the reference, and the folds were inspected by
  earlier studies, so these comparisons are exploratory and support no
  ranking claim.

### Training histories and stopping

| Model | Fits reaching 20 epochs | Mean epochs | Total fit time | Mean fit time | Mean inference time |
| --- | ---: | ---: | ---: | ---: | ---: |
| N-BEATS-style | 6 of 12 | 18.3 | 254 s | 21 s | 0.08 s |
| TCN | 6 of 12 | 16.2 | 5,858 s | 488 s | 0.61 s |

Mean fit time per fold, in seconds:

| Model | test1 | test2 | test3 | test4 |
| --- | ---: | ---: | ---: | ---: |
| N-BEATS-style | 19 | 23 | 19 | 24 |
| TCN | 509 | 394 | 583 | 467 |

Half of the fits stopped at the 20-epoch limit rather than by early stopping.
In 6 of those 12, the best validation pinball loss came in one of the last two
epochs, so some fits were still improving when the protocol stopped them. This
is reported, not corrected. Per-epoch training and validation pinball loss for
every fit are in `history.csv`, and per-fit times, epochs, best validation loss
and parameter counts (84,312 for N-BEATS-style, 13,097 for the TCN) are in
`timings.csv`. Fit times include contention from other workloads on the host
and are not a throughput benchmark.
