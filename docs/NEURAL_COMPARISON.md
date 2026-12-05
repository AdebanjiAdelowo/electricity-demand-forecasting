# No-weather TCN and N-BEATS-style comparison

| Item | Status |
| --- | --- |
| Development smoke (one TCN fit) | **COMPLETED**, re-verified 5 December 2026 |
| Protocol freeze, runner, scorer and tests | **COMPLETED** at `4fb60739f23ce296b85a4222f3a503c4f6429721` |
| Local no-fit preflight | **COMPLETED**; blocked by design on macOS |
| Linux environment build and Linux preflight | **COMPLETED** 5 December 2026 (approved); preflight READY |
| 24-fit primary comparison | **APPROVED, NOT STARTED**: memory admission gate blocked launch; zero fits |

No neural primary-fold metric exists yet. The tables to be reported are
defined below; none is filled from partial or projected evidence.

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

## Linux preflight and first launch attempt (5 December 2026)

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

## Commands

Run the Linux steps from the repository root. They are not authorized yet.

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
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.neural_campaign inspect --run-dir "$RUN_DIR"
PYTHONPATH=src .venv/bin/python -m gridcast.experiments.neural_campaign score --run-dir "$RUN_DIR" \
  --reference results/scratch/gridcast-closeout/vm-b7e2347/evidence/fair_campaign_20261203T233545447613Z/experiment/evaluation_predictions.parquet
```

`python -m gridcast.experiments.neural_campaign` with no arguments prints the
frozen plan and fits nothing.

## Results

**Not available.** Matched-key MAE and RMSE by architecture, seed and horizon,
per-fold fit and inference times, training histories and seed variation will
be added here after an approved run. Any missing fit will be listed.
