"""Prepared CPU/MPS/Kaggle/Colab runner. Execution requires separate approval.

This script installs nothing and downloads nothing. Supply the repository,
processed dataset and project-specific locked environment on the target host.
No GPU execution is implied by the existence of this runner.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast import config, tracking
from gridcast.data import dataset
from gridcast.evaluation import backtest
from gridcast.experiments.revalidate import fingerprint
from gridcast.models.deep import DeepForecaster, TrainConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["tcn", "gru", "nbeats"], default="tcn")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--development-smoke", action="store_true", help="One short CPU fit on development data"
    )
    args = parser.parse_args()
    folds = config.TEST_FOLDS
    if args.development_smoke:
        if (args.arch, args.device, args.seed, args.epochs) != ("tcn", "cpu", 0, 1):
            parser.error("--development-smoke requires TCN, CPU, seed 0 and --epochs 1")
        fold = config.DEV_FOLD
        folds = [
            replace(
                fold,
                train_start=fold.val_start - pd.Timedelta(days=14),
                cal_start=fold.val_start + pd.Timedelta(days=14),
                test_end=fold.test_start + pd.Timedelta(days=14),
            )
        ]
    if args.epochs < 1:
        raise ValueError("Positive training budget required")
    if shutil.disk_usage(config.ROOT).free < 2 * 1024**3:
        raise RuntimeError("Less than 2 GiB free; leave the experiment pending")
    # Caller must additionally check competing jobs and memory on the target host.
    import torch

    torch.set_num_threads(1 if args.development_smoke else 2)
    torch.use_deterministic_algorithms(True)
    settings = TrainConfig(
        arch=args.arch,
        weather=False,
        hidden=32,
        layers=2,
        device=args.device,
        seed=args.seed,
        epochs=args.epochs,
        patience=3,
    )
    out = config.RESULTS / "neural_benchmarks" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    models = []

    def factory():
        model = DeepForecaster(settings, f"{args.arch}_none")
        models.append(model)
        return model

    df = dataset.load()
    if args.development_smoke:
        warmup = folds[0].train_start - pd.Timedelta(hours=settings.lookback)
        df = df[(df.index >= warmup) & (df.index < folds[0].test_end)]
    pred, timing = backtest.run_backtest(factory, df, folds, config.HEADLINE_HORIZONS)
    scored = backtest.scoreable(pred)
    ends = {fold.name: fold.test_end for fold in folds}
    scored = scored[scored.target_time < scored.fold.map(ends)]
    metrics = []
    for horizon, rows in scored.groupby("h"):
        error = rows.yhat - rows.y
        metrics.append(
            {
                "horizon_hours": horizon,
                "n": len(rows),
                "mae_mw": error.abs().mean(),
                "rmse_mw": np.sqrt(error.pow(2).mean()),
            }
        )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pred.to_parquet(out / "predictions.parquet", index=False)
    for fold, model in zip(folds, models, strict=True):
        torch.save(model.net.state_dict(), out / f"{fold.name}.pt")
    (out / "run.json").write_text(
        json.dumps(
            {
                "git": tracking.git_state(),
                "config": vars(settings),
                "development_smoke": args.development_smoke,
                "device": args.device,
                "versions": tracking.versions(),
                "dataset_sha256": fingerprint(dataset.PROCESSED),
                "timing": timing,
                "training_history": {
                    fold.name: model.history for fold, model in zip(folds, models, strict=True)
                },
                "folds": [tracking.fold_dict(f) for f in folds],
            },
            indent=2,
        )
    )
    print(Path(out).resolve())


if __name__ == "__main__":
    main()
