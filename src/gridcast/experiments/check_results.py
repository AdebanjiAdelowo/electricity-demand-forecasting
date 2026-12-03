"""Check completed evidence packages without training or network access."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast import config
from gridcast.data import snapshot
from gridcast.evaluation.backtest import scoreable
from gridcast.experiments.revalidate import fingerprint


def check_prediction_export(path: Path) -> None:
    manifest = json.loads((path / "manifest.json").read_text())
    for name, metadata in manifest["files"].items():
        artifact = path / name
        assert artifact.stat().st_size == metadata["bytes"], f"{name}: byte count mismatch"
        assert fingerprint(artifact) == metadata["sha256"], f"{name}: SHA-256 mismatch"

    verified = snapshot.verify()
    assert verified["ok"], verified["problems"]
    assert verified["processed_sha256"] == manifest["dataset_sha256"]
    observed = pd.read_parquet(verified["processed"])
    examples = ("good", "typical", "poor")
    assert "selected_periods.csv" in manifest["files"]
    periods = pd.read_csv(path / "selected_periods.csv").set_index("example")
    assert sorted(periods.index) == sorted(examples)
    folds = {fold.name: fold for fold in config.TEST_FOLDS}

    for example in examples:
        period = periods.loc[example]
        filename = f"predictions_vs_actual_{example}.csv"
        assert filename in manifest["files"], filename
        rows = pd.read_csv(path / filename)
        start, end = pd.Timestamp(period.start), pd.Timestamp(period.end)
        assert end - start == pd.Timedelta(hours=168)
        times = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
        fold = folds[period.fold]
        assert rows.fold.eq(fold.name).all()
        expected = pd.MultiIndex.from_product(
            [manifest["models"], manifest["horizons"], times],
            names=["model", "horizon_hours", "target_time_utc"],
        )
        for column in ("issue_time_utc", "target_time_utc"):
            rows[column] = pd.to_datetime(rows[column], utc=True)
        actual = pd.MultiIndex.from_frame(rows[list(expected.names)])
        pd.testing.assert_index_equal(actual.sort_values(), expected.sort_values())
        assert len(rows) == manifest["csv_row_counts"][example]
        assert rows.issue_time_utc.ge(fold.test_start).all()
        assert rows.target_time_utc.lt(fold.test_end).all()
        assert rows.target_time_utc.eq(
            rows.issue_time_utc + pd.to_timedelta(rows.horizon_hours, unit="h")
        ).all()

        demand = observed.reindex(pd.DatetimeIndex(rows.target_time_utc))
        assert demand.is_imputed.eq(False).all()
        np.testing.assert_array_equal(rows.observed_demand_mw, demand.demand)
        assert np.isfinite(rows[["observed_demand_mw", "predicted_demand_mw"]]).all().all()
        error = rows.predicted_demand_mw - rows.observed_demand_mw
        np.testing.assert_allclose(rows.signed_error_mw, error, rtol=0, atol=1e-8)
        np.testing.assert_allclose(rows.absolute_error_mw, abs(error), rtol=0, atol=1e-8)
        selected = rows.model.eq(period.selection_model) & rows.horizon_hours.eq(period.horizon_hours)
        assert selected.sum() == len(times)
        np.testing.assert_allclose(abs(error[selected]).mean(), period.selection_mae_mw, rtol=0, atol=1e-8)
        print(f"{example}: {len(rows)} forecasts, selected MAE {abs(error[selected]).mean():.6f} MW")


def check_historical() -> None:
    checked = 0
    for path in (config.RESULTS / "forecasting_baselines").glob("*/run.json"):
        record = json.loads(path.read_text())
        table = pd.read_csv(path.parent / "overall.csv")
        ends = {f["name"]: pd.Timestamp(f["test_end"]) for f in record["folds"]}
        for name, g in table.groupby("model"):
            p = scoreable(pd.read_parquet(path.parent / f"{name}.parquet"))
            p = p[p.target_time < p.fold.map(ends)]
            for row in g.itertuples():
                a = p[(p.h == row.h) & (p.regime == row.regime)]
                assert len(a) == row.n
                np.testing.assert_allclose(abs(a.y - a.yhat).mean(), row.mae, rtol=1e-10)
        checked += 1
    for path in (config.RESULTS / "weather_uncertainty").glob("*/run.json"):
        record = json.loads(path.read_text())
        for relative, expected in record["baseline_prediction_sha256"].items():
            assert fingerprint(config.ROOT / relative) == expected, relative
        intervals = pd.read_parquet(
            path.parent / "intervals.parquet",
            columns=[
                "model",
                "regime",
                "fold",
                "h",
                "origin",
                "target_time",
                "method",
                "alpha",
                "last_feedback_at",
                "y",
                "lo",
                "hi",
            ],
        )
        assert not intervals.duplicated(["model", "regime", "fold", "h", "origin", "method", "alpha"]).any()
        online = intervals[intervals.method != "conformal_static"]
        assert (online.last_feedback_at <= online.origin).all()
        assert (intervals.target_time == intervals.origin + pd.to_timedelta(intervals.h, unit="h")).all()
        table = pd.read_csv(path.parent / "interval_overall.csv")
        for row in table.itertuples():
            p = intervals[
                (intervals.model == row.model)
                & (intervals.method == row.method)
                & (intervals.h == row.h)
                & (intervals.alpha == row.alpha)
            ]
            assert len(p) == row.n
            np.testing.assert_allclose(((p.y >= p.lo) & (p.y <= p.hi)).mean(), row.coverage)
            np.testing.assert_allclose((p.hi - p.lo).mean(), row.width_mw)
        checked += 1
    sys.path.insert(0, str(config.ROOT))
    from experiments.physics_informed_synthetic_energy.network import solve

    for path in (config.RESULTS / "physics_informed_synthetic_energy").glob("*/run.json"):
        table = pd.read_csv(path.parent / "metrics.csv")
        for row in table.itertuples():
            with np.load(path.parent / f"{row.method}_seed{row.seed}.npz") as data:
                # Archived runs may use a different projection anchor; saved operating points remain checkable.
                state = solve(data["profiles"])
                np.testing.assert_allclose(
                    state["feasible"].all(axis=1).mean(), row.trajectory_feasible_fraction
                )
                np.testing.assert_allclose(state["residual"], data["residual"], atol=1e-10)
                if row.method == "projected":
                    assert state["feasible"].all()
        checked += 1
    print(
        f"Checked {checked} completed evidence packages"
        if checked
        else "No completed evidence packages present"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-export", type=Path, help="Verify a compact committed prediction export")
    args = parser.parse_args()
    if args.prediction_export is None:
        check_historical()
    else:
        check_prediction_export(args.prediction_export)


if __name__ == "__main__":
    main()
