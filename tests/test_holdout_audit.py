import numpy as np
import pandas as pd

from gridcast.experiments import holdout_audit


def test_window_precision_reports_spread_and_block_uncertainty():
    weekly = np.repeat(np.tile([1.0, 0.0], 26), 168)
    out = holdout_audit.window_precision(weekly, days=28)
    assert out["windows"] == len(weekly) // (28 * 24)
    assert 0 <= out["coverage_min"] <= out["coverage_max"] <= 1
    # whole-week blocks of hits and misses make one window far less certain than an iid count suggests
    assert out["median_block_bootstrap_se"] > 2 * np.sqrt(0.25 / (28 * 24))


def test_exposure_reads_timestamps_and_flags_late_targets(tmp_path):
    origins = pd.date_range("2026-06-29", periods=48, freq="h", tz="UTC")
    pd.DataFrame({"origin": origins, "h": 24, "yhat": 1.0}).to_parquet(tmp_path / "a.parquet")
    pd.DataFrame({"origin": origins[:10], "h": 1}).to_parquet(tmp_path / "b.parquet")
    out = holdout_audit.exposure(tmp_path, pd.Timestamp("2026-07-01", tz="UTC"))
    assert out["origins_at_or_after"] == 0
    assert [f["late_target_rows"] for f in out["files_with_late_targets"]] == [24]
    assert out["files_with_late_targets"][0]["max_target"] == "2026-07-01 23:00:00+00:00"
