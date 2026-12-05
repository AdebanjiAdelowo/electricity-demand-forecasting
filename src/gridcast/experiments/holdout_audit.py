"""Audit whether a later window can serve as an untouched 168-hour interval holdout.

Reads timestamps of saved forecasts and the raw workbook, and coverage of the
already inspected primary folds. It never computes a forecast, residual or
interval outcome for a target at or after ``config.TEST_END``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from gridcast import config
from gridcast.experiments import campaign_evidence as evidence
from gridcast.experiments.revalidate import fingerprint

INTERVALS = config.RESULTS / "interval_validation" / "20261013T151258Z" / "test_intervals.parquet"


def exposure(results=config.RESULTS, after=config.TEST_END) -> dict:
    """Saved forecast files with origins or targets at or after `after` (timestamps only)."""
    files, origins_after = [], 0
    for path in sorted(Path(results).rglob("*.parquet")):
        if "neural_benchmarks" in path.parts or "holdout_audit" in path.parts:
            continue
        try:
            names = pq.read_schema(path).names
        except Exception:
            continue
        if "origin" not in names or ("target_time" not in names and "h" not in names):
            continue
        cols = [c for c in ("origin", "target_time", "h", "block") if c in names]
        frame = pd.read_parquet(path, columns=cols)
        origin = pd.to_datetime(frame.origin, utc=True)
        target = (
            pd.to_datetime(frame.target_time, utc=True)
            if "target_time" in frame
            else origin + pd.to_timedelta(frame.h, unit="h")
        )
        late = target >= after
        origins_after += int((origin >= after).sum())
        if late.any():
            files.append(
                {
                    "path": str(path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path),
                    "max_origin": str(origin.max()),
                    "max_target": str(target[late].max()),
                    "late_target_rows": int(late.sum()),
                }
            )
    return {"files_with_late_targets": files, "origins_at_or_after": origins_after}


def window_precision(hits: np.ndarray, days=55, block_hours=168, draws=400, seed=0) -> dict:
    """Coverage spread over non-overlapping runs of days*24 consecutive scored targets, and a
    moving-block bootstrap SE inside each run."""
    n = days * 24
    windows = [hits[k : k + n].mean() for k in range(0, len(hits) - n + 1, n)]
    rng = np.random.default_rng(seed)
    ses = []
    for k in range(0, len(hits) - n + 1, n):
        x = hits[k : k + n]
        starts = rng.integers(0, n - block_hours, size=(draws, n // block_hours))
        idx = (starts[..., None] + np.arange(block_hours)).reshape(draws, -1)
        ses.append(x[idx].mean(axis=1).std())
    return {
        "window_days": days,
        "windows": len(windows),
        "coverage_min": float(np.min(windows)),
        "coverage_max": float(np.max(windows)),
        "coverage_sd": float(np.std(windows, ddof=1)),
        "median_block_bootstrap_se": float(np.median(ses)),
    }


def static_168_precision(path=INTERVALS, days=55) -> dict:
    p = pd.read_parquet(path, filters=[("h", "==", 168), ("method", "==", "conformal_static")])
    p = p[np.isclose(p.alpha, 0.1) & p.lo.notna() & ~p.target_imputed & p.y.notna()]
    if (p.target_time >= config.TEST_END).any():
        raise ValueError("interval archive reaches the candidate window")
    out = {"source": str(path), "sha256": fingerprint(path), "models": {}}
    for model, g in p.sort_values("target_time").groupby("model"):
        hits = ((g.y >= g.lo) & (g.y <= g.hi)).to_numpy(float)
        out["models"][model] = {"coverage": float(hits.mean()), "n": len(hits), **window_precision(hits, days)}
    return out


def raw_extent() -> dict:
    from gridcast.data import eia

    path = config.DATA_RAW / "Region_TEX.xlsx"
    if not path.is_file():
        return {"available": False}
    t = pd.to_datetime(eia.read_raw(path).utc_end, utc=True)
    return {
        "available": True,
        "sha256": fingerprint(path),
        "first": str(t.min()),
        "last": str(t.max()),
        "rows_at_or_after_data_end": int((t >= config.DATA_END).sum()),
    }


def audit(include_raw=True) -> dict:
    manifest = json.loads((config.DATA_PROCESSED / "manifest.json").read_text())
    return {
        "processed_sha256": fingerprint(config.DATA_PROCESSED / "ercot_hourly.parquet"),
        "snapshot": {k: manifest[k] for k in ("dataset_version", "start", "end", "eia_raw_sha256")},
        "raw_workbook": raw_extent() if include_raw else None,
        "exposure": exposure(),
        "static_168_precision": static_168_precision(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-raw", action="store_true")
    args = parser.parse_args(argv)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    out = config.RESULTS / "holdout_audit" / stamp / "audit.json"
    record = audit(not args.skip_raw)
    evidence.write_json(out, record)
    print(out)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
