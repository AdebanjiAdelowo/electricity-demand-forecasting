"""Supervised SARIMAX and seasonal-smoothing comparison. Defaults to a no-fit plan.

Subcommands: ``plan`` (default), ``preflight`` (no fits), ``pilot`` (the one
protocol pilot fit, for timing only), ``execute`` (needs explicit
authorization), ``inspect`` and ``score``. The frozen rules live in
``configs/classical_comparison.json``.

Every fit estimates parameters on data strictly before its cutoff, then keeps
them fixed while a filter runs forward; each forecast uses the filtered state
at its origin. Each fit is published as its own bundle with its convergence
record and its agreement check, and failures are published as failure
bundles, so nothing is dropped silently.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast import config, resources, tracking
from gridcast.data import snapshot
from gridcast.evaluation import fair_comparison as fair
from gridcast.evaluation import metrics as mt
from gridcast.experiments import campaign_evidence as evidence
from gridcast.experiments import colab_pilot
from gridcast.experiments.neural_campaign import supervise
from gridcast.experiments.revalidate import fingerprint
from gridcast.features.calendar import calendar_frame, season_of

PROTOCOL = config.ROOT / "configs" / "classical_comparison.json"
MODULE = "gridcast.experiments.classical_campaign"
FAMILIES = ("sarimax", "dshw", "ets")
KEY = ["fold", "origin", "h"]
QCOLS = mt.qcols()


class TimeCap(RuntimeError):
    pass


def load_protocol(path=PROTOCOL) -> tuple[dict, str]:
    path = Path(path)
    return json.loads(path.read_text()), fingerprint(path)


def _ts(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def folds(protocol) -> list[config.Fold]:
    out = []
    for name, spec in protocol["splits"]["folds"].items():
        ts = {k: _ts(v) for k, v in spec.items()}
        out.append(
            config.Fold(
                name, ts["val_start"], ts["cal_start"], ts["test_start"], ts["test_end"], ts["train_start"]
            )
        )
    return out


def blocks(protocol) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    return [(name, _ts(a), _ts(b)) for name, a, b in protocol["splits"]["development_blocks"]]


def candidate(protocol, family, cid) -> dict:
    return next(c for c in protocol["families"][family]["candidates"] if c["id"] == cid)


def _item(stage, family, cid, label, cutoff, start, end) -> dict:
    return {
        "identity": f"{stage[:3]}_{family}_{cid}_{label}",
        "stage": stage,
        "family": family,
        "candidate": cid,
        "fold": label,
        "cutoff": str(cutoff),
        "origin_start": str(start),
        "origin_end": str(end),
    }


def development_plan(protocol) -> list[dict]:
    return [
        _item("development", family, c["id"], name, a, a, b)
        for family in FAMILIES
        for c in protocol["families"][family]["candidates"]
        for name, a, b in blocks(protocol)
    ]


def primary_plan(protocol, selection) -> list[dict]:
    items = []
    for family in FAMILIES:
        chosen = sorted({row["candidate"] for row in selection["chosen"] if row["family"] == family})
        for cid in chosen:
            for f in folds(protocol):
                items.append(_item("primary", family, cid, f.name, f.cal_start, f.test_start, f.test_end))
    return items


def plan(protocol) -> dict:
    dev = development_plan(protocol)
    worst = len(protocol["splits"]["horizons"]) * len(protocol["splits"]["folds"])
    caps = {
        f: min(len(protocol["families"][f]["candidates"]), len(protocol["splits"]["horizons"]))
        * len(folds(protocol))
        for f in FAMILIES
    }
    return {
        "development_fits": dev,
        "primary_fits": "chosen after development selection: distinct selected candidates per family x 4 folds",
        "primary_fit_upper_bound": {**caps, "total": sum(caps.values()), "per_family_horizon_cap": worst},
    }


def protocol_problems(protocol) -> list[str]:
    from gridcast.models import dshw
    from gridcast.models.sarimax import _calendar_exog

    problems = []
    if [tracking.fold_dict(f) for f in folds(protocol)] != [tracking.fold_dict(f) for f in config.TEST_FOLDS]:
        problems.append("protocol folds differ from config.TEST_FOLDS")
    if protocol["splits"]["horizons"] != config.HEADLINE_HORIZONS:
        problems.append("protocol horizons differ from the headline horizons")
    if max(b for _, _, b in blocks(protocol)) > min(f.cal_start for f in config.TEST_FOLDS):
        problems.append("a development block overlaps a primary refit period")
    s = protocol["families"]["sarimax"]
    ids = [c["id"] for c in s["candidates"]]
    if len(ids) != 6 or len(set(ids)) != 6:
        problems.append("SARIMAX must have exactly six distinct candidates")
    cols = list(_calendar_exog(pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")).columns)
    if cols != s["exogenous_columns"]:
        problems.append("SARIMAX exogenous columns differ from the implementation")
    if (dshw.S1, dshw.S2) != (24, 168):
        problems.append("double seasonal periods differ from the implementation")
    if any(c["seasonal_period"] not in (24, 168) for c in protocol["families"]["ets"]["candidates"]):
        problems.append("ordinary exponential smoothing period must be 24 or 168")
    if protocol["execution"]["cpu_threads"] != resources.MAX_THREADS:
        problems.append("thread budget differs from the resource gate")
    return problems


def input_frame():
    """Snapshot rows before the last primary test end; later months stay unused."""
    from gridcast.data import dataset

    df = dataset.load()
    return df.loc[df.index < config.TEST_END, ["demand", "is_imputed"]]


def _deadline(seconds):
    end = time.monotonic() + seconds

    def callback(*_args, **_kwargs):
        if time.monotonic() > end:
            raise TimeCap(f"optimizer exceeded the {seconds} s per-fit cap")

    return callback


def _origins(df, item) -> pd.DatetimeIndex:
    a, b = _ts(item["origin_start"]), _ts(item["origin_end"])
    return df.index[(df.index >= a) & (df.index < b)]


def _check_origins(origins) -> pd.DatetimeIndex:
    return origins[[0, len(origins) // 2, len(origins) - 1]].unique()


# ---------------------------------------------------------------- SARIMAX


def _sarimax(protocol, cand):
    from gridcast.models.sarimax import SarimaxForecaster

    spec = protocol["families"]["sarimax"]
    return SarimaxForecaster(
        order=tuple(cand["order"]),
        seasonal_order=tuple(cand["seasonal_order"]),
        fit_days=cand["span_days"],
        warmup_days=spec["filter_warmup_days"],
        maxiter=spec["estimation"]["maxiter"],
    )


def fit_sarimax(df, protocol, cand, cutoff):
    model = _sarimax(protocol, cand)
    est = protocol["families"]["sarimax"]["estimation"]
    idx = df.index[df.index < cutoff][-cand["span_days"] * 24 :]
    mod = model._model(df, idx)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = mod.fit(
            disp=False,
            maxiter=est["maxiter"],
            method=est["method"],
            callback=_deadline(protocol["convergence"]["per_fit_optimizer_seconds"]),
        )
    model.params = np.asarray(res.params)
    retvals = res.mle_retvals or {}
    record = {
        "converged": bool(retvals.get("converged", False)),
        "iterations": retvals.get("iterations"),
        "function_calls": retvals.get("fcalls"),
        "optimizer_warnings": sorted({str(w.message)[:160] for w in caught})[:10],
        "params": dict(zip(mod.param_names, map(float, res.params), strict=True)),
        "aic": float(res.aic),
        "fit_start": str(idx[0]),
        "fit_end": str(idx[-1]),
        "fit_rows": len(idx),
    }
    return model, record


def check_sarimax(df, model, origins, pred, horizons) -> dict:
    from gridcast.models.sarimax import _calendar_exog

    start = origins[0] - pd.Timedelta(days=model.warmup_days)
    worst, var_gap = 0.0, 0.0
    hmax = max(horizons)
    for o in _check_origins(origins):
        idx = df.index[(df.index >= start) & (df.index <= o)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model._model(df, idx).filter(model.params)
            future = pd.date_range(o + pd.Timedelta(hours=1), periods=hmax, freq="h")
            fc = res.get_forecast(hmax, exog=_calendar_exog(future).to_numpy(float))
        mean, var = np.asarray(fc.predicted_mean), np.asarray(fc.var_pred_mean)
        rows = pred[pred.origin == o].set_index("h")
        for h in horizons:
            worst = max(worst, abs(math.log(rows.loc[h, "yhat"]) - mean[h - 1]))
            sd = (math.log(rows.loc[h, "q0.975"]) - math.log(rows.loc[h, "q0.5"])) / 1.959963984540054
            var_gap = max(var_gap, abs(sd**2 - var[h - 1]))
    return {
        "max_abs_log_mean_difference": worst,
        "passed": bool(worst <= 1e-6),
        "max_abs_log_variance_difference_info": var_gap,
    }


# ---------------------------------------------------------------- DSHW


def fit_dshw(df, protocol, cand, cutoff):
    from scipy.optimize import minimize

    from gridcast.models.dshw import S1, S2, DoubleSeasonalHW, _unpack, dshw_filter

    est = protocol["families"]["dshw"]["estimation"]
    model = DoubleSeasonalHW(fit_years=cand["span_years"])
    sub = df.loc[df.index < cutoff, "demand"]
    sub = sub.iloc[-int(cand["span_years"] * 8766) - 2 * S2 :]
    z = np.log(sub.to_numpy(float))
    hs = np.array(model.loss_horizons)
    pos = np.arange(2 * S2, len(z) - hs.max())

    def loss(theta):
        a, dl, om, phi = _unpack(theta)
        lvl, d, w, e = dshw_filter(z, a, dl, om)
        tot = 0.0
        for h in hs:
            zhat = (
                lvl[pos]
                + d[pos + h - S1 * (-(-h // S1))]
                + w[pos + h - S2 * (-(-h // S2))]
                + (phi**h) * e[pos]
            )
            tot += float(np.mean(np.abs(z[pos + h] - zhat)))
        return tot / len(hs)

    res = minimize(
        loss,
        x0=est["start"],
        method=est["method"],
        options={"maxiter": est["maxiter"], "xatol": est["xatol"], "fatol": est["fatol"]},
        callback=_deadline(protocol["convergence"]["per_fit_optimizer_seconds"]),
    )
    model.params = _unpack(res.x)
    record = {
        "converged": bool(res.success),
        "iterations": int(res.nit),
        "function_calls": int(res.nfev),
        "optimizer_message": str(res.message),
        "objective": float(res.fun),
        "params": dict(zip(["alpha", "delta", "omega", "phi"], map(float, model.params), strict=True)),
        "fit_start": str(sub.index[0]),
        "fit_end": str(sub.index[-1]),
        "fit_rows": len(sub),
    }
    return model, record


def check_dshw(df, model, origins, pred, horizons) -> dict:
    from gridcast.models.dshw import S1, S2, dshw_filter

    a, dl, om, phi = model.params
    start = origins[0] - pd.Timedelta(days=730)
    worst = 0.0
    for o in _check_origins(origins):
        sub = df.loc[(df.index >= start) & (df.index <= o), "demand"]
        lvl, d, w, e = dshw_filter(np.log(sub.to_numpy(float)), a, dl, om)
        p = len(sub) - 1
        rows = pred[pred.origin == o].set_index("h")
        for h in horizons:
            z = lvl[p] + d[p + h - S1 * (-(-h // S1))] + w[p + h - S2 * (-(-h // S2))] + phi**h * e[p]
            worst = max(worst, abs(math.log(rows.loc[h, "yhat"]) - z))
    return {"max_abs_log_difference_truncated_refilter": worst, "passed": bool(worst <= 1e-8)}


# ---------------------------------------------------------------- ETS


def _ets_library(y, cand, spec, **initial):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    s = spec["specification"]
    kwargs = dict(
        trend=s["trend"],
        damped_trend=s["damped_trend"],
        seasonal=s["seasonal"],
        seasonal_periods=cand["seasonal_period"],
        use_boxcox=s["use_boxcox"],
    )
    if initial:
        return ExponentialSmoothing(y, initialization_method="known", **kwargs, **initial)
    return ExponentialSmoothing(y, initialization_method=s["initialization_method"], **kwargs)


def ets_filter(z, params, m):
    """Additive damped Holt-Winters; returns level, trend and seasonal state at every step."""
    a, b, g, phi = params["alpha"], params["beta"], params["gamma"], params["phi"]
    lvl, tr = params["l0"], params["b0"]
    init = list(params["s0"])
    n = len(z)
    L, B, S, fitted = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    zl = z.tolist()
    for i in range(n):
        si = S[i - m] if i >= m else init[i]
        base = lvl + phi * tr
        fitted[i] = base + si
        new = a * (zl[i] - si) + (1 - a) * base
        S[i] = g * (zl[i] - base) + (1 - g) * si
        tr = b * (new - lvl) + (1 - b) * phi * tr
        lvl = new
        L[i], B[i] = lvl, tr
    return L, B, S, fitted


class EtsModel:
    def __init__(self, cand, spec):
        self.cand, self.spec, self.m = cand, spec, cand["seasonal_period"]
        self.params = None
        self.fit_start = None

    def forecast(self, df, origins, horizons) -> pd.DataFrame:
        sub = df.loc[(df.index >= self.fit_start) & (df.index <= origins[-1]), "demand"]
        L, B, S, _ = ets_filter(np.log(sub.to_numpy(float)), self.params, self.m)
        pos = sub.index.get_indexer(origins)
        phi = self.params["phi"]
        frames = []
        for h in horizons:
            damp = sum(phi**j for j in range(1, h + 1))
            z = L[pos] + damp * B[pos] + S[pos + h - self.m * (-(-h // self.m))]
            frames.append(pd.DataFrame({"origin": origins, "h": h, "regime": "none", "yhat": np.exp(z)}))
        return pd.concat(frames, ignore_index=True)


def fit_ets(df, protocol, cand, cutoff):
    spec = protocol["families"]["ets"]
    est = spec["estimation"]
    idx = df.index[df.index < cutoff][-cand["span_days"] * 24 :]
    y = np.log(df.loc[idx, "demand"].to_numpy(float))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _ets_library(y, cand, spec).fit(
            method=est["method"],
            use_brute=est["use_brute"],
            minimize_kwargs={
                "options": {"maxiter": est["maxiter"]},
                "callback": _deadline(protocol["convergence"]["per_fit_optimizer_seconds"]),
            },
        )
    p = res.params
    model = EtsModel(cand, spec)
    model.fit_start = idx[0]
    model.params = {
        "alpha": float(p["smoothing_level"]),
        "beta": float(p["smoothing_trend"]),
        "gamma": float(p["smoothing_seasonal"]),
        "phi": float(p["damping_trend"]),
        "l0": float(p["initial_level"]),
        "b0": float(p["initial_trend"]),
        "s0": [float(v) for v in np.asarray(p["initial_seasons"])],
    }
    _, _, _, fitted = ets_filter(y, model.params, model.m)
    retvals = res.mle_retvals
    record = {
        "converged": bool(getattr(retvals, "success", False)),
        "iterations": int(getattr(retvals, "nit", -1)),
        "optimizer_message": str(getattr(retvals, "message", "")),
        "optimizer_warnings": sorted({str(w.message)[:160] for w in caught})[:10],
        "params": {k: v for k, v in model.params.items() if k != "s0"},
        "fit_start": str(idx[0]),
        "fit_end": str(idx[-1]),
        "fit_rows": len(idx),
        "fitted_value_max_abs_difference": float(np.max(np.abs(fitted - res.fittedvalues))),
    }
    return model, record


def check_ets(df, model, origins, pred, horizons, fit_record) -> dict:
    p, m = model.params, model.m
    gated, multiples = 0.0, 0.0
    for o in _check_origins(origins):
        sub = df.loc[(df.index >= model.fit_start) & (df.index <= o), "demand"]
        z = np.log(sub.to_numpy(float))
        L, B, S, _ = ets_filter(z, p, m)
        lib = _ets_library(
            z, model.cand, model.spec, initial_level=p["l0"], initial_trend=p["b0"], initial_seasonal=p["s0"]
        ).fit(
            smoothing_level=p["alpha"],
            smoothing_trend=p["beta"],
            smoothing_seasonal=p["gamma"],
            damping_trend=p["phi"],
            optimized=False,
        )
        lib_fc = np.asarray(lib.forecast(168))
        n = len(z) - 1
        rows = pred[pred.origin == o].set_index("h")
        for h in range(1, 169):
            damp = sum(p["phi"] ** j for j in range(1, h + 1))
            ours = L[n] + damp * B[n] + S[n + h - m * (-(-h // m))]
            gap = abs(ours - lib_fc[h - 1])
            if h % m:
                gated = max(gated, gap)
            else:
                multiples = max(multiples, gap)
            if h in horizons:
                gated = max(gated, abs(math.log(rows.loc[h, "yhat"]) - ours))
    fitted = fit_record["fitted_value_max_abs_difference"]
    return {
        "fitted_value_max_abs_difference": fitted,
        "non_multiple_horizon_max_abs_log_difference": gated,
        "seasonal_multiple_horizon_max_abs_log_difference_recorded": multiples,
        "passed": bool(fitted <= 1e-8 and gated <= 1e-8),
    }


# ---------------------------------------------------------------- fits


def _forecast(family, model, df, origins, horizons) -> pd.DataFrame:
    if family == "ets":
        return model.forecast(df, origins, horizons)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.predict(df, origins, horizons, "none")


FIT = {"sarimax": fit_sarimax, "dshw": fit_dshw, "ets": fit_ets}


def run_item(df, protocol, item, run_dir) -> dict:
    """Fit, forecast, check and publish one item; a failure is published as a failure bundle."""
    family, horizons = item["family"], protocol["splits"]["horizons"]
    cand = candidate(protocol, family, item["candidate"])
    directory = Path(run_dir) / "fits" / item["identity"]
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    record = {**item, "candidate_spec": cand}
    try:
        t0 = time.perf_counter()
        model, fit_record = FIT[family](df, protocol, cand, _ts(item["cutoff"]))
        record.update(fit_record, fit_seconds=time.perf_counter() - t0)
        origins = _origins(df, item)
        t0 = time.perf_counter()
        pred = _forecast(family, model, df, origins, horizons)
        record["predict_seconds"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        if family == "sarimax":
            record["agreement"] = check_sarimax(df, model, origins, pred, horizons)
        elif family == "dshw":
            record["agreement"] = check_dshw(df, model, origins, pred, horizons)
        else:
            record["agreement"] = check_ets(df, model, origins, pred, horizons, fit_record)
        record["check_seconds"] = time.perf_counter() - t0
    except Exception as exc:
        record.update(
            status="failed",
            failure=f"{type(exc).__name__}: {exc}",
            time_cap=isinstance(exc, TimeCap),
            traceback=traceback.format_exc()[-2000:],
            wall_seconds=time.perf_counter() - started,
            process_rss_bytes=resources.process_rss(),
        )
        evidence.write_json(directory / "failed.json", record)
        return record
    target = pred.origin + pd.to_timedelta(pred.h, unit="h")
    pred = pred.assign(
        fold=item["fold"],
        stage=item["stage"],
        family=family,
        candidate=item["candidate"],
        target_time=target,
        y=df["demand"].reindex(target).to_numpy(float),
        target_imputed=df["is_imputed"].reindex(target).fillna(True).to_numpy(bool),
    )
    record.update(
        status="complete",
        rows=len(pred),
        nonfinite_forecasts=int((~np.isfinite(pred.yhat)).sum()),
        wall_seconds=time.perf_counter() - started,
        process_rss_bytes=resources.process_rss(),
    )
    evidence.atomic_write(directory / "predictions.parquet", lambda p: pred.to_parquet(p, index=False))
    evidence.write_json(directory / "measurement.json", record)
    files = {p.name: fingerprint(p) for p in sorted(directory.iterdir()) if p.is_file()}
    evidence.write_json(directory / "complete.json", {"status": "complete", "files": files})
    return record


# ---------------------------------------------------------------- selection


def scoreable(pred, ends) -> pd.DataFrame:
    m = (
        (pred.target_time < pred.fold.map(ends))
        & ~pred.target_imputed.astype(bool)
        & np.isfinite(pred.y)
        & np.isfinite(pred.yhat)
    )
    return pred[m]


def _load_bundle(run_dir, identity):
    directory = Path(run_dir) / "fits" / identity
    if (directory / "failed.json").is_file():
        return None, json.loads((directory / "failed.json").read_text())
    marker = directory / "complete.json"
    if not marker.is_file():
        return None, None
    files = json.loads(marker.read_text())["files"]
    if any(fingerprint(directory / n) != d for n, d in files.items()):
        raise ValueError(f"{identity}: file hash mismatch")
    return pd.read_parquet(directory / "predictions.parquet"), json.loads(
        (directory / "measurement.json").read_text()
    )


def development_table(run_dir, protocol) -> pd.DataFrame:
    ends = {name: b for name, _, b in blocks(protocol)}
    rows = []
    for family in FAMILIES:
        for c in protocol["families"][family]["candidates"]:
            frames, complete, converged, failures = [], True, True, []
            for name, _, _ in blocks(protocol):
                pred, record = _load_bundle(run_dir, f"dev_{family}_{c['id']}_{name}")
                if pred is None:
                    complete = False
                    failures.append(f"{name}: {record['failure'] if record else 'missing'}")
                    continue
                converged &= bool(record["converged"])
                due = pred[
                    (pred.target_time < pred.fold.map(ends)) & ~pred.target_imputed & np.isfinite(pred.y)
                ]
                if not np.isfinite(due.yhat).all():
                    complete = False
                    failures.append(f"{name}: non-finite forecasts on scoreable targets")
                frames.append(due)
            for h in protocol["splits"]["horizons"]:
                g = pd.concat(frames)[lambda d, h=h: d.h == h] if frames else pd.DataFrame()
                ok = complete and len(g) and np.isfinite(g.yhat).all()
                rows.append(
                    {
                        "family": family,
                        "candidate": c["id"],
                        "h": h,
                        "complete": bool(ok),
                        "converged": bool(converged and complete),
                        "n": len(g),
                        "mae_mw": float((g.yhat - g.y).abs().mean()) if ok else np.nan,
                        "failures": "; ".join(failures),
                    }
                )
    return pd.DataFrame(rows)


def select(table) -> list[dict]:
    chosen = []
    for (family, h), g in table.groupby(["family", "h"], sort=True):
        eligible = g[g.complete & g.converged]
        fallback = eligible.empty
        if fallback:
            eligible = g[g.complete]
        if eligible.empty:
            chosen.append(
                {"family": family, "h": int(h), "candidate": None, "status": "no complete candidate"}
            )
            continue
        win = eligible.sort_values(["mae_mw", "candidate"], kind="stable").iloc[0]
        chosen.append(
            {
                "family": family,
                "h": int(h),
                "candidate": win.candidate,
                "mae_mw": float(win.mae_mw),
                "n": int(win.n),
                "status": "selected with fallback (no converged complete candidate)"
                if fallback
                else "selected",
            }
        )
    return chosen


# ---------------------------------------------------------------- worker and supervision


def _event(path, record):
    with Path(path).open("a") as handle:
        handle.write(
            json.dumps({**record, "utc": pd.Timestamp.now(tz="UTC").isoformat()}, default=str) + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())


def _run(df, protocol, items, run_dir):
    events = Path(run_dir) / "fit_events.jsonl"
    for item in items:
        _event(events, {"event": "start", **item})
        record = run_item(df, protocol, item, run_dir)
        _event(
            events,
            {
                "event": record["status"],
                "identity": item["identity"],
                "fit_seconds": record.get("fit_seconds"),
                "converged": record.get("converged"),
                "agreement_passed": record.get("agreement", {}).get("passed"),
                "failure": record.get("failure"),
            },
        )


def worker(run_dir, protocol_path=PROTOCOL):
    protocol, _ = load_protocol(protocol_path)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    df = input_frame()
    _run(df, protocol, development_plan(protocol), run_dir)
    table = development_table(run_dir, protocol)
    table.to_csv(run_dir / "development_table.csv", index=False)
    selection = {"chosen": [r for r in select(table) if r["candidate"]], "all": select(table)}
    evidence.write_json(run_dir / "selection.json", selection)
    items = primary_plan(protocol, selection)
    evidence.write_json(
        run_dir / "primary_plan.json",
        {"selection_sha256": fingerprint(run_dir / "selection.json"), "items": items},
    )
    _run(df, protocol, items, run_dir)
    evidence.write_json(
        run_dir / "worker_finished.json",
        {"status": "finished", "fits": len(items) + len(development_plan(protocol))},
    )


def pilot_worker(run_dir, protocol_path=PROTOCOL):
    protocol, _ = load_protocol(protocol_path)
    p = protocol["pilot"]["item"]
    name, a, b = next(blk for blk in blocks(protocol) if blk[0] == p["block"])
    item = _item("development", p["family"], p["candidate"], name, a, a, b)
    item["identity"] = "pilot_" + item["identity"]
    _run(input_frame(), protocol, [item], run_dir)
    evidence.write_json(Path(run_dir) / "worker_finished.json", {"status": "finished", "fits": 1})


def timing_probe(protocol, evaluations=3) -> dict:
    """Seconds-long cost checks for DSHW objective evaluations; nothing is fitted or saved."""
    from gridcast.models.dshw import dshw_filter

    df = input_frame()
    cutoff = blocks(protocol)[0][1]
    out = {}
    for c in protocol["families"]["dshw"]["candidates"]:
        z = np.log(df.loc[df.index < cutoff, "demand"].to_numpy(float))[-int(c["span_years"] * 8766) - 336 :]
        t0 = time.perf_counter()
        for _ in range(evaluations):
            dshw_filter(z, 0.1, 0.1, 0.1)
        per = (time.perf_counter() - t0) / evaluations
        out[c["id"]] = {"seconds_per_objective": per}
    return out


def preflight(protocol_path=PROTOCOL, expected_commit=None, persistent_root=None, probe=False) -> dict:
    protocol, sha = load_protocol(protocol_path)
    blocking, warns = [], []
    git = tracking.git_state()
    if not expected_commit or git.get("commit") != expected_commit or git.get("dirty"):
        blocking.append("clean checkout at an explicitly pinned commit required")
    blocking += protocol_problems(protocol)
    environment, errors = colab_pilot.environment_record(config.ROOT / "uv.lock")
    blocking += errors
    if environment["lock_sha256"] != protocol["dataset"]["lock_sha256"]:
        blocking.append("uv.lock differs from the protocol")
    if sys.version_info[:2] != (3, 12):
        blocking.append("campaign requires the frozen Python 3.12 project environment")
    try:
        data = snapshot.verify()
    except Exception as exc:
        data = {"ok": False, "problems": [f"dataset verification: {type(exc).__name__}: {exc}"]}
    blocking += data["problems"]
    if data.get("processed_sha256") != protocol["dataset"]["processed_sha256"]:
        blocking.append("processed snapshot differs from the protocol")
    budget = protocol["execution"]
    if sys.platform == "linux":
        system = resources.linux_snapshot(disk_path=Path(persistent_root or config.RESULTS))
        admission = resources.assess(system, budget["memory_mib"], budget["cpu_threads"])
        blocking += admission["blocking"]
        warns += admission["warnings"]
    else:
        system = {"sensor": sys.platform}
        blocking.append("supervised execution requires the Linux container's process-tree RSS sensor")
    if persistent_root is not None:
        try:
            p = Path(persistent_root) / f"storage-probe-{os.getpid()}.json"
            evidence.write_json(p, {"probe": "write, fsync, atomic publication and readback"})
            ok = b"atomic publication" in p.read_bytes()
            p.unlink()
            if not ok:
                blocking.append("persistent storage readback failed")
        except OSError as exc:
            blocking.append(f"persistent storage probe failed: {exc}")
    return {
        "stage": "classical_campaign_preflight",
        "git": git,
        "protocol_sha256": sha,
        "environment": environment,
        "dataset": data,
        "resources": system,
        "timing_probe": timing_probe(protocol) if probe else None,
        "blocking": blocking,
        "warnings": warns,
        "verdict": "BLOCKED" if blocking else "CONDITIONAL" if warns else "READY",
        "fits_executed": 0,
        "plan": plan(protocol),
    }


def _launch(kind, persistent_root, expected_commit, protocol_path, wall_seconds):
    protocol, sha = load_protocol(protocol_path)
    check = preflight(protocol_path, expected_commit, persistent_root)
    if check["verdict"] == "BLOCKED":
        return {"status": "not_started", "preflight": check}
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(persistent_root) / f"classical_{kind}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    evidence.write_json(run_dir / "preflight.json", check)
    evidence.write_json(run_dir / "protocol.json", {"sha256": sha, "protocol": protocol})
    env = {**os.environ, **resources.thread_environment(protocol["execution"]["cpu_threads"])}
    sub = "_pilot" if kind == "pilot" else "_worker"
    command = [sys.executable, "-m", MODULE, sub, "--run-dir", str(run_dir), "--protocol", str(protocol_path)]
    status = supervise(command, env, run_dir, protocol["execution"]["memory_mib"], wall_seconds)
    return {"run_dir": str(run_dir), "supervisor": status, "preflight_verdict": check["verdict"]}


def pilot(persistent_root, expected_commit, protocol_path=PROTOCOL) -> dict:
    protocol, _ = load_protocol(protocol_path)
    result = _launch(
        "pilot", persistent_root, expected_commit, protocol_path, protocol["pilot"]["wall_seconds"]
    )
    if "run_dir" in result:
        fits = list((Path(result["run_dir"]) / "fits").glob("*/*.json"))
        result["fit_records"] = [
            json.loads(p.read_text()) for p in fits if p.name in ("measurement.json", "failed.json")
        ]
        evidence.write_json(Path(result["run_dir"]) / "terminal.json", result)
    return result


def execute(persistent_root, expected_commit, protocol_path=PROTOCOL, authorize=False):
    if not authorize:
        raise SystemExit("primary classical execution requires --authorize-primary-evaluation")
    protocol, _ = load_protocol(protocol_path)
    result = _launch(
        "campaign", persistent_root, expected_commit, protocol_path, protocol["execution"]["wall_seconds"]
    )
    if "run_dir" in result:
        result["inspection"] = inspect(result["run_dir"], protocol_path)
        evidence.write_json(Path(result["run_dir"]) / "terminal.json", result)
    return result


def inspect(run_dir, protocol_path=PROTOCOL) -> dict:
    protocol, _ = load_protocol(protocol_path)
    run_dir = Path(run_dir)
    items = development_plan(protocol)
    selection_path = run_dir / "selection.json"
    if selection_path.is_file():
        items += primary_plan(protocol, json.loads(selection_path.read_text()))
    complete, failed, missing, problems = [], [], [], []
    for item in items:
        try:
            pred, record = _load_bundle(run_dir, item["identity"])
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if record is None:
            missing.append(item["identity"])
        elif pred is None:
            failed.append({"identity": item["identity"], "failure": record["failure"]})
        else:
            want = len(_origins_frame(item)) * len(protocol["splits"]["horizons"])
            if len(pred) != want or pred.duplicated(["origin", "h"]).any():
                problems.append(f"{item['identity']}: prediction keys differ from its origins and horizons")
            else:
                complete.append(item["identity"])
    return {
        "status": "complete"
        if not (failed or missing or problems) and selection_path.is_file()
        else "partial",
        "selection_written": selection_path.is_file(),
        "expected": len(items),
        "complete": complete,
        "failed": failed,
        "missing": missing,
        "problems": problems,
    }


def _origins_frame(item) -> pd.DatetimeIndex:
    return pd.date_range(_ts(item["origin_start"]), _ts(item["origin_end"]), freq="h", inclusive="left")


# ---------------------------------------------------------------- scoring


def seasonal_naive(df, keys, period) -> np.ndarray:
    lag = period * np.ceil(keys.h.to_numpy() / period).astype(int)
    source = keys.origin + pd.to_timedelta(keys.h.to_numpy() - lag, unit="h")
    return df["demand"].reindex(source).to_numpy(float)


def _point(frame, by, scales):
    rows = []
    for key, g in frame.groupby(by, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        err = g.yhat - g.y
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "n": len(g),
                "mae_mw": float(err.abs().mean()),
                "rmse_mw": float(np.sqrt((err**2).mean())),
                "smape_pct": mt.smape(g.y.to_numpy(), g.yhat.to_numpy()),
                "mase": float((err.abs() / g.fold.map(scales)).mean()),
            }
        )
    return pd.DataFrame(rows)


def score(run_dir, protocol_path=PROTOCOL, reference=None, neural_run=None, destination=None) -> dict:
    protocol, sha = load_protocol(protocol_path)
    run_dir = Path(run_dir)
    out = Path(destination or run_dir / "score")
    out.mkdir(parents=True, exist_ok=True)
    check = inspect(run_dir, protocol_path)
    selection = json.loads((run_dir / "selection.json").read_text())
    fs = {f.name: f for f in folds(protocol)}
    ends = {f.name: f.test_end for f in fs.values()}
    df = input_frame()
    frames, measures = [], []
    for row in selection["chosen"]:
        for f in fs:
            pred, record = _load_bundle(run_dir, f"pri_{row['family']}_{row['candidate']}_{f}")
            if pred is None:
                continue
            measures.append(record)
            pred = pred[(pred.h == row["h"]) & (pred.origin >= fs[f].test_start)]
            frames.append(scoreable(pred, ends).assign(model=row["family"]))
    pred = pd.concat(frames, ignore_index=True)
    keys = pred[["fold", "origin", "h", "target_time", "y", "target_imputed"]].drop_duplicates(KEY)
    models = [pred]
    for name, period in (("daily_naive", 24), ("weekly_naive", 168)):
        models.append(keys.assign(model=name, yhat=seasonal_naive(df, keys, period)))
    if reference is not None:
        ref = pd.read_parquet(reference)
        ref = ref[ref.model.isin(["ridge", "lightgbm"])].assign(block="test")
        models.append(
            scoreable(ref, ends)[
                ["fold", "origin", "h", "target_time", "y", "target_imputed", "model", "yhat"]
            ]
        )
    allp = pd.concat(models, ignore_index=True)
    allp = allp[np.isfinite(allp.yhat)]
    present = allp.groupby(KEY).model.nunique()
    need = allp.groupby("h").model.nunique()
    full = present[present.values == need.reindex(present.index.get_level_values("h")).to_numpy()].index
    allp = allp[pd.MultiIndex.from_frame(allp[KEY]).isin(full)].reset_index(drop=True)
    for model, g in allp.groupby("model"):
        observed = df["demand"].reindex(pd.DatetimeIndex(g.target_time)).to_numpy(float)
        if not np.array_equal(g.y.to_numpy(float), observed):
            raise ValueError(f"{model}: observed targets differ from the processed snapshot")
    unselected = [
        {"family": r["family"], "h": r["h"], "status": r["status"]}
        for r in selection["all"]
        if not r["candidate"]
    ]

    scales, terciles = {}, {}
    for name, f in fs.items():
        hist = df.loc[(df.index >= f.train_start) & (df.index < f.cal_start)]
        y = hist.demand.where(~hist.is_imputed).to_numpy(float)
        scales[name] = mt.naive_scale(y, config.SEASONAL_PERIOD)
        terciles[name] = np.nanquantile(y, [1 / 3, 2 / 3])
    cal = calendar_frame(pd.DatetimeIndex(allp.target_time))
    allp["season"] = season_of(pd.DatetimeIndex(allp.target_time))
    allp["month"] = cal.month.to_numpy()
    allp["daypart"] = np.where((cal.hour >= 7) & (cal.hour < 19), "day", "night")
    allp["weekpart"] = np.where(cal.is_offday.to_numpy() == 1, "offday", "weekday")
    lo = allp.fold.map(lambda f: terciles[f][0])
    hi = allp.fold.map(lambda f: terciles[f][1])
    allp["demand_tercile"] = np.select([allp.y < lo, allp.y < hi], ["low", "mid"], "high")

    overall = _point(allp, ["model", "h"], scales)
    naive_mae = overall[overall.model.isin(["daily_naive", "weekly_naive"])].pivot(
        index="h", columns="model", values="mae_mw"
    )
    overall["skill_vs_daily_naive"] = 1 - overall.mae_mw / overall.h.map(naive_mae["daily_naive"])
    overall["skill_vs_weekly_naive"] = 1 - overall.mae_mw / overall.h.map(naive_mae["weekly_naive"])
    slices = pd.concat(
        [
            _point(allp, ["model", "h", s], scales).rename(columns={s: "value"}).assign(slice=s)
            for s in ("fold", "season", "month", "demand_tercile", "daypart", "weekpart")
        ],
        ignore_index=True,
    )

    paired_rows = []
    wide = allp.pivot_table(index=KEY, columns="model", values="yhat").join(
        allp.drop_duplicates(KEY).set_index(KEY).y
    )
    classical = [m for m in FAMILIES if m in wide]
    for left in classical:
        for right in ("daily_naive", "weekly_naive"):
            paired = wide.reset_index()
            paired["ae_difference"] = (paired[left] - paired.y).abs() - (paired[right] - paired.y).abs()
            b = fair.bootstrap(
                paired[["fold", "origin", "h", "ae_difference"]], days=(7, 14, 28), replicates=500, seed=0
            )
            paired_rows.append(
                b.rename(columns={"ridge_minus_lightgbm_mae_mw": "left_minus_right_mae_mw"}).assign(
                    left=left, right=right
                )
            )
    paired = pd.concat(paired_rows, ignore_index=True)

    prob = []
    sx = pred[pred.model == "sarimax"].set_index(KEY).loc[lambda d: d.index.isin(full)].reset_index()
    if len(sx) and set(QCOLS) <= set(sx):
        sx["season"] = season_of(pd.DatetimeIndex(sx.target_time))
        for key, g in [((h, "all"), g) for h, g in sx.groupby("h")] + [
            ((h, s), g) for (h, s), g in sx.groupby(["h", "season"])
        ]:
            q, y = g[QCOLS].to_numpy(float), g.y.to_numpy(float)
            rec = {"h": key[0], "season": key[1], "n": len(g), **mt.prob_metrics(y, q, config.QUANTILES)}
            rec["crossing_rate"] = float((np.diff(q, axis=1) < 0).any(axis=1).mean())
            for a in (0.2, 0.1, 0.05):
                i, j = config.QUANTILES.index(round(a / 2, 3)), config.QUANTILES.index(round(1 - a / 2, 3))
                rec[f"winkler{int(round((1 - a) * 100))}"] = float(
                    mt.interval_score(y, q[:, i], q[:, j], a).mean()
                )
            prob.append(rec)

    neural = None
    if neural_run is not None:
        pieces = [pd.read_parquet(p) for p in sorted(Path(neural_run).glob("fits/*/predictions.parquet"))]
        nn = pd.concat(pieces, ignore_index=True)
        nn = nn[nn.block == "test"].merge(pd.DataFrame(list(full), columns=KEY), on=KEY)
        nn = nn.assign(ae=(nn.yhat - nn.y).abs())
        per_seed = (
            nn.groupby(["arch", "seed", "h"]).agg(n=("ae", "size"), mae_mw=("ae", "mean")).reset_index()
        )
        neural = (
            per_seed.groupby(["arch", "h"])
            .agg(
                n=("n", "first"),
                seeds=("seed", "nunique"),
                mae_mean=("mae_mw", "mean"),
                mae_sd=("mae_mw", "std"),
            )
            .reset_index()
        )

    fit_table = pd.DataFrame(
        [
            {
                k: m.get(k)
                for k in (
                    "identity",
                    "stage",
                    "family",
                    "candidate",
                    "fold",
                    "status",
                    "converged",
                    "iterations",
                    "fit_seconds",
                    "predict_seconds",
                    "check_seconds",
                    "fit_rows",
                    "failure",
                )
            }
            | {"agreement_passed": m.get("agreement", {}).get("passed")}
            for m in _all_records(run_dir)
        ]
    )
    tables = {
        "overall": overall,
        "slices": slices,
        "paired_vs_naive": paired,
        "probabilistic_sarimax": pd.DataFrame(prob),
        "fits": fit_table,
        "development": pd.read_csv(run_dir / "development_table.csv"),
    }
    if neural is not None:
        tables["neural_context"] = neural
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    record = {
        "protocol_sha256": sha,
        "inspection": check,
        "selection": selection["all"],
        "unselected_family_horizons": unselected,
        "matched_keys_per_horizon": {
            int(h): int(n) for h, n in pd.DataFrame(list(full), columns=KEY).groupby("h").size().items()
        },
        "models": sorted(allp.model.unique()),
        "reference": {"path": str(reference), "sha256": fingerprint(Path(reference))} if reference else None,
        "neural_run": str(neural_run) if neural_run else None,
        "fits_total": len(fit_table),
        "fits_failed": int((fit_table.status == "failed").sum()),
        "fits_unconverged": int(((fit_table.status == "complete") & ~fit_table.converged.astype(bool)).sum()),
        "agreement_failures": int((fit_table.agreement_passed == False).sum()),  # noqa: E712
    }
    evidence.write_json(out / "score.json", record, replace=True)
    return {**record, "tables": {k: str(out / f"{k}.csv") for k in tables}}


def _all_records(run_dir):
    for directory in sorted((Path(run_dir) / "fits").iterdir()):
        for name in ("measurement.json", "failed.json"):
            if (directory / name).is_file():
                yield json.loads((directory / name).read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("plan")
    p = sub.add_parser("preflight")
    p.add_argument("--expected-commit")
    p.add_argument("--persistent-root")
    p.add_argument("--probe", action="store_true")
    for name in ("pilot", "execute"):
        e = sub.add_parser(name)
        e.add_argument("--expected-commit", required=True)
        e.add_argument("--persistent-root", required=True)
        if name == "execute":
            e.add_argument("--authorize-primary-evaluation", action="store_true")
    for name in ("inspect", "score", "_worker", "_pilot"):
        s = sub.add_parser(name)
        s.add_argument("--run-dir", required=True)
        s.add_argument("--protocol", default=str(PROTOCOL))
        if name == "score":
            s.add_argument("--reference")
            s.add_argument("--neural-run")
            s.add_argument("--destination")
    args = parser.parse_args(argv)
    if args.command in (None, "plan"):
        protocol, sha = load_protocol()
        result = {
            "status": "PLAN_ONLY: no fits",
            "protocol_sha256": sha,
            "problems": protocol_problems(protocol),
            **plan(protocol),
        }
    elif args.command == "preflight":
        result = preflight(PROTOCOL, args.expected_commit, args.persistent_root, args.probe)
    elif args.command == "pilot":
        result = pilot(args.persistent_root, args.expected_commit)
    elif args.command == "execute":
        result = execute(
            args.persistent_root, args.expected_commit, PROTOCOL, args.authorize_primary_evaluation
        )
    elif args.command == "inspect":
        result = inspect(args.run_dir, args.protocol)
    elif args.command == "score":
        result = score(args.run_dir, args.protocol, args.reference, args.neural_run, args.destination)
    elif args.command == "_pilot":
        return pilot_worker(args.run_dir, args.protocol)
    else:
        return worker(args.run_dir, args.protocol)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
