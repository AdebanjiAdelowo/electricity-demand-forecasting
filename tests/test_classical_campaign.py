import copy
import json

import numpy as np
import pandas as pd
import pytest

from gridcast.experiments import classical_campaign as cc

# Recorded in the reports before any scored fit; any rule change needs a new protocol version.
FROZEN_PROTOCOL_SHA256 = "67136b1d7c918d5e104a3a2ee3e76d323f9177072a98aed6d4e9b12e9eae3f2d"


def small_protocol():
    """The frozen protocol with spans and iteration caps shrunk for synthetic data."""
    protocol, _ = cc.load_protocol()
    p = copy.deepcopy(protocol)
    for c in p["families"]["sarimax"]["candidates"]:
        c["span_days"] = 20 if c["span_days"] == 365 else 15
    p["families"]["sarimax"]["estimation"]["maxiter"] = 5
    p["families"]["sarimax"]["filter_warmup_days"] = 10
    for c in p["families"]["dshw"]["candidates"]:
        c["span_years"] = 0.1
    p["families"]["dshw"]["estimation"]["maxiter"] = 20
    for c in p["families"]["ets"]["candidates"]:
        c["span_days"] = 40
    return p


def dev_item(family, cid, start="2024-03-01", days=4):
    a = pd.Timestamp(start, tz="UTC")
    return cc._item("development", family, cid, "dev1", a, a, a + pd.Timedelta(days=days))


def test_protocol_is_frozen_and_matches_the_code():
    protocol, sha = cc.load_protocol()
    assert sha == FROZEN_PROTOCOL_SHA256
    assert cc.protocol_problems(protocol) == []
    plan = cc.plan(protocol)
    assert len(plan["development_fits"]) == (6 + 3 + 2) * 3
    assert len({i["identity"] for i in plan["development_fits"]}) == 33
    assert plan["primary_fit_upper_bound"]["total"] == (4 + 3 + 2) * 4
    s = protocol["families"]["sarimax"]["candidates"]
    assert {(tuple(c["order"]), tuple(c["seasonal_order"]), c["span_days"]) for c in s} == {
        ((1, 0, 1), (0, 1, 1, 24), 365),
        ((2, 0, 1), (0, 1, 1, 24), 365),
        ((1, 0, 1), (0, 1, 0, 24), 365),
        ((2, 0, 1), (0, 1, 0, 24), 365),
        ((1, 0, 1), (0, 1, 1, 24), 180),
        ((2, 0, 1), (0, 1, 1, 24), 180),
    }


def test_protocol_problems_catch_a_changed_rule():
    protocol, _ = cc.load_protocol()
    protocol["families"]["sarimax"]["candidates"].pop()
    protocol["families"]["ets"]["candidates"][0]["seasonal_period"] = 12
    protocol["splits"]["development_blocks"][-1][2] = "2024-07-01T00:00:00Z"
    problems = cc.protocol_problems(protocol)
    assert any("six" in p for p in problems)
    assert any("period" in p for p in problems)
    assert any("overlaps" in p for p in problems)


@pytest.mark.parametrize(("family", "cid"), [("sarimax", "S5"), ("dshw", "D1"), ("ets", "E1"), ("ets", "E2")])
def test_each_family_publishes_a_checked_bundle(frame, tmp_path, family, cid):
    protocol = small_protocol()
    item = dev_item(family, cid)
    record = cc.run_item(frame[["demand", "is_imputed"]], protocol, item, tmp_path)
    assert record["status"] == "complete", record.get("failure")
    assert record["agreement"]["passed"], record["agreement"]
    assert isinstance(record["converged"], bool) and record["fit_end"] < item["cutoff"]
    directory = tmp_path / "fits" / item["identity"]
    assert json.loads((directory / "complete.json").read_text())["status"] == "complete"
    pred = pd.read_parquet(directory / "predictions.parquet")
    assert len(pred) == 4 * 24 * 4 and np.isfinite(pred.yhat).all()
    if family == "ets" and cid == "E1":
        assert record["agreement"]["seasonal_multiple_horizon_max_abs_log_difference_recorded"] >= 0


@pytest.mark.parametrize("family", ["sarimax", "dshw", "ets"])
def test_forecasts_use_only_data_through_the_origin(frame, family):
    protocol = small_protocol()
    cid = protocol["families"][family]["candidates"][0]["id"]
    item = dev_item(family, cid)
    df = frame[["demand", "is_imputed"]]
    model, _ = cc.FIT[family](df, protocol, cc.candidate(protocol, family, cid), cc._ts(item["cutoff"]))
    origins = cc._origins(df, item)
    o = origins[len(origins) // 2]
    later = df.copy()
    later.loc[later.index > o, "demand"] *= 1.5
    base = cc._forecast(family, model, df, origins, [1, 24, 48, 168])
    moved = cc._forecast(family, model, later, origins, [1, 24, 48, 168])
    keep = base.origin <= o
    np.testing.assert_allclose(base.yhat[keep], moved.yhat[keep], rtol=1e-12)
    assert not np.allclose(base.yhat[~keep], moved.yhat[~keep])


def test_time_cap_and_errors_publish_failure_bundles(frame, tmp_path):
    protocol = small_protocol()
    protocol["convergence"]["per_fit_optimizer_seconds"] = 0
    item = dev_item("dshw", "D1")
    record = cc.run_item(frame[["demand", "is_imputed"]], protocol, item, tmp_path)
    assert record["status"] == "failed" and record["time_cap"]
    saved = json.loads((tmp_path / "fits" / item["identity"] / "failed.json").read_text())
    assert saved["failure"].startswith("TimeCap")
    assert not (tmp_path / "fits" / item["identity"] / "complete.json").exists()


def test_selection_requires_convergence_then_falls_back_and_breaks_ties_by_id():
    rows = [
        ("sarimax", "S1", 1, True, False, 100.0),
        ("sarimax", "S2", 1, True, True, 120.0),
        ("sarimax", "S3", 1, False, False, np.nan),
        ("dshw", "D1", 1, True, False, 90.0),
        ("dshw", "D2", 1, True, False, 80.0),
        ("ets", "E1", 1, True, True, 50.0),
        ("ets", "E2", 1, True, True, 50.0),
    ]
    table = pd.DataFrame(
        rows, columns=["family", "candidate", "h", "complete", "converged", "mae_mw"]
    ).assign(n=10)
    chosen = {r["family"]: r for r in cc.select(table)}
    assert chosen["sarimax"]["candidate"] == "S2" and chosen["sarimax"]["status"] == "selected"
    assert chosen["dshw"]["candidate"] == "D2" and "fallback" in chosen["dshw"]["status"]
    assert chosen["ets"]["candidate"] == "E1"


def test_worker_and_score_end_to_end_on_matched_keys(frame, tmp_path, monkeypatch):
    protocol = small_protocol()
    protocol["families"]["sarimax"]["candidates"] = protocol["families"]["sarimax"]["candidates"][4:5]
    protocol["families"]["dshw"]["candidates"] = protocol["families"]["dshw"]["candidates"][:1]
    protocol["families"]["ets"]["candidates"] = protocol["families"]["ets"]["candidates"][:1]
    protocol["splits"]["development_blocks"] = [["dev1", "2024-03-01T00:00:00Z", "2024-03-11T00:00:00Z"]]
    protocol["splits"]["folds"] = {
        "f1": {
            "train_start": "2023-01-02",
            "val_start": "2024-03-10",
            "cal_start": "2024-03-20",
            "test_start": "2024-04-01",
            "test_end": "2024-04-12",
        }
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol))
    df = frame[["demand", "is_imputed"]].copy()
    df.loc["2024-04-05 10:00", "is_imputed"] = True
    monkeypatch.setattr(cc, "input_frame", lambda: df)
    run = tmp_path / "run"
    cc.worker(run, path)
    check = cc.inspect(run, path)
    assert check["status"] == "complete", check
    assert len(check["complete"]) == 3 + 3

    end = pd.Timestamp("2024-04-12", tz="UTC")
    origins = pd.date_range(pd.Timestamp("2024-04-01", tz="UTC"), end, freq="h", inclusive="left")
    keys = pd.MultiIndex.from_product([origins, [1, 24, 48, 168]], names=["origin", "h"]).to_frame(
        index=False
    )
    keys["fold"] = "f1"
    keys["target_time"] = keys.origin + pd.to_timedelta(keys.h, unit="h")
    keys["y"] = df.demand.reindex(keys.target_time).to_numpy()
    keys["target_imputed"] = df.is_imputed.reindex(keys.target_time).to_numpy(bool)
    keys["regime"] = "none"
    ref = pd.concat([keys.assign(model=m, yhat=keys.y + d) for m, d in (("ridge", 5.0), ("lightgbm", -7.0))])
    ref.to_parquet(tmp_path / "reference.parquet")

    result = cc.score(run, path, reference=tmp_path / "reference.parquet", destination=tmp_path / "score")
    due = keys[(keys.target_time < end) & ~keys.target_imputed]
    assert result["matched_keys_per_horizon"] == due.groupby("h").size().to_dict()
    overall = pd.read_csv(tmp_path / "score" / "overall.csv")
    assert set(overall.model) == {
        "sarimax",
        "dshw",
        "ets",
        "daily_naive",
        "weekly_naive",
        "ridge",
        "lightgbm",
    }
    assert overall.groupby("h").n.nunique().eq(1).all()
    np.testing.assert_allclose(overall[overall.model == "ridge"].mae_mw, 5.0)
    paired = pd.read_csv(tmp_path / "score" / "paired_vs_naive.csv")
    assert set(zip(paired.left, paired.right, strict=True)) == {
        (m, n) for m in ("sarimax", "dshw", "ets") for n in ("daily_naive", "weekly_naive")
    }
    assert result["fits_failed"] == 0 and result["fits_total"] == 6
    prob = pd.read_csv(tmp_path / "score" / "probabilistic_sarimax.csv")
    assert {"cov90", "winkler90", "crossing_rate"} <= set(prob.columns)
