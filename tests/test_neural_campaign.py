import json
import sys

import numpy as np
import pandas as pd
import pytest

from gridcast.experiments import campaign_evidence as evidence
from gridcast.experiments import neural_campaign as nc
from gridcast.experiments.revalidate import fingerprint

# Recorded in the reports before primary execution; any rule change needs a new protocol version.
FROZEN_PROTOCOL_SHA256 = "3e0cc29f1d3e5012afa0f013560728df615fb2dc21566e434b06c4b18f6c0f29"


def test_protocol_is_frozen_and_matches_the_code():
    protocol, sha = nc.load_protocol()
    assert sha == FROZEN_PROTOCOL_SHA256
    assert nc.protocol_problems(protocol) == []
    items = nc.plan(protocol)
    assert len(items) == 24 and len({i["identity"] for i in items}) == 24
    assert [i["arch"] for i in items[:12]] == ["nbeats"] * 12 and items[12]["identity"] == "tcn_s0_test1"
    assert (protocol["execution"]["cpu_threads"], protocol["execution"]["memory_mib"]) == (2, 3584)
    assert protocol["execution"]["wall_seconds"] == 14400 and protocol["training"]["epochs"] == 20


def test_protocol_problems_catch_a_changed_rule():
    protocol, _ = nc.load_protocol()
    protocol["architectures"]["tcn"]["receptive_field_hours"] = 168
    protocol["splits"]["folds"]["test1"]["val_start"] = "2024-01-02"
    problems = nc.protocol_problems(protocol)
    assert any("receptive field" in p for p in problems)
    assert any("folds" in p for p in problems)


def _bundle(run_dir, identity, arch, seed, fold, frame):
    directory = run_dir / "fits" / identity
    directory.mkdir(parents=True)
    frame = frame.assign(arch=arch, seed=seed, model=f"{arch}_none")
    evidence.atomic_write(directory / "predictions.parquet", lambda p: frame.to_parquet(p, index=False))
    record = {
        "arch": arch,
        "seed": seed,
        "fold": fold,
        "fit_seconds": 1.0,
        "predict_seconds": 0.1,
        "epochs_run": 2,
        "best_val_pinball": 0.1,
        "n_params": 10,
        "rows": len(frame),
        "history": [{"epoch": 0, "train": 0.2, "val": 0.1}, {"epoch": 1, "train": 0.15, "val": 0.1}],
    }
    evidence.write_json(directory / "measurement.json", record)
    files = {p.name: fingerprint(p) for p in directory.iterdir()}
    evidence.write_json(directory / "complete.json", {"status": "complete", "files": files})


def _predictions(fold, horizons, offset):
    keys = nc.expected_keys(fold, horizons).to_frame(index=False)
    keys["fold"] = fold.name
    keys["target_time"] = keys.origin + pd.to_timedelta(keys.h, unit="h")
    keys["block"] = np.where(keys.origin >= fold.test_start, "test", "cal")
    keys["y"] = 1000.0
    keys["yhat"] = 1000.0 + offset
    keys["target_imputed"] = False
    return keys


def test_inspect_and_score_use_matched_keys_and_label_partial_runs(tmp_path, monkeypatch):
    protocol, _ = nc.load_protocol()
    folds = nc.folds(protocol)[:1]
    protocol["splits"]["folds"] = {"test1": protocol["splits"]["folds"]["test1"]}
    protocol["training"]["seeds"] = [0, 1]
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol))
    horizons = protocol["splits"]["horizons"]
    run = tmp_path / "run"
    base = _predictions(folds[0], horizons, 10.0)
    _bundle(run, "nbeats_s0_test1", "nbeats", 0, "test1", base)
    gap = base.copy()
    imputed = (gap.block == "test") & (gap.h == 1)
    gap.loc[imputed.idxmax(), "target_imputed"] = True
    _bundle(run, "nbeats_s1_test1", "nbeats", 1, "test1", gap.assign(yhat=gap.y - 20.0))
    _bundle(run, "tcn_s0_test1", "tcn", 0, "test1", base.assign(yhat=base.y + 30.0))

    check = nc.inspect(run, path)
    assert check["status"] == "partial" and check["missing"] == ["tcn_s1_test1"]
    reference = tmp_path / "reference.parquet"
    base.drop(columns="block").assign(model="ridge", yhat=base.y + 5.0).to_parquet(reference)
    result = nc.score(run, path, reference=str(reference), destination=tmp_path / "score")
    summary = pd.read_csv(tmp_path / "score" / "by_seed.csv")
    scored = base[(base.block == "test") & (base.target_time < folds[0].test_end)]
    expected = scored.groupby("h").size().to_dict()
    expected[1] -= 1
    assert result["matched_keys_per_horizon"] == expected
    assert summary.groupby("h").n.nunique().eq(1).all()
    assert set(summary.mae_mw.round(6)) == {10.0, 20.0, 30.0}
    np.testing.assert_allclose(summary.rmse_mw, summary.mae_mw)
    ref = pd.read_csv(tmp_path / "score" / "reference.csv")
    assert ref.set_index("h").n.to_dict() == expected and np.allclose(ref.mae_mw, 5.0)


def test_inspect_rejects_altered_bundle(tmp_path):
    protocol, _ = nc.load_protocol()
    fold = nc.folds(protocol)[0]
    run = tmp_path / "run"
    _bundle(
        run, "nbeats_s0_test1", "nbeats", 0, "test1", _predictions(fold, protocol["splits"]["horizons"], 1.0)
    )
    (run / "fits" / "nbeats_s0_test1" / "measurement.json").write_text("{}")
    check = nc.inspect(run)
    assert check["problems"] == ["nbeats_s0_test1: file hash mismatch"] and len(check["missing"]) == 23


@pytest.mark.parametrize(
    ("rss", "wall", "reason"),
    [
        (lambda pid: 10, 0.5, "wall-time cap reached"),
        (lambda pid: 2**40, 60, "process-tree RSS reached memory cap"),
    ],
)
def test_supervisor_stops_worker_at_caps(tmp_path, rss, wall, reason):
    status = nc.supervise(
        [sys.executable, "-c", "import time; time.sleep(30)"], None, tmp_path, 4096, wall, rss=rss, poll=0.05
    )
    assert status["status"] == "terminated" and status["reason"].startswith(reason)
    assert json.loads((tmp_path / "supervisor.json").read_text())["status"] == "terminated"


def test_supervisor_reports_a_clean_exit_when_rss_reads_zero_at_shutdown(tmp_path):
    status = nc.supervise(
        [sys.executable, "-c", "pass"], None, tmp_path, 4096, 60, rss=lambda pid: 0, poll=0.05
    )
    assert status["status"] == "exited" and status["exit_code"] == 0 and status["reason"] is None


def test_run_fit_publishes_a_complete_bundle_with_full_coverage(frame, fold, tmp_path):
    pytest.importorskip("torch")
    protocol, _ = nc.load_protocol()
    protocol["splits"]["folds"] = {
        fold.name: {
            k: str(getattr(fold, k))
            for k in ("train_start", "val_start", "cal_start", "test_start", "test_end")
        }
    }
    protocol["training"]["epochs"] = 1
    protocol["training"]["torch_threads"] = 1  # two-thread macOS tensor construction crashed in the smoke
    item = {"identity": f"nbeats_s0_{fold.name}", "arch": "nbeats", "seed": 0, "fold": fold.name}
    record = nc.run_fit(frame, protocol, item, tmp_path)
    directory = tmp_path / "fits" / item["identity"]
    assert json.loads((directory / "complete.json").read_text())["status"] == "complete"
    pred = pd.read_parquet(directory / "predictions.parquet")
    want = nc.expected_keys(nc.folds(protocol)[0], protocol["splits"]["horizons"])
    assert pd.MultiIndex.from_frame(pred[["origin", "h"]]).sort_values().equals(want.sort_values())
    assert np.isfinite(pred.yhat).all() and set(pred.seed) == {0}
    assert record["epochs_run"] == 1 and len(record["history"]) == 1 and record["torch_threads"] == 1
