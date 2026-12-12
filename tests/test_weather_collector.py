import copy
import gzip
import hashlib
import json

import pandas as pd
import pytest

from gridcast import config
from gridcast.experiments import weather_collector as wc

PROTOCOL = wc.load_protocol()


class Response:
    def __init__(self, payload, status=200):
        self.content = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.status_code = status

    def json(self):
        return json.loads(self.content)


def small_protocol(backfill_start="2026-12-06T00:00:00Z"):
    p = copy.deepcopy(PROTOCOL)
    p["collector"]["backfill_start_utc"] = backfill_start
    p["collector"]["backfill_max_runs_per_poll"] = 2
    p["weather"]["models"] = {"ecmwf_ifs": {"role": "primary", "forecast_hours": 24}}
    return p


def fake_get(latest, bad_runs=(), calls=None, null_runs=()):
    latest = pd.Timestamp(latest)

    def get(url, params):
        if calls is not None:
            calls.append((url, dict(params)))
        if url.endswith("meta.json"):
            t = int(latest.timestamp())
            return Response(
                {
                    "last_run_initialisation_time": t,
                    "last_run_availability_time": t + 6 * 3600,
                    "last_run_modification_time": t + 6 * 3600,
                }
            )
        if params["run"] in bad_runs:
            return Response({"error": True, "reason": "The requested model run is not available"}, 400)
        init = pd.Timestamp(params["run"], tz="UTC")
        hours = params["forecast_hours"]
        times = pd.date_range(init, periods=hours, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
        value = (lambda i: None) if params["run"] in null_runs else (lambda i: 20.0 + i)
        site = {"hourly": {"time": times, **{v: [value(i) for i in range(hours)] for v in params["hourly"].split(",")}}}
        return Response([site] * len(config.WEATHER_POINTS))

    return get


PROTOCOL_SHA256 = "1e06f46019a7ad3cd32629f0971bafc9c37f359787284913bde4c5624f4369b3"


def test_protocol_is_frozen():
    assert hashlib.sha256(wc.PROTOCOL.read_bytes()).hexdigest() == PROTOCOL_SHA256


def test_protocol_is_internally_consistent():
    p = PROTOCOL
    assert p["window"]["horizons"] == config.HEADLINE_HORIZONS
    folds = p["window"]["folds"]
    assert folds[0]["start_utc"] == p["window"]["origin_start_utc"]
    assert folds[-1]["end_utc"] == p["window"]["origin_end_utc"]
    assert all(a["end_utc"] == b["start_utc"] for a, b in zip(folds, folds[1:], strict=False))
    assert pd.Timestamp(p["window"]["origin_start_utc"]) >= pd.Timestamp("2026-07-08T00:00Z")
    assert pd.Timestamp(p["demand"]["download_not_before_utc"]) > pd.Timestamp(p["window"]["target_end_utc"])
    need = max(p["window"]["horizons"]) + max(p["availability"]["latency_sensitivity_hours"]) + p["weather"]["run_cycle_hours"]
    assert all(m["forecast_hours"] >= need for m in p["weather"]["models"].values())
    assert p["weather"]["variables"] == config.WEATHER_VARS
    assert p["collector"]["collection_end_utc"] == p["window"]["origin_end_utc"]
    for name, key in [
        ("fair_model_comparison.json", p["comparison"]["candidate_definitions_sha256"]),
        ("interval_validation_selection_2026-10.json", p["intervals_168h"]["interval_selection_sha256"]),
    ]:
        assert hashlib.sha256((config.ROOT / "configs" / name).read_bytes()).hexdigest() == key


def test_poll_fetches_latest_first_then_bounded_backfill(tmp_path):
    p = small_protocol()
    calls = []
    s = wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z", calls=calls), now="2026-12-07T19:00Z")
    fetched = s["models"]["ecmwf_ifs"]["fetched"]
    assert fetched[0] == "2026-12-07T12:00:00+00:00"
    assert len(fetched) == 3  # latest plus two backfill runs
    assert s["models"]["ecmwf_ifs"]["still_missing"] == 4  # 7 expected runs from 6 Dec 00 UTC
    stored = wc.stored_runs(tmp_path, "ecmwf_ifs")
    raw = gzip.decompress(wc.run_path(tmp_path, "ecmwf_ifs", stored[-1]).read_bytes())
    record = [r for r in wc._read_jsonl(tmp_path / "fetches.jsonl") if r["init_utc"] == stored[-1].isoformat()][0]
    assert hashlib.sha256(raw).hexdigest() == record["sha256"]
    run_calls = [c for c in calls if not c[0].endswith("meta.json")]
    assert run_calls[0][1]["models"] == "ecmwf_ifs" and run_calls[0][1]["timezone"] == "GMT"

    wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z"), now="2026-12-07T20:00Z")
    wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z"), now="2026-12-07T21:00Z")
    assert len(wc.stored_runs(tmp_path, "ecmwf_ifs")) == 7
    again = wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z"), now="2026-12-07T22:00Z")
    assert again["models"]["ecmwf_ifs"]["fetched"] == []


def test_failed_runs_are_logged_not_stored(tmp_path):
    p = small_protocol(backfill_start="2026-12-07T06:00:00Z")
    s = wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z", bad_runs={"2026-12-07T06:00"}), now="2026-12-07T19:00Z")
    assert s["models"]["ecmwf_ifs"]["failed"] == ["2026-12-07T06:00:00+00:00"]
    assert wc.stored_runs(tmp_path, "ecmwf_ifs") == [pd.Timestamp("2026-12-07T12:00Z")]
    errors = wc._read_jsonl(tmp_path / "errors.jsonl")
    assert errors and errors[0]["http_status"] == 400


def test_all_null_runs_are_rejected(tmp_path):
    p = small_protocol(backfill_start="2026-12-07T12:00:00Z")
    s = wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z", null_runs={"2026-12-07T12:00"}), now="2026-12-07T19:00Z")
    assert s["models"]["ecmwf_ifs"]["failed"] == ["2026-12-07T12:00:00+00:00"]
    assert any("has no values" in x for x in wc._read_jsonl(tmp_path / "errors.jsonl")[0]["problems"])


def test_runs_failing_checks_are_retried_six_hours_apart_three_times(tmp_path):
    p = small_protocol(backfill_start="2026-12-07T06:00:00Z")
    get = fake_get("2026-12-07T12:00Z", null_runs={"2026-12-07T06:00"})
    bad = ["2026-12-07T06:00:00+00:00"]

    def failed(now):
        return wc.poll(tmp_path, p, get, now=now)["models"]["ecmwf_ifs"]["failed"]

    assert failed("2026-12-07T19:00Z") == bad
    assert failed("2026-12-07T19:15Z") == []  # waiting, so a short gap does not use up attempts
    assert wc.status(tmp_path, p, now="2026-12-07T19:15Z")["models"]["ecmwf_ifs"]["missing"] == 1
    assert failed("2026-12-08T01:00Z") == bad
    assert wc.unavailable_runs(tmp_path, "ecmwf_ifs") == set()
    assert failed("2026-12-08T07:00Z") == bad
    assert wc.unavailable_runs(tmp_path, "ecmwf_ifs") == {pd.Timestamp("2026-12-07T06:00Z")}
    assert failed("2026-12-08T13:00Z") == []
    m = wc.status(tmp_path, p, now="2026-12-07T22:00Z")["models"]["ecmwf_ifs"]
    assert m["unavailable"] == 1 and m["missing"] == 0


def test_offline_poll_stops_after_one_request(tmp_path):
    import requests

    calls = []

    def offline(url, params):
        calls.append(url)
        raise requests.exceptions.ConnectionError("cannot resolve host")

    p = small_protocol()
    p["weather"]["models"]["ncep_gfs013"] = {"role": "secondary", "forecast_hours": 24}
    s = wc.poll(tmp_path, p, offline, now="2026-12-07T19:00Z")
    assert s["status"] == "offline" and len(calls) == 1
    report = wc.status(tmp_path, p, now="2026-12-07T19:00Z")
    assert report["offline_polls"] == 1 and report["errors"] == 0


def test_network_errors_do_not_mark_runs_unavailable(tmp_path):
    p = small_protocol(backfill_start="2026-12-07T12:00:00Z")

    def offline(url, params):
        raise ConnectionError("no network")

    for hour in (19, 20, 21):
        wc.poll(tmp_path, p, offline, now=f"2026-12-07T{hour}:00Z")
    assert wc.unavailable_runs(tmp_path, "ecmwf_ifs") == set()
    s = wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z"), now="2026-12-07T22:00Z")
    assert s["models"]["ecmwf_ifs"]["fetched"] == ["2026-12-07T12:00:00+00:00"]


def test_network_error_during_run_fetch_is_logged(tmp_path):
    p = small_protocol(backfill_start="2026-12-07T12:00:00Z")
    online = fake_get("2026-12-07T12:00Z")

    def flaky(url, params):
        if url.endswith("meta.json"):
            return online(url, params)
        raise ConnectionError("dropped")

    s = wc.poll(tmp_path, p, flaky, now="2026-12-07T19:00Z")
    assert s["models"]["ecmwf_ifs"]["failed"] == ["2026-12-07T12:00:00+00:00"]
    assert "request_error" in wc._read_jsonl(tmp_path / "errors.jsonl")[0]
    assert wc.unavailable_runs(tmp_path, "ecmwf_ifs") == set()


def test_availability_is_first_observed_poll_or_assumed_lag(tmp_path):
    p = small_protocol(backfill_start="2026-12-07T06:00:00Z")
    wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z"), now="2026-12-07T19:00Z")
    wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z"), now="2026-12-07T20:00Z")
    a = wc.availability(tmp_path, p, "ecmwf_ifs").set_index("issue_time")
    observed = a.loc[pd.Timestamp("2026-12-07T12:00Z")]
    assert observed.availability == "observed"
    assert observed.available_at == pd.Timestamp("2026-12-07T19:00Z")  # our poll, not the provider's 18:00 claim
    assumed = a.loc[pd.Timestamp("2026-12-07T06:00Z")]
    assert assumed.availability == "assumed"
    assert assumed.available_at == pd.Timestamp("2026-12-07T18:00Z")  # 6 UTC plus the 12-hour lag


def test_archive_matches_issued_schema_and_strict_mode(tmp_path):
    p = small_protocol(backfill_start="2026-12-07T06:00:00Z")
    wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z"), now="2026-12-07T19:00Z")
    archive = wc.build_archive(tmp_path, p, "ecmwf_ifs")
    assert set(archive.issue_time) == {pd.Timestamp("2026-12-07T06:00Z"), pd.Timestamp("2026-12-07T12:00Z")}
    assert (archive.valid_time > archive.issue_time).all()
    assert {"temp", "rh", "wind", "tmin", "tmax"} <= set(archive.columns)
    first = archive[archive.issue_time == pd.Timestamp("2026-12-07T12:00Z")].sort_values("valid_time").iloc[0]
    assert first.temp == pytest.approx(20.5)  # hour-ending mean of the 0 h and 1 h values
    strict = wc.build_archive(tmp_path, p, "ecmwf_ifs", strict=True)
    assert set(strict.availability) == {"observed"}


def test_collection_stops_after_window(tmp_path):
    p = small_protocol()
    s = wc.poll(tmp_path, p, fake_get("2028-01-01T00:00Z"), now="2028-01-01T00:00Z")
    assert s["status"] == "collection finished"
    assert not (tmp_path / "runs").exists()


def test_concurrent_poll_is_refused(tmp_path):
    import fcntl

    tmp_path.mkdir(exist_ok=True)
    with (tmp_path / ".lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="another collector poll"):
            wc.poll(tmp_path, small_protocol(), fake_get("2026-12-07T12:00Z"), now="2026-12-07T19:00Z")


def test_status_counts_missing_runs(tmp_path):
    p = small_protocol(backfill_start="2026-12-07T00:00:00Z")
    wc.poll(tmp_path, p, fake_get("2026-12-07T12:00Z"), now="2026-12-07T19:00Z")
    report = wc.status(tmp_path, p, now="2026-12-07T19:00Z")
    m = report["models"]["ecmwf_ifs"]
    assert m["stored_runs"] == 3 and m["observed"] == 1 and m["assumed"] == 2
    assert m["provider_lag_hours_median"] == 6.0
