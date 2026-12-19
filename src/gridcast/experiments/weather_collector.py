"""Collector of issued Open-Meteo forecast runs for the prospective window.

Each ``poll`` reads the provider's metadata for every protocol model, appends
what it saw to ``availability.jsonl`` and stores any run it does not yet hold,
newest first, then backfills missed runs. Raw responses are kept gzip-compressed
with the SHA-256 of the uncompressed bytes. A run's publication time is never
taken from the provider: it is the first poll at which the metadata reported
the run as latest (``observed``), or initialization plus the protocol's
assumed lag (``assumed``). Polls by the cloud availability logger count too,
once ``sync-cloud`` has copied its log into ``cloud_availability.jsonl``.

Commands: ``plan`` (default, no network), ``poll``, ``status``, ``sync-cloud``
and ``archive --model``. Rules are frozen in ``configs/prospective_weather_window.json``.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast import config
from gridcast.data.weather import SHORT, aggregate_points
from gridcast.experiments import campaign_evidence as evidence
from gridcast.features.available_weather import validate_archive

PROTOCOL = config.ROOT / "configs" / "prospective_weather_window.json"
OUT = config.RESULTS / "prospective_weather"
RUN_FORMAT = "%Y%m%dT%H"
MAX_ATTEMPTS = 3  # responses that arrive but fail checks; network errors do not count
RETRY_HOURS = 6  # wait between attempts at a run that failed its checks
CLOUD_LOG = "cloud_availability.jsonl"


def load_protocol(path=PROTOCOL) -> dict:
    return json.loads(Path(path).read_text())


def _utc(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _default_get():
    import requests
    import urllib3.util.connection as conn

    conn.allowed_gai_family = lambda: __import__("socket").AF_INET
    return lambda url, params: requests.get(url, params=params, timeout=90)


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@contextmanager
def _lock(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another collector poll is running") from exc
        yield


def run_path(out: Path, model: str, init: pd.Timestamp) -> Path:
    return Path(out) / "runs" / model / f"{init.strftime(RUN_FORMAT)}.json.gz"


def stored_runs(out: Path, model: str) -> list[pd.Timestamp]:
    folder = Path(out) / "runs" / model
    if not folder.exists():
        return []
    return sorted(
        pd.Timestamp(p.name.removesuffix(".json.gz")).tz_localize("UTC") for p in folder.glob("*.json.gz")
    )


def failed_checks(out: Path, model: str) -> dict[pd.Timestamp, list[pd.Timestamp]]:
    """Times at which each run's response arrived but failed the checks."""
    failures: dict[pd.Timestamp, list[pd.Timestamp]] = {}
    for row in _read_jsonl(Path(out) / "errors.jsonl"):
        if row.get("model") == model and "init_utc" in row and "http_status" in row:
            failures.setdefault(_utc(row["init_utc"]), []).append(_utc(row.get("poll_utc", row["fetched_utc"])))
    return failures


def unavailable_runs(out: Path, model: str) -> set[pd.Timestamp]:
    """Runs whose responses arrived but failed the checks MAX_ATTEMPTS times; no longer retried."""
    return {init for init, times in failed_checks(out, model).items() if len(times) >= MAX_ATTEMPTS}


def is_offline(exc: Exception) -> bool:
    """Whether the host could not be reached at all, as opposed to a slow or bad response."""
    import requests

    return isinstance(exc, (ConnectionError, requests.exceptions.ConnectionError))


def expected_runs(protocol: dict, latest: pd.Timestamp) -> pd.DatetimeIndex:
    c = protocol["collector"]
    step = f"{protocol['weather']['run_cycle_hours']}h"
    end = min(latest, _utc(c["collection_end_utc"]))
    return pd.date_range(_utc(c["backfill_start_utc"]), end, freq=step)


def run_params(protocol: dict, model: str, init: pd.Timestamp) -> dict:
    sites = list(config.WEATHER_POINTS.values())
    return {
        "latitude": ",".join(f"{s[0]:.2f}" for s in sites),
        "longitude": ",".join(f"{s[1]:.2f}" for s in sites),
        "hourly": ",".join(protocol["weather"]["variables"]),
        "models": model,
        "run": init.strftime("%Y-%m-%dT%H:%M"),
        "forecast_hours": protocol["weather"]["models"][model]["forecast_hours"],
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }


def check_payload(payload, protocol: dict, model: str) -> list[str]:
    """Problems with a Single Runs response; an empty list means it is usable."""
    items = payload if isinstance(payload, list) else [payload]
    hours = protocol["weather"]["models"][model]["forecast_hours"]
    problems = []
    if len(items) != len(config.WEATHER_POINTS):
        problems.append(f"expected {len(config.WEATHER_POINTS)} sites, got {len(items)}")
    for i, item in enumerate(items):
        if not isinstance(item, dict) or item.get("error"):
            problems.append(f"site {i}: {item.get('reason') if isinstance(item, dict) else 'not an object'}")
            continue
        hourly = item.get("hourly", {})
        if len(hourly.get("time", [])) != hours:
            problems.append(f"site {i}: {len(hourly.get('time', []))} hours, expected {hours}")
        for var in protocol["weather"]["variables"]:
            values = hourly.get(var, [])
            if len(values) != hours:
                problems.append(f"site {i}: {var} missing or short")
            elif all(v is None for v in values):
                problems.append(f"site {i}: {var} has no values")
    return problems


def fetch_run(out: Path, protocol: dict, model: str, init: pd.Timestamp, get, reason: str, now: pd.Timestamp) -> dict:
    started = _now()
    try:
        response = get(protocol["weather"]["single_runs_url"], run_params(protocol, model, init))
    except Exception as exc:  # noqa: BLE001 - network failure: log and retry on a later poll
        record = {"model": model, "init_utc": init.isoformat(), "reason": reason,
                  "poll_utc": now.isoformat(), "fetched_utc": started.isoformat(), "request_error": repr(exc)}
        _append(out / "errors.jsonl", record)
        return {**record, "stored": False}
    body = response.content
    record = {
        "model": model,
        "init_utc": init.isoformat(),
        "reason": reason,
        "poll_utc": now.isoformat(),
        "fetched_utc": started.isoformat(),
        "http_status": response.status_code,
        "bytes": len(body),
    }
    problems = []
    if response.status_code != 200:
        problems.append(f"HTTP {response.status_code}: {body[:200]!r}")
    else:
        try:
            problems = check_payload(json.loads(body), protocol, model)
        except ValueError as exc:
            problems.append(f"invalid JSON: {exc}")
    if problems:
        _append(out / "errors.jsonl", {**record, "problems": problems})
        return {**record, "stored": False, "problems": problems}
    record["sha256"] = hashlib.sha256(body).hexdigest()
    evidence.atomic_write(run_path(out, model, init), lambda p: p.write_bytes(gzip.compress(body, mtime=0)))
    _append(out / "fetches.jsonl", record)
    return {**record, "stored": True}


def poll(out=OUT, protocol=None, get=None, now=None) -> dict:
    """One collection cycle: metadata for every model, then the latest run, then backfill."""
    protocol = protocol or load_protocol()
    get = get or _default_get()
    out = Path(out)
    now = _utc(now) if now is not None else _now()
    c = protocol["collector"]
    if now >= _utc(c["collection_end_utc"]):
        return {"poll_utc": now.isoformat(), "status": "collection finished"}
    summary = {"poll_utc": now.isoformat(), "models": {}}
    with _lock(out):
        budget = int(c["backfill_max_runs_per_poll"])
        for model in protocol["weather"]["models"]:
            result = {"fetched": [], "failed": []}
            try:
                meta = get(protocol["weather"]["metadata_url"].format(model=model), {}).json()
                latest = pd.Timestamp(meta["last_run_initialisation_time"], unit="s", tz="UTC")
            except Exception as exc:  # noqa: BLE001 - record any metadata failure and continue
                if is_offline(exc):
                    summary.update(status="offline", offline_error=repr(exc))
                    break
                _append(out / "errors.jsonl", {"poll_utc": now.isoformat(), "model": model, "metadata_error": repr(exc)})
                result["metadata_error"] = repr(exc)
                summary["models"][model] = result
                continue
            _append(
                out / "availability.jsonl",
                {
                    "poll_utc": now.isoformat(),
                    "model": model,
                    "latest_init_utc": latest.isoformat(),
                    "provider_availability_utc": pd.Timestamp(meta["last_run_availability_time"], unit="s", tz="UTC").isoformat(),
                    "provider_modification_utc": pd.Timestamp(meta["last_run_modification_time"], unit="s", tz="UTC").isoformat(),
                },
            )
            have = set(stored_runs(out, model)) | unavailable_runs(out, model)
            missing = [t for t in reversed(expected_runs(protocol, latest)) if t not in have]
            recent = now - pd.Timedelta(hours=RETRY_HOURS)
            waiting = {t for t, times in failed_checks(out, model).items() if max(times) > recent}
            due = [t for t in missing if t not in waiting]
            # Newest first, so the latest run is always attempted; it does not use backfill budget.
            limit = budget + (1 if due and due[0] == latest else 0)
            for init in due[:limit]:
                reason = "latest" if init == latest else "backfill"
                record = fetch_run(out, protocol, model, init, get, reason, now)
                result["fetched" if record["stored"] else "failed"].append(init.isoformat())
            result["latest_init_utc"] = latest.isoformat()
            result["still_missing"] = max(0, len(missing) - len(result["fetched"]))
            summary["models"][model] = result
    _append(out / "polls.jsonl", summary)
    return summary


def sync_cloud(out=OUT, protocol=None, repo=config.ROOT, remote="origin") -> dict:
    """Copy the cloud logger's rows from its Git branch into ``cloud_availability.jsonl``."""
    protocol = protocol or load_protocol()
    branch = protocol["availability"]["cloud_logger"]["branch"]
    ref = f"refs/gridcast/{branch}"

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout

    git("fetch", "-q", remote, f"+refs/heads/{branch}:{ref}")
    names = sorted(n for n in git("ls-tree", "-r", "--name-only", ref, "availability/").split() if n.endswith(".jsonl"))
    text = "".join(git("show", f"{ref}:{n}") for n in names)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    evidence.atomic_write(out / CLOUD_LOG, lambda p: p.write_text(text))
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return {"files": len(names), "rows": len(rows), "last_poll_utc": rows[-1]["poll_utc"] if rows else None}


def first_seen(out: Path, model: str) -> dict[pd.Timestamp, tuple[pd.Timestamp, str]]:
    """Earliest poll, by the collector or the cloud logger, that reported each run as latest."""
    seen: dict[pd.Timestamp, tuple[pd.Timestamp, str]] = {}
    for name, by in (("availability.jsonl", "collector"), (CLOUD_LOG, "cloud")):
        for row in _read_jsonl(Path(out) / name):
            if row.get("model") == model and "latest_init_utc" in row:
                init, poll_time = _utc(row["latest_init_utc"]), _utc(row["poll_utc"])
                if init not in seen or poll_time < seen[init][0]:
                    seen[init] = (poll_time, by)
    return seen


def availability(out=OUT, protocol=None, model: str = "ecmwf_ifs", lag_hours=None) -> pd.DataFrame:
    """Per stored run: initialization, available_at, whether it was observed or assumed, and by whom."""
    protocol = protocol or load_protocol()
    lag = protocol["availability"]["assumed_lag_hours"] if lag_hours is None else lag_hours
    seen = first_seen(out, model)
    rows = []
    for init in stored_runs(out, model):
        observed, by = seen.get(init, (None, None))
        rows.append(
            {
                "issue_time": init,
                "available_at": observed if observed is not None else init + pd.Timedelta(hours=lag),
                "availability": "observed" if observed is not None else "assumed",
                "observed_by": by,
            }
        )
    return pd.DataFrame(rows, columns=["issue_time", "available_at", "availability", "observed_by"])


def _run_frame(path: Path, protocol: dict) -> pd.DataFrame:
    items = json.loads(gzip.decompress(path.read_bytes()))
    names = list(config.WEATHER_POINTS)
    columns = {}
    for name, item in zip(names, items, strict=True):
        hourly = item["hourly"]
        index = pd.to_datetime(hourly["time"], utc=True)
        for var in protocol["weather"]["variables"]:
            columns[f"{SHORT[var]}__{name}"] = pd.Series(hourly[var], index=index, dtype=float)
    return aggregate_points(pd.DataFrame(columns))


def build_archive(out=OUT, protocol=None, model: str = "ecmwf_ifs", lag_hours=None, strict=False) -> pd.DataFrame:
    """Long-form issued archive in the schema of ``available_weather.validate_archive``."""
    protocol = protocol or load_protocol()
    avail = availability(out, protocol, model, lag_hours)
    if strict:
        avail = avail[avail.availability == "observed"]
    frames = []
    for row in avail.itertuples(index=False):
        frame = _run_frame(run_path(out, model, row.issue_time), protocol).dropna(how="all")
        frame = frame[frame.index > row.issue_time]
        frame = frame.rename_axis("valid_time").reset_index()
        frame["issue_time"], frame["available_at"] = row.issue_time, row.available_at
        frame["availability"], frame["source"] = row.availability, f"open-meteo:{model}"
        frames.append(frame)
    variables = ("temp", "rh", "wind", "tmin", "tmax")
    if not frames:
        return pd.DataFrame(columns=["issue_time", "available_at", "valid_time", "source", "availability", *variables])
    archive = pd.concat(frames, ignore_index=True)
    return validate_archive(archive, variables)


def status(out=OUT, protocol=None, now=None) -> dict:
    protocol = protocol or load_protocol()
    out = Path(out)
    now = _utc(now) if now is not None else _now()
    polls = _read_jsonl(out / "polls.jsonl")
    report = {
        "now_utc": now.isoformat(),
        "polls": len(polls),
        "offline_polls": sum(
            p.get("status") == "offline"
            or any("NameResolutionError" in m.get("metadata_error", "") for m in p["models"].values())
            for p in polls
        ),
        "last_poll_utc": polls[-1]["poll_utc"] if polls else None,
        "errors": len(_read_jsonl(out / "errors.jsonl")),
        "bytes_on_disk": sum(p.stat().st_size for p in (out / "runs").rglob("*.json.gz")) if (out / "runs").exists() else 0,
        "models": {},
    }
    cloud = _read_jsonl(out / CLOUD_LOG)
    report["cloud_log"] = {
        "rows": len(cloud),
        "last_poll_utc": cloud[-1]["poll_utc"] if cloud else None,
        "hours_since_last_poll": round((now - _utc(cloud[-1]["poll_utc"])).total_seconds() / 3600, 1) if cloud else None,
    }
    for model in protocol["weather"]["models"]:
        avail = availability(out, protocol, model)
        expected = expected_runs(protocol, now.floor("6h") - pd.Timedelta(hours=6))
        lags = [
            (_utc(r["provider_availability_utc"]) - _utc(r["latest_init_utc"])).total_seconds() / 3600
            for r in _read_jsonl(out / "availability.jsonl")
            if r["model"] == model
        ]
        report["models"][model] = {
            "stored_runs": len(avail),
            "observed": int((avail.availability == "observed").sum()),
            "assumed": int((avail.availability == "assumed").sum()),
            "observed_first_by_cloud": int((avail.observed_by == "cloud").sum()),
            "expected_runs_to_date": len(expected),
            "unavailable": len(unavailable_runs(out, model) & set(expected)),
            "missing": len(set(expected) - set(avail.issue_time) - unavailable_runs(out, model)),
            "provider_lag_hours_median": float(np.median(lags)) if lags else None,
            "provider_lag_hours_max": float(np.max(lags)) if lags else None,
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("plan")
    p = sub.add_parser("poll")
    p.add_argument("--out", default=str(OUT))
    s = sub.add_parser("status")
    s.add_argument("--out", default=str(OUT))
    c = sub.add_parser("sync-cloud")
    c.add_argument("--out", default=str(OUT))
    a = sub.add_parser("archive")
    a.add_argument("--out", default=str(OUT))
    a.add_argument("--model", default="ecmwf_ifs")
    a.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    protocol = load_protocol()
    if args.command in (None, "plan"):
        result = {
            "status": "PLAN_ONLY: no network",
            "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            "models": protocol["weather"]["models"],
            "collector": protocol["collector"],
            "availability": protocol["availability"],
            "output": str(OUT),
        }
    elif args.command == "poll":
        result = poll(args.out, protocol)
    elif args.command == "sync-cloud":
        result = sync_cloud(args.out, protocol)
    elif args.command == "status":
        result = status(args.out, protocol)
    else:
        archive = build_archive(args.out, protocol, args.model, strict=args.strict)
        result = {
            "rows": len(archive),
            "runs": int(archive.issue_time.nunique()) if len(archive) else 0,
            "observed_runs": int(archive.loc[archive.availability == "observed", "issue_time"].nunique()) if len(archive) else 0,
        }
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
