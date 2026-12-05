"""Small-sample audit of Open-Meteo forecast archives (Priority 4). Audit only.

Makes a fixed list of small requests, stops before a 5 MiB total budget, and
stores every raw response with its URL, status, size, SHA-256 and fetch time
under ``results/weather_archive_audit/<stamp>/``. It fits no model and builds
no feature. ``plan`` (default) lists the requests without any network call.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from gridcast import config
from gridcast.experiments import campaign_evidence as evidence

BUDGET_BYTES = 5 * 1024 * 1024
SINGLE_RUNS = "https://single-runs-api.open-meteo.com/v1/forecast"
META = "https://api.open-meteo.com/data/{model}/static/meta.json"
SITE = config.WEATHER_POINTS["dallas_fort_worth"]


def _single(label, model, run, hours=192, variables=("temperature_2m",), sites=(SITE,)):
    return {
        "label": label,
        "url": SINGLE_RUNS,
        "params": {
            "latitude": ",".join(f"{s[0]:.2f}" for s in sites),
            "longitude": ",".join(f"{s[1]:.2f}" for s in sites),
            "hourly": ",".join(variables),
            "models": model,
            "run": run,
            "forecast_hours": hours,
            "timezone": "GMT",
            "wind_speed_unit": "ms",
        },
    }


def requests_plan() -> list[dict]:
    seven = tuple(config.WEATHER_POINTS.values())
    plan = [
        _single("ifs_before_archive_start", "ecmwf_ifs", "2024-03-13T00:00"),
        _single("ifs_first_archived_day", "ecmwf_ifs", "2024-03-14T00:00"),
        _single("ifs_test1_start", "ecmwf_ifs", "2024-07-01T00:00"),
        _single("ifs_test2_start", "ecmwf_ifs", "2025-01-01T00:00"),
        _single("ifs_test3_start", "ecmwf_ifs", "2025-07-01T12:00"),
        _single("ifs_test4_start", "ecmwf_ifs", "2026-01-01T00:00"),
        _single("ifs_cycle50r1", "ecmwf_ifs", "2026-05-15T00:00"),
        _single("ifs_off_cycle_hour", "ecmwf_ifs", "2025-01-01T03:00"),
        _single("gfs_before_archive_start", "gfs_seamless", "2026-04-01T00:00"),
        _single("gfs_first_archived_day", "gfs_seamless", "2026-04-02T00:00"),
        _single("gfs_test3", "gfs_seamless", "2025-07-01T00:00"),
        _single("gfs_late_test4", "gfs_seamless", "2026-06-01T00:00"),
        _single(
            "ifs_seven_sites_three_vars",
            "ecmwf_ifs",
            "2025-01-01T00:00",
            hours=360,
            variables=tuple(config.WEATHER_VARS),
            sites=seven,
        ),
        _single(
            "gfs_seven_sites_three_vars",
            "gfs_seamless",
            "2026-06-01T00:00",
            hours=384,
            variables=tuple(config.WEATHER_VARS),
            sites=seven,
        ),
        _single("ifs_test1_start_repeat", "ecmwf_ifs", "2024-07-01T00:00"),
    ]
    for model in ("ecmwf_ifs", "ecmwf_ifs025", "ncep_gfs013", "ncep_gfs025"):
        plan.append({"label": f"meta_{model}", "url": META.format(model=model), "params": {}})
    return plan


def fetch(destination, plan=None, budget=BUDGET_BYTES, get=None) -> dict:
    """Fetch the plan in order, stopping before the byte budget would be exceeded."""
    if get is None:
        import requests
        import urllib3.util.connection as conn

        conn.allowed_gai_family = lambda: __import__("socket").AF_INET
        get = lambda url, params: requests.get(url, params=params, timeout=60)  # noqa: E731
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    used, records = 0, []
    for i, item in enumerate(plan or requests_plan()):
        if used >= budget:
            records.append({**item, "status": "skipped: byte budget reached"})
            continue
        started = pd.Timestamp.now(tz="UTC")
        response = get(item["url"], item["params"])
        body = response.content
        if used + len(body) > budget:
            records.append({**item, "status": "discarded: response would exceed the byte budget"})
            used = budget
            continue
        used += len(body)
        name = f"{i:02d}_{item['label']}.json"
        evidence.atomic_write(destination / name, lambda p, b=body: p.write_bytes(b))
        records.append(
            {
                **item,
                "http_status": response.status_code,
                "final_url": getattr(response, "url", item["url"]),
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
                "file": name,
                "fetched_utc": started.isoformat(),
            }
        )
        time.sleep(0.5)
    manifest = {"budget_bytes": budget, "total_bytes": used, "requests": records}
    evidence.write_json(destination / "manifest.json", manifest)
    return manifest


def summarize(destination) -> dict:
    """Per response: success, error text, returned hours, first and last valid time, and missing values."""
    destination = Path(destination)
    manifest = json.loads((destination / "manifest.json").read_text())
    rows = []
    for r in manifest["requests"]:
        if "file" not in r:
            rows.append({"label": r["label"], "status": r["status"]})
            continue
        payload = json.loads((destination / r["file"]).read_text())
        row = {
            "label": r["label"],
            "http_status": r["http_status"],
            "bytes": r["bytes"],
            "sha256": r["sha256"],
        }
        items = payload if isinstance(payload, list) else [payload]
        if r["label"].startswith("meta_"):
            row.update({k: v for k, v in payload.items() if "time" in k or "interval" in k})
        elif r["http_status"] != 200 or any(p.get("error") for p in items):
            row["error"] = items[0].get("reason")
        else:
            hourly = [p["hourly"] for p in items]
            values = [v for h in hourly for k, v in h.items() if k != "time"]
            row.update(
                sites=len(items),
                hours=len(hourly[0]["time"]),
                first_valid=hourly[0]["time"][0],
                last_valid=hourly[0]["time"][-1],
                values=sum(len(v) for v in values),
                missing=sum(x is None for v in values for x in v),
                variables=sorted(k for k in hourly[0] if k != "time"),
            )
        rows.append(row)
    return {"total_bytes": manifest["total_bytes"], "responses": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("plan")
    sub.add_parser("fetch")
    s = sub.add_parser("summarize")
    s.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    if args.command in (None, "plan"):
        result = {
            "status": "PLAN_ONLY: no network",
            "budget_bytes": BUDGET_BYTES,
            "requests": requests_plan(),
        }
    elif args.command == "fetch":
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
        out = config.RESULTS / "weather_archive_audit" / stamp
        fetch(out)
        result = {"run_dir": str(out), **summarize(out)}
    else:
        result = summarize(args.run_dir)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
