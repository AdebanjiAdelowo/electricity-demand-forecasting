"""Record which forecast run Open-Meteo reports as latest, for the prospective window.

Run every 15 minutes by ``.github/workflows/weather-availability-log.yml`` so
that publication times are observed even while the collector's Mac is asleep.
It reads only the provider's metadata (two small requests) and appends one row
per protocol model to ``<log-dir>/availability/<UTC date>.jsonl``, in the same
format as the collector's ``availability.jsonl``. Forecasts are not downloaded.

Standard library only, so the workflow needs no dependency install.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs" / "prospective_weather_window.json"


def _iso(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, tz=UTC).isoformat()


def _fetch(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "gridcast-availability-log"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def log_once(log_dir, protocol_path=PROTOCOL, fetch=_fetch, now=None) -> list[dict]:
    protocol = json.loads(Path(protocol_path).read_text())
    rows = []
    for model in protocol["weather"]["models"]:
        poll = now or datetime.now(UTC)
        row = {"poll_utc": poll.isoformat(), "model": model, "source": "github-actions",
               "run_id": os.environ.get("GITHUB_RUN_ID")}
        try:
            meta = fetch(protocol["weather"]["metadata_url"].format(model=model))
            row.update(
                latest_init_utc=_iso(meta["last_run_initialisation_time"]),
                provider_availability_utc=_iso(meta["last_run_availability_time"]),
                provider_modification_utc=_iso(meta["last_run_modification_time"]),
            )
        except Exception as exc:  # noqa: BLE001 - keep the failure on record and carry on
            row["metadata_error"] = repr(exc)
        rows.append(row)
    path = Path(log_dir) / "availability" / f"{rows[0]['poll_utc'][:10]}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args(argv)
    rows = log_once(args.log_dir)
    print(json.dumps(rows, indent=2))
    return 0 if any("latest_init_utc" in r for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
