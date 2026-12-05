import json

from gridcast.experiments import weather_archive_audit as audit


class FakeResponse:
    def __init__(self, payload, status=200):
        self.content = json.dumps(payload).encode()
        self.status_code = status


def test_plan_is_small_and_never_touches_the_network():
    plan = audit.requests_plan()
    assert len(plan) < 30 and audit.BUDGET_BYTES == 5 * 1024 * 1024
    runs = [p for p in plan if "run" in p["params"]]
    assert all(int(p["params"]["forecast_hours"]) <= 384 for p in runs)


def test_fetch_stops_at_the_byte_budget_and_summarizes_responses(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.time, "sleep", lambda s: None)
    ok = {"hourly": {"time": ["2024-07-01T00:00", "2024-07-01T01:00"], "temperature_2m": [30.1, None]}}
    bad = {"error": True, "reason": "The requested model run is not available."}
    plan = [
        {"label": "a", "url": "u", "params": {}},
        {"label": "b", "url": "u", "params": {}},
        {"label": "c", "url": "u", "params": {}},
    ]
    replies = iter([FakeResponse(ok), FakeResponse(bad, 400), FakeResponse(ok)])
    size = len(FakeResponse(ok).content) + len(FakeResponse(bad, 400).content)
    manifest = audit.fetch(tmp_path / "run", plan, budget=size + 10, get=lambda url, params: next(replies))
    assert manifest["total_bytes"] <= size + 10
    assert manifest["requests"][2]["status"].startswith("discarded")
    summary = audit.summarize(tmp_path / "run")
    first, second = summary["responses"][:2]
    assert (first["hours"], first["missing"], first["values"]) == (2, 1, 2)
    assert second["error"].startswith("The requested model run")
