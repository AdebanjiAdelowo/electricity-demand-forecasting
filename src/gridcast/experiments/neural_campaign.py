"""Supervised no-weather TCN and N-BEATS-style comparison. Defaults to a no-fit plan.

Subcommands: ``plan`` (default), ``preflight`` (no fits), ``execute`` (needs
explicit authorization), ``inspect`` and ``score``. The frozen rules live in
``configs/neural_comparison.json``. Each completed fit is published as its own
bundle, so a run stopped at a resource cap keeps every finished fit.
"""

from __future__ import annotations

import argparse
import inspect as pyinspect
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast import config, resources, tracking
from gridcast.data import snapshot
from gridcast.experiments import campaign_evidence as evidence
from gridcast.experiments import colab_pilot
from gridcast.experiments.revalidate import fingerprint

PROTOCOL = config.ROOT / "configs" / "neural_comparison.json"
MODULE = "gridcast.experiments.neural_campaign"
KEY = ["fold", "origin", "h"]


def load_protocol(path=PROTOCOL) -> tuple[dict, str]:
    path = Path(path)
    return json.loads(path.read_text()), fingerprint(path)


def folds(protocol) -> list[config.Fold]:
    out = []
    for name, spec in protocol["splits"]["folds"].items():
        ts = {k: pd.Timestamp(v, tz="UTC") for k, v in spec.items()}
        out.append(
            config.Fold(
                name, ts["val_start"], ts["cal_start"], ts["test_start"], ts["test_end"], ts["train_start"]
            )
        )
    return out


def plan(protocol) -> list[dict]:
    """Frozen serial order: N-BEATS seeds first, then TCN; folds in order within each seed."""
    items = []
    for arch in ("nbeats", "tcn"):
        for seed in protocol["training"]["seeds"]:
            for fold in protocol["splits"]["folds"]:
                items.append({"identity": f"{arch}_s{seed}_{fold}", "arch": arch, "seed": seed, "fold": fold})
    return items


def train_config(protocol, arch, seed):
    from gridcast.models.deep import TrainConfig

    t, a = protocol["training"], protocol["architectures"][arch]
    return TrainConfig(
        arch=arch,
        lookback=protocol["features"]["lookback_hours"],
        hidden=a["hidden"],
        layers=a["layers"],
        weather=protocol["features"]["weather"],
        epochs=t["epochs"],
        patience=t["patience"],
        batch_size=t["batch_size"],
        lr=t["lr"],
        weight_decay=t["weight_decay"],
        seed=seed,
        device="cpu",
    )


def protocol_problems(protocol) -> list[str]:
    """The written rules must match the code that will execute them."""
    from gridcast.models import deep

    problems = []
    if [tracking.fold_dict(f) for f in folds(protocol)] != [tracking.fold_dict(f) for f in config.TEST_FOLDS]:
        problems.append("protocol folds differ from config.TEST_FOLDS")
    if protocol["splits"]["horizons"] != config.HEADLINE_HORIZONS:
        problems.append("protocol horizons differ from the headline horizons")
    if protocol["loss"]["quantiles"] != config.QUANTILES:
        problems.append("protocol quantiles differ from config.QUANTILES")
    if protocol["features"]["weather"] or protocol["features"]["past_inputs"][1:] != deep.CAL_PAST:
        problems.append("past inputs differ from the no-weather implementation")
    if protocol["features"]["future_inputs"] != deep.CAL_FUT:
        problems.append("future inputs differ from the implementation")
    tcn = pyinspect.signature(deep.TCNNet).parameters
    a = protocol["architectures"]["tcn"]
    if (tcn["kernel"].default, tcn["dropout"].default) != (a["kernel"], a["dropout"]):
        problems.append("TCN kernel or dropout differs from the implementation")
    if a["dilations"] != [2**i for i in range(a["layers"])]:
        problems.append("TCN dilations differ from the implementation")
    if 1 + 2 * (a["kernel"] - 1) * sum(a["dilations"]) != a["receptive_field_hours"]:
        problems.append("TCN receptive field is misstated")
    if (
        pyinspect.signature(deep.NBeatsNet).parameters["depth"].default
        != protocol["architectures"]["nbeats"]["depth"]
    ):
        problems.append("N-BEATS block depth differs from the implementation")
    if protocol["training"]["torch_threads"] != resources.MAX_THREADS:
        problems.append("thread budget differs from the resource gate")
    return problems


def input_frame():
    """Snapshot rows before the last primary test end; later months stay unused."""
    from gridcast.data import dataset

    df = dataset.load()
    return df[df.index < config.TEST_END]


def expected_keys(fold: config.Fold, horizons) -> pd.MultiIndex:
    origins = pd.date_range(fold.cal_start, fold.test_end, freq="h", inclusive="left")
    return pd.MultiIndex.from_product([origins, horizons], names=["origin", "h"])


def run_fit(df, protocol, item, run_dir) -> dict:
    import torch

    from gridcast.evaluation import backtest
    from gridcast.models.deep import DeepForecaster

    torch.set_num_threads(protocol["training"]["torch_threads"])
    torch.use_deterministic_algorithms(protocol["training"]["deterministic_algorithms"])
    fold = {f.name: f for f in folds(protocol)}[item["fold"]]
    model = DeepForecaster(train_config(protocol, item["arch"], item["seed"]), f"{item['arch']}_none")
    started = time.perf_counter()
    pred, _ = backtest.run_backtest(lambda: model, df, [fold], protocol["splits"]["horizons"], verbose=False)
    pred = pred.assign(arch=item["arch"], seed=item["seed"])
    record = {
        **item,
        "fit_seconds": model.info.fit_seconds,
        "predict_seconds": model.info.predict_seconds,
        "wall_seconds": time.perf_counter() - started,
        "rows": len(pred),
        "n_params": model.info.n_params,
        "epochs_run": model.info.extra["epochs_run"],
        "best_val_pinball": model.info.extra["best_val_pinball"],
        "history": model.history,
        "torch_threads": torch.get_num_threads(),
        "process_rss_bytes": resources.process_rss(),
    }
    directory = Path(run_dir) / "fits" / item["identity"]
    directory.mkdir(parents=True, exist_ok=False)
    evidence.atomic_write(directory / "predictions.parquet", lambda p: pred.to_parquet(p, index=False))
    evidence.atomic_write(directory / "model_state.pt", lambda p: torch.save(model.net.state_dict(), p))
    evidence.write_json(directory / "measurement.json", record)
    files = {p.name: fingerprint(p) for p in sorted(directory.iterdir()) if p.is_file()}
    evidence.write_json(directory / "complete.json", {"status": "complete", "files": files})
    return record


def worker(run_dir, protocol_path=PROTOCOL):
    protocol, _ = load_protocol(protocol_path)
    run_dir = Path(run_dir)
    df = input_frame()
    events = run_dir / "fit_events.jsonl"
    for item in plan(protocol):
        _event(events, {"event": "start", **item})
        record = run_fit(df, protocol, item, run_dir)
        _event(events, {"event": "complete", **item, "fit_seconds": record["fit_seconds"]})
    evidence.write_json(run_dir / "worker_finished.json", {"status": "finished", "fits": len(plan(protocol))})


def _event(path, record):
    with Path(path).open("a") as handle:
        handle.write(json.dumps({**record, "utc": pd.Timestamp.now(tz="UTC").isoformat()}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def supervise(command, env, run_dir, memory_mib, wall_seconds, rss=None, poll=0.5):
    """Kill the worker's process group at the RSS or wall cap; completed bundles stay."""
    run_dir = Path(run_dir)
    rss = rss or colab_pilot.tree_rss
    started, peak, reason, child = time.monotonic(), 0, None, None
    status = {
        "status": "incomplete",
        "memory_mib": memory_mib,
        "wall_seconds_cap": wall_seconds,
        "command": command,
    }
    evidence.write_json(run_dir / "supervisor.json", status)
    try:
        with (run_dir / "stdout.log").open("x") as out, (run_dir / "stderr.log").open("x") as err:
            child = subprocess.Popen(command, env=env, stdout=out, stderr=err, start_new_session=True)
            while True:
                code = child.poll()
                used = rss(child.pid) if code is None else 0
                peak = max(peak, used)
                if code is None and used <= 0:
                    # A worker that is shutting down reads as zero RSS before it can be reaped.
                    try:
                        code = child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        reason = "process-tree RSS sensor unavailable"
                elif peak >= memory_mib * resources.MIB:
                    reason = "process-tree RSS reached memory cap"
                elif time.monotonic() - started >= wall_seconds:
                    reason = "wall-time cap reached (includes startup and loading)"
                if reason or code is not None:
                    break
                time.sleep(poll)
            if reason:
                colab_pilot._signal_group(child.pid, signal.SIGKILL)
            status.update(exit_code=child.wait(), reason=reason, status="terminated" if reason else "exited")
    except BaseException as exc:
        if child is not None:
            colab_pilot._signal_group(child.pid, signal.SIGKILL)
            child.wait()
        status.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", reason=str(exc)
        )
        raise
    finally:
        status.update(wall_seconds=time.monotonic() - started, sampled_peak_tree_rss_bytes=peak)
        evidence.write_json(run_dir / "supervisor.json", status, replace=True)
    return status


def timing_probe(protocol, batches=5) -> dict:
    """Seconds-long throughput check on training windows: no forecasts, no saved state."""
    import torch

    from gridcast.models.deep import ARCH, Arrays, pinball_loss

    torch.set_num_threads(protocol["training"]["torch_threads"])
    df = input_frame()
    horizons, t = protocol["splits"]["horizons"], protocol["training"]
    arrays = Arrays(df, horizons, protocol["features"]["lookback_hours"], False, torch.device("cpu"))
    levels = torch.tensor(config.QUANTILES)
    positions = {}
    for fold in folds(protocol):
        idx = arrays.index
        ok = arrays.valid_origin & np.asarray(idx >= fold.train_start)
        positions[fold.name] = int(
            (ok & np.asarray(idx + pd.Timedelta(hours=max(horizons)) < fold.val_start)).sum()
        )
    out = {"batches": batches, "training_origins": positions, "architectures": {}}
    projected = 0.0
    for arch, spec in protocol["architectures"].items():
        torch.manual_seed(0)
        net = ARCH[arch](
            arrays.past_dim,
            arrays.fut_dim,
            len(horizons),
            len(levels),
            lookback=arrays.lookback,
            hidden=spec["hidden"],
            layers=spec["layers"],
        )
        opt = torch.optim.AdamW(net.parameters(), lr=t["lr"])
        start = int(np.flatnonzero(arrays.valid_origin)[0])
        pos = torch.arange(start, start + batches * t["batch_size"])
        net.train()
        began = time.perf_counter()
        for i in range(batches):
            past, fut, target, _ = arrays.batch(pos[i * t["batch_size"] : (i + 1) * t["batch_size"]])
            loss = pinball_loss(net(past, fut), target, levels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        per_batch = (time.perf_counter() - began) / batches
        epoch_batches = sum(-(-n // t["batch_size"]) for n in positions.values())
        worst = per_batch * epoch_batches * t["epochs"] * len(t["seeds"])
        projected += worst
        out["architectures"][arch] = {
            "train_seconds_per_batch": per_batch,
            "worst_case_training_seconds": worst,
        }
    out["worst_case_training_seconds"] = projected
    return out


def preflight(protocol_path=PROTOCOL, expected_commit=None, persistent_root=None, probe_batches=0) -> dict:
    """Inspect only. A timing probe runs a few optimizer steps but saves no forecast or model."""
    protocol, sha = load_protocol(protocol_path)
    blocking, warnings = [], []
    git = tracking.git_state()
    if not expected_commit or git.get("commit") != expected_commit or git.get("dirty"):
        blocking.append("clean checkout at an explicitly pinned commit required")
    blocking += protocol_problems(protocol)
    environment, errors = colab_pilot.environment_record(config.ROOT / "uv.lock")
    blocking += errors
    torch_lock = colab_pilot.locked_versions(config.ROOT / "uv.lock").get("torch", set())
    if environment.get("torch_installed") not in torch_lock:
        blocking.append(f"torch {environment.get('torch_installed')} not in uv.lock {sorted(torch_lock)}")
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
        warnings += admission["warnings"]
    else:
        system = {"sensor": sys.platform}
        blocking.append("full neural execution requires the Linux container; no macOS gate is bypassed")
    if persistent_root is not None:
        root = Path(persistent_root)
        try:
            probe = root / f"storage-probe-{os.getpid()}.json"
            evidence.write_json(probe, {"probe": "write, fsync, atomic publication and readback"})
            ok = b"atomic publication" in probe.read_bytes()
            probe.unlink()
            if not ok:
                blocking.append("persistent storage readback failed")
        except OSError as exc:
            blocking.append(f"persistent storage probe failed: {exc}")
    probe_record = None
    if probe_batches:
        probe_record = timing_probe(protocol, probe_batches)
        if probe_record["worst_case_training_seconds"] > 0.8 * budget["wall_seconds"]:
            warnings.append(
                f"worst-case 20-epoch projection {probe_record['worst_case_training_seconds'] / 60:.0f} min exceeds "
                f"80% of the {budget['wall_seconds'] / 60:.0f}-minute cap; early stopping may or may not finish in time"
            )
    return {
        "stage": "neural_campaign_preflight",
        "git": git,
        "protocol_sha256": sha,
        "environment": environment,
        "dataset": data,
        "resources": system,
        "timing_probe": probe_record,
        "blocking": blocking,
        "warnings": warnings,
        "verdict": "BLOCKED" if blocking else "CONDITIONAL" if warnings else "READY",
        "fits_executed": 0,
        "plan": plan(protocol),
    }


def execute(persistent_root, expected_commit, protocol_path=PROTOCOL, authorize=False, accept_warnings=False):
    if not authorize:
        raise SystemExit("primary neural execution requires --authorize-primary-evaluation")
    protocol, sha = load_protocol(protocol_path)
    check = preflight(protocol_path, expected_commit, persistent_root)
    if check["verdict"] == "BLOCKED" or (check["verdict"] == "CONDITIONAL" and not accept_warnings):
        return {"status": "not_started", "preflight": check}
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(persistent_root) / f"neural_campaign_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    evidence.write_json(run_dir / "preflight.json", check)
    evidence.write_json(run_dir / "protocol.json", {"sha256": sha, "protocol": protocol})
    env = {**os.environ, **resources.thread_environment(protocol["execution"]["cpu_threads"])}
    command = [
        sys.executable,
        "-m",
        MODULE,
        "_worker",
        "--run-dir",
        str(run_dir),
        "--protocol",
        str(protocol_path),
    ]
    budget = protocol["execution"]
    status = supervise(command, env, run_dir, budget["memory_mib"], budget["wall_seconds"])
    result = inspect(run_dir, protocol_path)
    terminal = {"run_dir": str(run_dir), "supervisor": status, "inspection": result}
    evidence.write_json(run_dir / "terminal.json", terminal)
    return terminal


def inspect(run_dir, protocol_path=PROTOCOL) -> dict:
    """Verify bundle hashes and full (origin, horizon) coverage for every planned fit."""
    protocol, _ = load_protocol(protocol_path)
    run_dir = Path(run_dir)
    by_name = {f.name: f for f in folds(protocol)}
    complete, missing, problems = [], [], []
    for item in plan(protocol):
        directory = run_dir / "fits" / item["identity"]
        marker = directory / "complete.json"
        if not marker.is_file():
            missing.append(item["identity"])
            continue
        files = json.loads(marker.read_text())["files"]
        if any(fingerprint(directory / name) != digest for name, digest in files.items()):
            problems.append(f"{item['identity']}: file hash mismatch")
            continue
        pred = pd.read_parquet(directory / "predictions.parquet", columns=["origin", "h", "yhat"])
        want = expected_keys(by_name[item["fold"]], protocol["splits"]["horizons"])
        got = pd.MultiIndex.from_frame(pred[["origin", "h"]])
        if not want.isin(got).all() or len(got) != len(want) or got.duplicated().any():
            problems.append(
                f"{item['identity']}: prediction keys differ from the fold's origins and horizons"
            )
        elif not np.isfinite(pred.yhat).all():
            problems.append(f"{item['identity']}: non-finite point forecasts")
        else:
            complete.append(item["identity"])
    status = "complete" if not missing and not problems else "partial"
    return {
        "status": status,
        "expected": len(plan(protocol)),
        "complete": complete,
        "missing": missing,
        "problems": problems,
    }


def scoreable(pred, fold_ends) -> pd.DataFrame:
    m = (
        (pred.block == "test")
        & (pred.target_time < pred.fold.map(fold_ends))
        & ~pred.target_imputed.astype(bool)
        & np.isfinite(pred.y)
        & np.isfinite(pred.yhat)
    )
    return pred[m]


def matched(frame, groups) -> pd.DataFrame:
    """Per horizon, keep keys present in every group (fit or model)."""
    n = frame.groupby("h")[groups].transform(lambda s: s.nunique())
    count = frame.groupby(KEY)[groups].transform("nunique")
    return frame[count == n]


def _metrics(frame, by):
    err = frame.yhat - frame.y
    g = frame.assign(ae=err.abs(), se=err.pow(2)).groupby(by)
    return (
        g.agg(n=("ae", "size"), mae_mw=("ae", "mean"), mse=("se", "mean"))
        .assign(rmse_mw=lambda d: np.sqrt(d.pop("mse")))
        .reset_index()
    )


def _counts(frame) -> dict[int, int]:
    return {int(h): int(n) for h, n in frame.groupby("h").size().items()}


def score(run_dir, protocol_path=PROTOCOL, reference=None, destination=None) -> dict:
    protocol, sha = load_protocol(protocol_path)
    run_dir = Path(run_dir)
    out = Path(destination or run_dir / "score")
    out.mkdir(parents=True, exist_ok=True)
    check = inspect(run_dir, protocol_path)
    ends = {f.name: f.test_end for f in folds(protocol)}
    frames, measures = [], []
    for identity in check["complete"]:
        directory = run_dir / "fits" / identity
        frames.append(scoreable(pd.read_parquet(directory / "predictions.parquet"), ends))
        measures.append(json.loads((directory / "measurement.json").read_text()))
    if not frames:
        raise SystemExit("no completed fit bundles to score")
    pred = pd.concat(frames, ignore_index=True)
    pred["fit_group"] = pred.arch + "_s" + pred.seed.astype(str)
    fits_per_group = pred.groupby("fit_group").fold.nunique()
    full_groups = fits_per_group[fits_per_group == len(ends)].index
    pred = matched(pred[pred.fit_group.isin(full_groups)], "fit_group")
    by_seed = _metrics(pred, ["arch", "seed", "h"])
    summary = (
        by_seed.groupby(["arch", "h"])
        .agg(
            seeds=("seed", "nunique"),
            n=("n", "first"),
            mae_mean=("mae_mw", "mean"),
            mae_sd=("mae_mw", "std"),
            mae_min=("mae_mw", "min"),
            mae_max=("mae_mw", "max"),
            rmse_mean=("rmse_mw", "mean"),
            rmse_sd=("rmse_mw", "std"),
            rmse_min=("rmse_mw", "min"),
            rmse_max=("rmse_mw", "max"),
        )
        .reset_index()
    )
    by_fold = _metrics(pred, ["arch", "seed", "fold", "h"])
    timings = pd.DataFrame(
        [
            {
                k: m[k]
                for k in (
                    "arch",
                    "seed",
                    "fold",
                    "fit_seconds",
                    "predict_seconds",
                    "epochs_run",
                    "best_val_pinball",
                    "n_params",
                    "rows",
                )
            }
            for m in measures
        ]
    )
    history = pd.DataFrame(
        [
            {"arch": m["arch"], "seed": m["seed"], "fold": m["fold"], **h}
            for m in measures
            for h in m["history"]
        ]
    )
    tables = {
        "by_seed": by_seed,
        "summary": summary,
        "by_fold": by_fold,
        "timings": timings,
        "history": history,
    }
    record = {
        "protocol_sha256": sha,
        "inspection": check,
        "scored_fit_groups": sorted(full_groups),
        "matched_keys_per_horizon": _counts(pred.drop_duplicates(KEY)),
    }
    if reference is not None:
        ref = pd.read_parquet(reference)
        ref = scoreable(ref.assign(block="test"), ends)
        keys = pred[KEY].drop_duplicates()
        ref = ref.merge(keys, on=KEY)
        record["reference"] = {"path": str(reference), "sha256": fingerprint(Path(reference))}
        record["reference_keys_per_horizon"] = {m: _counts(g) for m, g in ref.groupby("model")}
        tables["reference"] = _metrics(ref, ["model", "h"])
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    evidence.write_json(out / "score.json", record, replace=True)
    return {**record, "tables": {k: str(out / f"{k}.csv") for k in tables}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("plan")
    p = sub.add_parser("preflight")
    p.add_argument("--expected-commit")
    p.add_argument("--persistent-root")
    p.add_argument("--probe-batches", type=int, default=0)
    e = sub.add_parser("execute")
    e.add_argument("--expected-commit", required=True)
    e.add_argument("--persistent-root", required=True)
    e.add_argument("--authorize-primary-evaluation", action="store_true")
    e.add_argument("--accept-warnings", action="store_true")
    for name in ("inspect", "score", "_worker"):
        s = sub.add_parser(name)
        s.add_argument("--run-dir", required=True)
        s.add_argument("--protocol", default=str(PROTOCOL))
        if name == "score":
            s.add_argument("--reference")
            s.add_argument("--destination")
    args = parser.parse_args(argv)
    if args.command in (None, "plan"):
        protocol, sha = load_protocol()
        result = {
            "status": "PLAN_ONLY: no fits",
            "protocol_sha256": sha,
            "problems": protocol_problems(protocol),
            "fits": plan(protocol),
        }
    elif args.command == "preflight":
        result = preflight(PROTOCOL, args.expected_commit, args.persistent_root, args.probe_batches)
    elif args.command == "execute":
        result = execute(
            args.persistent_root,
            args.expected_commit,
            PROTOCOL,
            args.authorize_primary_evaluation,
            args.accept_warnings,
        )
    elif args.command == "inspect":
        result = inspect(args.run_dir, args.protocol)
    elif args.command == "score":
        result = score(args.run_dir, args.protocol, args.reference, args.destination)
    else:
        return worker(args.run_dir, args.protocol)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
