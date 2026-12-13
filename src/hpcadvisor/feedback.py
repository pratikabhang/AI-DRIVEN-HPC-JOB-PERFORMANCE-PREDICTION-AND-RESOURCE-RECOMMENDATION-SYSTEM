"""Feedback loop: record measured results, compare with the stored prediction, extend the dataset and
retrain behind a promotion gate (Predict -> Recommend -> Submit -> Run -> Measure -> Compare -> Improve)."""
from __future__ import annotations

import csv
import math

from .config import Config, Hardware
from .database import Database, now_iso
from .dataset import FAIL_STATUSES, RAW_COLUMNS, build_clean_dataset, load_clean
from .models import (InsufficientDataError, eval_risk_on, eval_runtime_on, load_active, load_artifact,
                     next_version, set_active, train_risk, train_runtime, validation_mask)

FEEDBACK_FILE = "feedback_runs.csv"


def compare(actual: float | None, predicted: float) -> tuple[float | None, float | None]:
    """Absolute error (s) and percentage error |actual-pred|/actual*100 (None when not meaningful)."""
    if actual is None or actual <= 0 or not math.isfinite(actual):
        return None, None
    err = abs(actual - predicted)
    return err, err / actual * 100.0


def append_feedback_row(cfg: Config, hw: Hardware, job: dict, outcome: dict) -> bool:
    """Add a MEASURED observation to the append-only feedback CSV (never for mock jobs)."""
    if job["execution_mode"] == "mock":
        return False
    status = outcome["status"]
    if status != "SUCCESS" and status not in FAIL_STATUSES:
        return False
    path = cfg.path("raw_dir") / FEEDBACK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    workers = job["threads"] * job["mpi_processes"]
    host = hw.host_cores_for(job["application"])
    row = {c: "" for c in RAW_COLUMNS}
    row.update({
        "run_id": f"feedback-job{job['id']}", "timestamp": now_iso(), "data_origin": "measured",
        "execution_mode": job["execution_mode"], "profile": "feedback", "sweep": "feedback",
        "application": job["application"], "implementation_type": job["application"].split("_")[1],
        "input_size": job["input_size"], "cpu_cores": job["cpu_cores"], "threads": job["threads"],
        "mpi_processes": job["mpi_processes"], "memory_gb": job["memory_gb"], "gpu": job["gpu"],
        "time_limit_sec": job["time_limit_sec"] if job["time_limit_sec"] is not None else "",
        "requested_resources": f"cores={workers};mem_gb={job['memory_gb']}", "repetition": 1, "is_warmup": 0,
        "runtime_sec": outcome.get("runtime_sec") or "", "elapsed_sec": outcome.get("elapsed_sec") or "",
        "cpu_time_sec": outcome.get("cpu_time_sec") or "", "max_rss_gb": outcome.get("max_rss_gb") or "",
        "status": status, "exit_code": outcome.get("exit_code") or "", "job_state": outcome.get("state", ""),
        "scheduler_job_id": job.get("scheduler_job_id") or "", "checksum": outcome.get("checksum") or "",
        "memory_enforcement": "rlimit_data" if job["execution_mode"] == "local" else "slurm",
        "host_cores": host, "oversubscribed": int(workers > host),
        "nodes": hw.nodes_for(job["application"], workers), "environment_id": "feedback"})
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RAW_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return True


def record_result(db: Database, cfg: Config, hw: Hardware, job_id: int, outcome: dict) -> dict:
    """Store the measured outcome, compute prediction error, extend the historical dataset."""
    job = db.get_job(job_id)
    if job is None:
        raise KeyError(f"unknown job {job_id}")
    pred = db.get_prediction(job["prediction_id"]) if job["prediction_id"] else None
    abs_err = pct = None
    if pred and outcome["status"] == "SUCCESS":
        abs_err, pct = compare(outcome.get("runtime_sec"), pred["predicted_runtime_sec"])
    db.save_result(job_id, {**outcome, "abs_error_sec": abs_err, "pct_error": pct,
                            "actual_runtime_sec": outcome.get("runtime_sec"),
                            "measurement_source": outcome.get("measurement_source", "unknown")})
    db.update_job(job_id, state=outcome["state"], finished_at=now_iso(), last_checked_at=now_iso())
    added = append_feedback_row(cfg, hw, job, outcome)
    return {"abs_error_sec": abs_err, "pct_error": pct, "added_to_dataset": added}


# ------------------------------------------------------------------ controlled retraining
def retrain(cfg: Config, hw: Hardware, db: Database, force: bool = False, include_synthetic: bool = False) -> dict:
    """Retrain candidates; promote only when enough new data exists AND the candidate is not worse than the
    active model on the fixed validation groups. The previous model always stays on disk."""
    models_dir = cfg.path("models_dir")
    path, rep = build_clean_dataset(cfg, include_synthetic)
    df = load_clean(cfg, include_synthetic)
    report: dict = {"dataset": rep, "runtime": {}, "risk": {}}
    active = load_active(models_dir)
    for kind, trainer, evaluator in (("runtime", train_runtime, eval_runtime_on), ("risk", train_risk, eval_risk_on)):
        out = report[kind]
        prev = None
        if active.get(kind):
            try:
                prev = load_artifact(models_dir, kind, active[kind])
            except FileNotFoundError:
                prev = None
        total_now = int((df["usable_runtime"] if kind == "runtime" else df["usable_risk"]).sum())
        if prev is not None and not force:
            new_rows = total_now - prev["meta"].get("n_usable_total", 0)
            if new_rows < cfg["models"]["min_new_records"]:
                out.update({"status": "skipped", "reason": f"only {new_rows} new usable rows "
                            f"(< min_new_records={cfg['models']['min_new_records']}); use force to override"})
                continue
        version = next_version(models_dir, kind)
        try:
            meta = trainer(df, cfg, version, models_dir, rep["sha256"], allow_synthetic=include_synthetic)
        except InsufficientDataError as exc:
            out.update({"status": "not_trained", "reason": str(exc), "active_kept": active.get(kind)})
            continue
        except Exception as exc:  # training failure must never remove the working model
            db.register_model(kind, version, "n/a", 0, rep["sha256"], {}, "", "failed", str(exc)[:300])
            out.update({"status": "failed", "reason": str(exc)[:300], "active_kept": active.get(kind)})
            continue
        cand = load_artifact(models_dir, kind, version)
        vmask = validation_mask(df, cfg, kind)
        d_val = df[vmask]
        if kind == "runtime":
            new_m = eval_runtime_on(cand, d_val)
            old_m = evaluator(prev, d_val) if prev else None
            key, better = "mape", (lambda n, o: n <= o * (1 + cfg["models"]["promotion_tolerance"]))
        else:
            new_m = eval_risk_on(cand, d_val)
            old_m = evaluator(prev, d_val) if prev else None
            key, better = "f1", (lambda n, o: n >= o)
        promote = prev is None
        reason = "first model" if prev is None else ""
        if prev is not None:
            nv, ov = new_m.get(key), old_m.get(key)
            if nv is None or ov is None or any(isinstance(x, float) and math.isnan(x) for x in (nv, ov)):
                promote, reason = False, "fixed validation set not usable for comparison; kept previous model"
            else:
                promote = better(nv, ov)
                reason = f"validation {key}: new={nv:.4g} vs active={ov:.4g}"
        status = "active" if promote else "rejected"
        metrics = {"cv": meta["cv_metrics"].get(meta["algorithm"], {}), "validation_gate": new_m,
                   "active_on_same_validation": old_m or {}}
        db.register_model(kind, version, meta["algorithm"], meta["n_usable_total"], rep["sha256"], metrics,
                          meta["artifact_path"], status, reason)
        if promote:
            set_active(models_dir, kind, version)
            if prev is not None:
                db.set_model_status(kind, active[kind], "archived")
        out.update({"status": "promoted" if promote else "rejected", "version": version, "reason": reason,
                    "candidate_metrics": new_m, "active_metrics": old_m})
    return report
