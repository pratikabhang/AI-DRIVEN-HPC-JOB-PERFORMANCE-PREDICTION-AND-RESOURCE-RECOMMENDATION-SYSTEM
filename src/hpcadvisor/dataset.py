"""Dataset loading, validation, cleaning, feature engineering and label assignment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .environment import sha256_file
from .features import derive

RAW_COLUMNS = [
    "run_id", "timestamp", "data_origin", "execution_mode", "profile", "sweep", "application",
    "implementation_type", "input_size", "cpu_cores", "threads", "mpi_processes", "memory_gb", "gpu",
    "time_limit_sec", "requested_resources", "repetition", "is_warmup", "runtime_sec", "compute_sec",
    "elapsed_sec", "cpu_time_sec", "cpu_utilization", "max_rss_gb", "status", "exit_code", "job_state",
    "scheduler_job_id", "checksum", "memory_enforcement", "host_cores", "oversubscribed", "environment_id",
    "nodes",
]
OPTIONAL_DEFAULTS = {"nodes": 1}   # columns older (single-machine) CSV files do not have
KEY_COLUMNS = ["application", "input_size", "cpu_cores", "threads", "mpi_processes", "memory_gb", "gpu",
               "status", "host_cores"]
NUMERIC = ["input_size", "cpu_cores", "threads", "mpi_processes", "memory_gb", "gpu", "time_limit_sec",
           "repetition", "is_warmup", "runtime_sec", "compute_sec", "elapsed_sec", "cpu_time_sec",
           "cpu_utilization", "max_rss_gb", "host_cores", "oversubscribed", "nodes"]
FAIL_STATUSES = {"OUT_OF_MEMORY", "TIMEOUT", "FAILED"}
VALID_STATUSES = {"SUCCESS", "WRONG_RESULT", "CANCELLED"} | FAIL_STATUSES
APPS = {"matmul_seq", "matmul_omp", "matmul_mpi", "matmul_cuda"}


class DatasetError(RuntimeError):
    pass


def raw_files(cfg: Config, include_synthetic: bool = False) -> list[Path]:
    files = sorted(cfg.path("raw_dir").glob("*.csv"))
    if include_synthetic:
        files += sorted(cfg.path("sample_dir").glob("*_SYNTHETIC.csv"))
    return files


def load_raw(cfg: Config, include_synthetic: bool = False) -> pd.DataFrame:
    files = raw_files(cfg, include_synthetic)
    if not files:
        raise DatasetError(f"no raw CSV files in {cfg.path('raw_dir')} - run `hpcadv collect` first")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        for c, default in OPTIONAL_DEFAULTS.items():
            if c not in d.columns:
                d[c] = default
        missing = [c for c in RAW_COLUMNS if c not in d.columns]
        if missing:
            raise DatasetError(f"{f.name}: missing columns {missing}")
        d["source_file"] = f.name
        frames.append(d[RAW_COLUMNS + ["source_file"]])
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and clean raw rows. Returns (clean frame with labels/features, report)."""
    rep: dict = {"rows_in": int(len(df))}
    d = df.copy()
    for c in NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    rep["warmup_rows_removed"] = int((d["is_warmup"] == 1).sum())
    d = d[d["is_warmup"] != 1]
    before = len(d)
    d = d.drop_duplicates("run_id", keep="first")
    rep["duplicate_run_ids_removed"] = int(before - len(d))
    before = len(d)
    d = d.dropna(subset=KEY_COLUMNS)
    rep["rows_missing_key_fields_removed"] = int(before - len(d))
    bad = (~d["application"].isin(APPS)) | (~d["status"].isin(VALID_STATUSES)) | (d["input_size"] <= 0) \
        | (d["threads"] < 1) | (d["mpi_processes"] < 1) | (d["memory_gb"] <= 0) | (d["host_cores"] < 1)
    rep["rows_out_of_range_removed"] = int(bad.sum())
    d = d[~bad].copy()
    d["nodes"] = d["nodes"].fillna(1).clip(lower=1)
    for c in ("input_size", "cpu_cores", "threads", "mpi_processes", "gpu", "host_cores", "nodes"):
        d[c] = d[c].astype(int)
    ok = d["status"] == "SUCCESS"
    d.loc[ok & (d["runtime_sec"].isna() | (d["runtime_sec"] <= 0)), "status"] = "FAILED"  # SUCCESS needs a time
    d = derive(d)

    # timing outliers: > 3x median of identical repetitions (flagged, excluded from regression)
    d["outlier_flag"] = 0
    succ = d["status"] == "SUCCESS"
    grp = d[succ].groupby(["application", "input_size", "workers", "sweep"])["runtime_sec"]
    med = grp.transform("median")
    cnt = grp.transform("count")
    d.loc[succ, "outlier_flag"] = ((d.loc[succ, "runtime_sec"] > 3 * med) & (cnt >= 3)).astype(int)
    rep["outliers_flagged"] = int(d["outlier_flag"].sum())

    # speedup / efficiency (processing units = threads x MPI processes)
    good = (d["status"] == "SUCCESS") & (d["outlier_flag"] == 0)
    t1_seq = d[good & (d["application"] == "matmul_seq")].groupby("input_size")["runtime_sec"].median()
    t1_self = d[good & (d["workers"] == 1)].groupby(["application", "input_size"])["runtime_sec"].median()
    d["speedup_seq"] = np.where(good, d["input_size"].map(t1_seq) / d["runtime_sec"], np.nan)
    d["efficiency_seq"] = d["speedup_seq"] / d["workers"]
    key = list(zip(d["application"], d["input_size"]))
    d["speedup_self"] = np.where(good, pd.Series([t1_self.get(k, np.nan) for k in key], index=d.index)
                                 / d["runtime_sec"], np.nan)
    d["efficiency_self"] = d["speedup_self"] / d["workers"]

    # labels (documented in docs/DATASET.md). PRIMARY target = real job outcome.
    d["job_failed"] = d["status"].isin(FAIL_STATUSES).astype(int)
    d["usable_runtime"] = ((d["status"] == "SUCCESS") & (d["outlier_flag"] == 0)).astype(int)
    d["usable_risk"] = d["status"].isin({"SUCCESS"} | FAIL_STATUSES).astype(int)
    d["mem_used_ratio"] = d["max_rss_gb"] / d["memory_gb"]
    pressure = (d["status"] == "SUCCESS") & (d["memory_enforcement"] != "none") & (d["mem_used_ratio"] > 0.90)
    poor = (d["status"] == "SUCCESS") & (d["workers"] > 1) & (d["oversubscribed"] == 0) \
        & (d["efficiency_seq"] < 0.50)
    d["memory_pressure"] = pressure.astype(int)
    d["poor_efficiency"] = poor.astype(int)
    d["high_risk_extended"] = (d["job_failed"] | d["memory_pressure"] | d["poor_efficiency"]).astype(int)

    rep.update({"rows_out": int(len(d)),
                "by_status": {k: int(v) for k, v in d["status"].value_counts().items()},
                "by_application": {k: int(v) for k, v in d["application"].value_counts().items()},
                "by_origin": {k: int(v) for k, v in d["data_origin"].value_counts().items()},
                "by_sweep": {k: int(v) for k, v in d["sweep"].value_counts().items()},
                "oversubscribed_rows": int(d["oversubscribed"].sum()),
                "multi_node_rows": int((d["nodes"] > 1).sum()),
                "usable_runtime_rows": int(d["usable_runtime"].sum()),
                "failure_rows": int(d["job_failed"].sum()),
                "max_input_size": int(d["input_size"].max()) if len(d) else 0,
                "missing_values": {c: int(v) for c, v in d[KEY_COLUMNS].isna().sum().items() if v}})
    return d.reset_index(drop=True), rep


def build_clean_dataset(cfg: Config, include_synthetic: bool = False) -> tuple[Path, dict]:
    raw = load_raw(cfg, include_synthetic)
    d, rep = clean(raw)
    if d.empty:
        raise DatasetError("dataset is empty after cleaning")
    out_dir = cfg.path("processed_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("runs_clean_with_synthetic.csv" if include_synthetic else "runs_clean.csv")
    d.to_csv(path, index=False)
    rep["file"] = path.name
    rep["sha256"] = sha256_file(path)
    rep["includes_synthetic"] = bool(include_synthetic)
    (out_dir / "validation_report.json").write_text(json.dumps(rep, indent=2))
    return path, rep


def load_clean(cfg: Config, include_synthetic: bool = False) -> pd.DataFrame:
    name = "runs_clean_with_synthetic.csv" if include_synthetic else "runs_clean.csv"
    p = cfg.path("processed_dir") / name
    if not p.exists():
        raise DatasetError(f"{p} not found - run `hpcadv build-dataset`")
    return pd.read_csv(p)
