"""Feature engineering shared by training, prediction and recommendation (one definition for all)."""
from __future__ import annotations

import math
from typing import Iterable

import pandas as pd

from .cluster import nodes_for
from .validation import Workload

GIB = 1024**3
DEFAULT_TIME_LIMIT_SEC = 3600.0

CAT = ["application"]
RUNTIME_NUM = ["log_n", "log_workers", "log_nodes", "threads", "mpi_processes", "oversub_ratio",
               "memory_gb", "est_mem_gb", "mem_ratio", "gpu"]
RISK_NUM = ["log_n", "log_workers", "oversub_ratio", "memory_gb", "est_mem_gb", "mem_ratio",
            "log_mem_ratio", "log_time_limit", "log_time_per_gflop", "gpu"]
RUNTIME_FEATURES = CAT + RUNTIME_NUM
RISK_FEATURES = CAT + RISK_NUM


def est_mem_gb(app: str, n: int, procs: int = 1) -> float:
    """Memory model from the synopsis (GiB): OpenMP/seq hold A,B,C; MPI keeps B on every rank,
    so total = (p + 4) n^2 doubles."""
    one = 8.0 * n * n / GIB
    return (procs + 4) * one if app == "matmul_mpi" else 3 * one


def flops(n: int) -> float:
    return 2.0 * n**3


def derive(df: pd.DataFrame, host_cores_col: str = "host_cores") -> pd.DataFrame:
    """Add all engineered columns to a frame that has the raw workload columns."""
    d = df.copy()
    d["workers"] = d["threads"] * d["mpi_processes"]
    d["log_n"] = d["input_size"].map(math.log)
    d["log_workers"] = d["workers"].map(math.log)
    if "nodes" not in d.columns:          # single-machine data: every job runs on one node
        d["nodes"] = 1
    d["nodes"] = d["nodes"].fillna(1).clip(lower=1)
    d["log_nodes"] = d["nodes"].map(math.log)
    d["est_mem_gb"] = [est_mem_gb(a, int(n), int(p)) for a, n, p in
                       zip(d["application"], d["input_size"], d["mpi_processes"])]
    d["mem_ratio"] = d["memory_gb"] / d["est_mem_gb"]
    d["log_mem_ratio"] = d["mem_ratio"].clip(lower=1e-6).map(math.log)
    d["oversub_ratio"] = d["workers"] / d[host_cores_col].clip(lower=1)
    tl = d["time_limit_sec"].fillna(DEFAULT_TIME_LIMIT_SEC).clip(lower=1e-3)
    d["log_time_limit"] = tl.map(math.log)
    gflop = d["input_size"].map(lambda n: flops(int(n)) / 1e9)
    d["log_time_per_gflop"] = (tl / gflop).clip(lower=1e-9).map(math.log)
    d["gpu"] = d["gpu"].fillna(0).astype(int)
    return d


def make_frame(workloads: Iterable[Workload], host_cores: int, node_cores: int | None = None,
               placement: str = "pack", total_nodes: int = 1) -> pd.DataFrame:
    """host_cores = all schedulable cores; node_cores = cores of ONE node (OpenMP/sequential jobs cannot span
    nodes, so their oversubscription is measured against a single node). Defaults reproduce one machine."""
    node_cores = node_cores or host_cores
    rows = []
    for w in workloads:
        mpi = w.application == "matmul_mpi"
        rows.append({**w.as_dict(), "host_cores": host_cores if mpi else node_cores,
                     "nodes": nodes_for(w.application, w.workers, node_cores, total_nodes, placement)})
    return derive(pd.DataFrame(rows))
