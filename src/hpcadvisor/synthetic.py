"""SYNTHETIC sample data generator - ONLY for tests and interface demos. Never real measurements.
Runtimes come from a formula + noise; failures are produced by explicit rules. Rows are labelled
data_origin='synthetic_sample' and the file name ends with _SYNTHETIC.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import RAW_COLUMNS
from .features import est_mem_gb


def make_synthetic(seed: int = 7, host_cores: int = 8, sizes: list[int] | None = None, reps: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, rid = [], 0
    sizes = sizes or [500, 1000, 1500, 2000, 3000, 4000, 5000, 6000]
    for n in sizes:
        for app, w in [("matmul_seq", 1)] + [(a, w) for a in ("matmul_omp", "matmul_mpi") for w in (1, 2, 4, 8)]:
            procs = w if app == "matmul_mpi" else 1
            th = w if app == "matmul_omp" else 1
            need = est_mem_gb(app, n, procs)
            for sweep, mem_f, tl_f in [("runtime", 2.0, None), ("risk_mem", 0.6, None), ("risk_mem", 1.6, None),
                                       ("risk_time", 2.0, 0.5), ("risk_time", 2.0, 2.0)]:
                for rep in range(1, reps + 1):
                    base = 2 * n**3 / (3.0e9 * min(w, host_cores) ** 0.9) * (1.12 if app == "matmul_mpi" else 1.0)
                    t = base * rng.lognormal(0, 0.03)
                    mem = need * mem_f
                    tl = 600.0 if tl_f is None else max(0.05, tl_f * base)
                    status = "SUCCESS"
                    if mem < need:
                        status = "OUT_OF_MEMORY"
                    elif tl < t:
                        status = "TIMEOUT"
                    rid += 1
                    rows.append({
                        "run_id": f"synthetic-{rid:05d}", "timestamp": "2026-01-01T00:00:00+00:00",
                        "data_origin": "synthetic_sample", "execution_mode": "synthetic", "profile": "synthetic",
                        "sweep": sweep, "application": app, "implementation_type": app.split("_")[1],
                        "input_size": n, "cpu_cores": w, "threads": th, "mpi_processes": procs,
                        "memory_gb": mem, "gpu": 0, "time_limit_sec": tl,
                        "requested_resources": "synthetic", "repetition": rep, "is_warmup": 0,
                        "runtime_sec": t if status == "SUCCESS" else None, "compute_sec": None,
                        "elapsed_sec": t, "cpu_time_sec": t * w, "cpu_utilization": 0.9,
                        "max_rss_gb": need * 1.05 if status == "SUCCESS" else None, "status": status,
                        "exit_code": 0 if status == "SUCCESS" else 2, "job_state": status, "scheduler_job_id": "",
                        "checksum": None, "memory_enforcement": "synthetic_rule", "host_cores": host_cores,
                        "oversubscribed": 0, "environment_id": "synthetic", "nodes": 1})
    return pd.DataFrame(rows, columns=RAW_COLUMNS)
