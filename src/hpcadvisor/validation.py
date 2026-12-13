"""Server-side workload validation. Everything that reaches a scheduler command is validated here."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .config import Config, Hardware

APPLICATIONS = {
    "matmul_seq": {"label": "Sequential matrix multiplication", "kind": "seq"},
    "matmul_omp": {"label": "OpenMP matrix multiplication", "kind": "omp"},
    "matmul_mpi": {"label": "MPI matrix multiplication", "kind": "mpi"},
}


class ValidationError(ValueError):
    """Raised with one or more human-readable messages."""

    def __init__(self, messages: list[str] | str):
        self.messages = [messages] if isinstance(messages, str) else list(messages)
        super().__init__("; ".join(self.messages))


@dataclass(frozen=True)
class Workload:
    application: str
    input_size: int
    cpu_cores: int
    threads: int
    mpi_processes: int
    memory_gb: float
    gpu: int = 0
    time_limit_sec: float | None = None

    @property
    def workers(self) -> int:
        return self.threads * self.mpi_processes

    def as_dict(self) -> dict:
        return asdict(self)


def _int(name: str, v, errors: list[str]) -> int | None:
    if isinstance(v, bool):
        errors.append(f"{name} must be a whole number")
        return None
    try:
        if isinstance(v, str):
            s = v.strip()
            if not s.lstrip("+-").isdigit():
                raise ValueError
            return int(s)
        if isinstance(v, float) and not v.is_integer():
            raise ValueError
        if isinstance(v, (int, float)):
            return int(v)
    except (ValueError, OverflowError):
        pass
    errors.append(f"{name} must be a whole number")
    return None


def _float(name: str, v, errors: list[str]) -> float | None:
    if isinstance(v, bool):
        errors.append(f"{name} must be a number")
        return None
    try:
        f = float(v)
        if not math.isfinite(f):
            raise ValueError
        return f
    except (TypeError, ValueError):
        errors.append(f"{name} must be a number")
        return None


def validate_workload(data: dict, cfg: Config, hw: Hardware) -> tuple[Workload, list[str]]:
    """Validate raw user input. Returns (Workload, warnings) or raises ValidationError."""
    if not isinstance(data, dict):
        raise ValidationError("request body must be a JSON object / form")
    lim = cfg["limits"]
    errors: list[str] = []
    warnings: list[str] = []

    app = data.get("application")
    if app not in APPLICATIONS:
        errors.append(f"unknown application {str(app)[:40]!r}; allowed: {', '.join(sorted(APPLICATIONS))}")
        raise ValidationError(errors)
    kind = APPLICATIONS[app]["kind"]

    n = _int("input_size", data.get("input_size"), errors)
    if n is not None and not (lim["min_size"] <= n <= lim["max_size"]):
        errors.append(f"input_size must be between {lim['min_size']} and {lim['max_size']}")
    mem = _float("memory_gb", data.get("memory_gb"), errors)
    if mem is not None and not (0.01 <= mem <= lim["max_memory_gb"]):
        errors.append(f"memory_gb must be between 0.01 and {lim['max_memory_gb']}")

    gpu = _int("gpu", data.get("gpu", 0) or 0, errors)
    if gpu not in (None, 0, 1):
        errors.append("gpu must be 0 or 1")
    if gpu == 1 and not hw.gpu_available:
        errors.append("GPU requested but no GPU is available/configured (no CUDA benchmark is enabled)")

    tl = data.get("time_limit_sec")
    tl_val = None
    if tl not in (None, ""):
        tl_val = _float("time_limit_sec", tl, errors)
        if tl_val is not None and not (0 < tl_val <= lim["max_time_limit_sec"]):
            errors.append(f"time_limit_sec must be between 0 and {lim['max_time_limit_sec']}")

    cores = threads = procs = None
    if data.get("cpu_cores") not in (None, ""):
        cores = _int("cpu_cores", data.get("cpu_cores"), errors)
    if data.get("threads") not in (None, ""):
        threads = _int("threads", data.get("threads"), errors)
    if data.get("mpi_processes") not in (None, ""):
        procs = _int("mpi_processes", data.get("mpi_processes"), errors)
    for name, val in (("cpu_cores", cores), ("threads", threads), ("mpi_processes", procs)):
        if val is not None and not (1 <= val <= 4096):
            errors.append(f"{name} must be between 1 and 4096")

    if not errors:
        if kind == "seq":
            cores = cores or 1
            threads, procs = threads or 1, procs or 1
            if (cores, threads, procs) != (1, 1, 1):
                errors.append("matmul_seq is sequential: cpu_cores, threads and mpi_processes must all be 1")
        elif kind == "omp":
            threads = threads or cores or 1
            cores = cores or threads
            procs = procs or 1
            if procs != 1:
                errors.append("matmul_omp uses one process: mpi_processes must be 1")
            if cores != threads:
                errors.append("matmul_omp: cpu_cores must equal threads (one thread per core)")
        else:
            procs = procs or cores or 1
            cores = cores or procs
            threads = threads or 1
            if threads != 1:
                errors.append("matmul_mpi is pure MPI in this project: threads must be 1")
            if cores != procs:
                errors.append("matmul_mpi: cpu_cores must equal mpi_processes (one core per rank)")
    if errors:
        raise ValidationError(errors)

    wl = Workload(app, n, cores, threads, procs, round(mem, 4), int(gpu or 0), tl_val)
    if wl.workers > hw.max_cores:
        warnings.append(f"{wl.workers} workers exceeds the {hw.max_cores} allocatable core(s): "
                        "the job would oversubscribe the CPU")
    if wl.memory_gb > hw.max_memory_gb:
        warnings.append(f"{wl.memory_gb} GB exceeds the configured memory budget of {hw.max_memory_gb} GB")
    if kind == "omp" and wl.threads > hw.cores_per_node:
        warnings.append(f"OpenMP runs on ONE node: {wl.threads} threads exceed the {hw.cores_per_node} cores of a node")
    return wl, warnings


def check_hardware_limits(wl: Workload, hw: Hardware) -> None:
    """Hard constraint used before any job submission."""
    errors = []
    if wl.workers > hw.max_cores and not hw.allow_oversubscribe:
        errors.append(f"{wl.workers} workers > {hw.max_cores} allocatable cores (oversubscription is disabled)")
    if wl.application == "matmul_omp" and wl.threads > hw.cores_per_node and not hw.allow_oversubscribe:
        errors.append(f"OpenMP is single-node: {wl.threads} threads > {hw.cores_per_node} cores per node")
    if wl.memory_gb > hw.max_memory_gb:
        errors.append(f"memory {wl.memory_gb} GB > budget {hw.max_memory_gb} GB")
    else:
        from .cluster import per_node_memory_gb
        nodes = hw.nodes_for(wl.application, wl.workers)
        per_node = per_node_memory_gb(wl.application, wl.memory_gb, wl.workers, nodes)
        if per_node > hw.max_node_memory_gb + 1e-9:
            errors.append(f"memory {per_node:.2f} GB per node (on {nodes} node(s)) > per-node budget "
                          f"{hw.max_node_memory_gb} GB")
    if wl.gpu and not hw.gpu_available:
        errors.append("GPU requested but unavailable")
    if errors:
        raise ValidationError(errors)
