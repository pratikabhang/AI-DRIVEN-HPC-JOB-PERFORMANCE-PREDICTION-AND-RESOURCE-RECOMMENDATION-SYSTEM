"""Configuration loading and hardware detection (Ubuntu/Linux)."""
from __future__ import annotations

import copy
import os
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(os.environ.get("HPCADV_ROOT", Path(__file__).resolve().parents[2]))


class Config:
    """Thin wrapper around the nested TOML dictionary."""

    def __init__(self, data: dict[str, Any], root: Path = PROJECT_ROOT):
        self.data = data
        self.root = Path(root)

    cluster_error: str = ""

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self.data[section]

    def path(self, key: str) -> Path:
        p = Path(self.data["paths"][key])
        return p if p.is_absolute() else self.root / p

    def override(self, **sections: dict[str, Any]) -> "Config":
        """Return a copy with sections merged (used by tests and the CLI)."""
        new = copy.deepcopy(self.data)
        for name, values in sections.items():
            new.setdefault(name, {}).update(values)
        return Config(new, self.root)


def _merge(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | os.PathLike | None = None, root: Path | None = None) -> Config:
    root = Path(root) if root else PROJECT_ROOT
    cfg_path = Path(path or os.environ.get("HPCADV_CONFIG") or root / "config" / "config.toml")
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"config file not found: {cfg_path}")
    with open(cfg_path, "rb") as fh:
        data = tomllib.load(fh)
    if os.environ.get("HPCADV_SCHEDULER"):
        _merge(data, {"scheduler": {"mode": os.environ["HPCADV_SCHEDULER"]}})
    return Config(data, root)


@dataclass(frozen=True)
class Hardware:
    cpu_model: str
    physical_cores: int
    logical_cpus: int
    memory_gb: float
    max_cores: int            # what the advisor is allowed to allocate
    max_memory_gb: float
    gpu_detected: bool
    gpu_available: bool       # usable by the advisor (config flag)
    allow_oversubscribe: bool
    # ---- cluster topology (defaults = one ordinary machine) -------------------------------------------
    nodes: int = 1                  # usable compute nodes
    cores_per_node: int = 0         # physical cores per compute node (0 -> physical_cores)
    node_memory_gb: float = 0.0     # RAM per compute node (0 -> memory_gb)
    max_node_memory_gb: float = 0.0 # per-node memory the advisor may request (0 -> max_memory_gb)
    cluster: bool = False           # True when the numbers above come from a real SLURM cluster
    placement: str = "pack"         # pack = fill nodes first, spread = one rank per node first
    partition: str = ""
    node_names: tuple = ()
    notes: tuple = ()               # warnings produced during detection

    def __post_init__(self):
        if not self.cores_per_node:
            object.__setattr__(self, "cores_per_node", self.physical_cores)
        if not self.node_memory_gb:
            object.__setattr__(self, "node_memory_gb", self.memory_gb)
        if not self.max_node_memory_gb:
            object.__setattr__(self, "max_node_memory_gb", self.max_memory_gb)

    def nodes_for(self, app: str, workers: int) -> int:
        from .cluster import nodes_for
        return nodes_for(app, workers, self.cores_per_node, self.nodes, self.placement)

    def host_cores_for(self, app: str) -> int:
        """Cores that one job of this application can use without oversubscribing."""
        return self.physical_cores if app == "matmul_mpi" else self.cores_per_node

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["node_names"] = list(self.node_names)
        d["notes"] = list(self.notes)
        return d


def _physical_cores() -> int:
    try:
        out = subprocess.run(["lscpu", "-p=CORE,SOCKET"], capture_output=True, text=True, timeout=5).stdout
        cores = {ln for ln in out.splitlines() if ln and not ln.startswith("#")}
        if cores:
            return len(cores)
    except (OSError, subprocess.SubprocessError):
        pass
    return os.cpu_count() or 1


def _cpu_model() -> str:
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.lower().startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _mem_total_gb() -> float:
    total = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                total = int(ln.split()[1]) / 1024 / 1024
                break
    except OSError:
        total = 4.0
    try:  # container / cgroup v2 limit
        lim = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if lim.isdigit():
            total = min(total, int(lim) / 1024**3)
    except OSError:
        pass
    return round(total, 3)


def _cluster_wanted(cfg: Config) -> bool:
    c = cfg.data.get("cluster", {})
    flag = str(c.get("enabled", "auto")).lower()
    if flag in ("false", "0", "no", "off"):
        return False
    if flag in ("true", "1", "yes", "on"):
        return True
    return cfg["scheduler"]["mode"] == "slurm"      # auto: only when jobs really go through SLURM


def detect_cluster_hardware(cfg: Config) -> Hardware | None:
    """Hardware description of the SLURM cluster (None -> not a cluster / SLURM unreachable)."""
    from .cluster import summarize, query_sinfo
    from .slurm import SlurmError
    c, hw = cfg.data.get("cluster", {}), cfg["hardware"]
    part = str(c.get("partition") or cfg["scheduler"].get("partition") or "")
    notes: list[str] = []
    nodes = int(c.get("nodes") or 0)
    cpn = int(c.get("cores_per_node") or 0)
    nmem = float(c.get("node_memory_gb") or 0.0)
    names: tuple = ()
    try:
        info = summarize(query_sinfo(part, float(cfg["scheduler"]["command_timeout_sec"])))
        nodes, cpn, nmem = nodes or info["nodes"], cpn or info["cores_per_node"], nmem or info["node_memory_gb"]
        names, notes = info["node_names"], list(info["warnings"])
    except SlurmError as exc:
        cfg.cluster_error = str(exc)                   # shown by `hpcadv check-env`
        if not (nodes and cpn and nmem):
            return None                                # no sinfo and no manual description
        notes.append(f"sinfo unavailable ({str(exc)[:80]}); using manual [cluster] values")
    frac = float(c.get("node_memory_fraction", 0.85))
    total_cores = nodes * cpn
    max_cores = int(hw.get("max_cores") or total_cores)
    max_node_mem = round(nmem * frac, 3)
    max_mem = float(hw.get("max_memory_gb") or round(nodes * nmem * frac, 3))
    gpu = bool(hw.get("gpu_available", False))
    label = f"SLURM cluster {c.get('name', '')} ({nodes} node(s) x {cpn} cores, {nmem:g} GB/node)".replace("  ", " ")
    return Hardware(label, total_cores, total_cores, round(nodes * nmem, 3), max_cores, max_mem, False, gpu,
                    bool(hw.get("allow_oversubscribe", False)), nodes=nodes, cores_per_node=cpn,
                    node_memory_gb=nmem, max_node_memory_gb=max_node_mem, cluster=True,
                    placement=str(c.get("placement", "pack")), partition=part, node_names=names,
                    notes=tuple(notes))


def detect_hardware(cfg: Config) -> Hardware:
    if _cluster_wanted(cfg):
        ch = detect_cluster_hardware(cfg)
        if ch is not None:
            return ch
    return _detect_local_hardware(cfg)


def _detect_local_hardware(cfg: Config) -> Hardware:
    hw = cfg["hardware"]
    logical = os.cpu_count() or 1
    try:
        logical = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    physical = min(_physical_cores(), logical)
    mem = _mem_total_gb()
    max_cores = int(hw.get("max_cores") or physical)
    max_mem = float(hw.get("max_memory_gb") or round(mem * 0.85, 3))
    gpu_detected = False
    if shutil.which("nvidia-smi"):
        try:
            gpu_detected = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.SubprocessError):
            pass
    return Hardware(_cpu_model(), physical, logical, mem, max_cores, max_mem, gpu_detected,
                    bool(hw.get("gpu_available", False)), bool(hw.get("allow_oversubscribe", False)))
