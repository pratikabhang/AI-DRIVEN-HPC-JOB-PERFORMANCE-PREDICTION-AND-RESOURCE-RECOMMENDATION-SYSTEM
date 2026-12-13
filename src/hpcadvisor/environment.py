"""Collect reproducibility metadata (CPU, RAM, OS, compilers, MPI, SLURM, library versions)."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr).strip() else ""
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_environment(hw=None) -> dict:
    import numpy
    import pandas
    import sklearn
    os_pretty = ""
    try:
        for ln in Path("/etc/os-release").read_text().splitlines():
            if ln.startswith("PRETTY_NAME="):
                os_pretty = ln.split("=", 1)[1].strip('"')
    except OSError:
        pass
    env = {
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": os_pretty, "kernel": platform.release(), "machine": platform.machine(),
        "python": platform.python_version(),
        "gcc": _run(["gcc", "--version"]) if shutil.which("gcc") else "",
        "mpi": _run(["mpirun", "--version"]) if shutil.which("mpirun") else "",
        "slurm": _run(["slurmd", "-V"]) if shutil.which("slurmd") else (_run(["sbatch", "--version"]) if shutil.which("sbatch") else ""),
        "numpy": numpy.__version__, "pandas": pandas.__version__, "scikit_learn": sklearn.__version__,
        "compile_flags": "-O3 (gcc/mpicc), -fopenmp for OpenMP",
        "lscpu_model": _run(["bash", "-c", "lscpu | grep 'Model name' | head -n1 | cut -d: -f2-"]),
    }
    if hw is not None:
        env.update({"cpu_model": hw.cpu_model, "physical_cores": hw.physical_cores,
                    "logical_cpus": hw.logical_cpus, "memory_gb": hw.memory_gb})
        env["cluster"] = {"is_cluster": hw.cluster, "nodes": hw.nodes, "cores_per_node": hw.cores_per_node,
                          "node_memory_gb": hw.node_memory_gb, "placement": hw.placement,
                          "partition": hw.partition, "node_names": list(hw.node_names)}
    return env


def write_env_json(path: Path, hw=None) -> dict:
    env = collect_environment(hw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(env, indent=2))
    return env
