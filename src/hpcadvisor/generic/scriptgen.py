"""SLURM job script for ANY registered application (fixed template, validated values, quoted tokens)."""
from __future__ import annotations

import math
import re
import shlex
from dataclasses import dataclass

from ..config import Config
from ..slurm import SlurmError, format_walltime, job_name as _unused  # noqa: F401  (re-exported for callers)
from .appspec import AppSpec

_SAFE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


@dataclass(frozen=True)
class GenericJob:
    ranks: int = 1
    threads: int = 1
    nodes: int = 1
    mem_per_node_gb: float = 1.0
    time_limit_sec: float = 600.0
    max_tasks_per_node: int = 0
    exclusive: bool = False
    soft_time_limit_sec: float | None = None


def slurm_job_name(spec: AppSpec) -> str:
    return f"hpcadv_{spec.name}"[:60]


def render_generic_script(spec: AppSpec, values: dict, job: GenericJob, cfg: Config) -> str:
    for v in (job.ranks, job.threads, job.nodes, job.max_tasks_per_node):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise SlurmError("ranks / threads / nodes must be non-negative integers")
    if job.ranks < 1 or job.threads < 1 or job.nodes < 1:
        raise SlurmError("ranks / threads / nodes must be >= 1")
    for v in (job.mem_per_node_gb, job.time_limit_sec, job.soft_time_limit_sec):
        if v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0):
            raise SlurmError("memory / time must be finite non-negative numbers")
    mpi = spec.parallelism in ("mpi", "hybrid")
    ranks = job.ranks if mpi else 1
    threads = job.threads if spec.parallelism in ("openmp", "hybrid") else 1
    argv = spec.build_argv(values, ranks, threads, cfg)
    exe = " ".join(shlex.quote(t) for t in argv)
    sch, ex = cfg["scheduler"], cfg["execution"]
    mem_mb = max(64, math.ceil(job.mem_per_node_gb * 1024))
    jobs_dir = cfg.path("jobs_dir")
    L = ["#!/bin/bash", f"#SBATCH --job-name={slurm_job_name(spec)}"]
    if mpi and job.nodes > 1:
        L.append(f"#SBATCH --nodes={job.nodes}")
    L.append(f"#SBATCH --ntasks={ranks}")
    if mpi and job.nodes > 1 and job.max_tasks_per_node:
        L.append(f"#SBATCH --ntasks-per-node={job.max_tasks_per_node}")
    L += [f"#SBATCH --cpus-per-task={threads}", f"#SBATCH --mem={mem_mb}M",
          f"#SBATCH --time={format_walltime(job.time_limit_sec)}", f"#SBATCH --output={jobs_dir}/%x_%j.out"]
    if job.exclusive:
        L.append("#SBATCH --exclusive")
    for key in ("partition", "account", "qos"):
        val = str(sch.get(key, "") or "")
        if val:
            if not _SAFE.match(val):
                raise SlurmError(f"unsafe {key} name in config")
            L.append(f"#SBATCH --{key}={val}")
    B = ["", "set -uo pipefail"]
    mods = list(ex.get("module_loads", [])) + list(spec.modules)
    if mods:
        if not all(re.match(r"^[A-Za-z0-9_.+/-]{1,64}$", str(m)) for m in mods):
            raise SlurmError("unsafe module name")
        B.append("if command -v module >/dev/null 2>&1; then module load " + " ".join(mods) + "; fi")
    B += ['echo "JOBINFO,${SLURM_JOB_ID:-none},$(hostname),${SLURM_NTASKS:-1},${SLURM_CPUS_PER_TASK:-1}"',
          'echo "NODELIST,${SLURM_JOB_NODELIST:-none},${SLURM_JOB_NUM_NODES:-1}"',
          f"cd {shlex.quote(str(spec.workdir_path(cfg)))} || exit 97",
          f"export OMP_NUM_THREADS={threads}", f"export OMP_PROC_BIND={shlex.quote(ex['omp_proc_bind'])}",
          f"export OMP_PLACES={shlex.quote(ex['omp_places'])}"]
    for k, v in spec.env:
        B.append(f"export {k}={shlex.quote(v)}")
    B.append('TIMECMD=""')
    B.append('if [ -x /usr/bin/time ]; then TIMECMD="/usr/bin/time -f TIMEV,%e,%M"; fi')
    outer = ""
    if job.soft_time_limit_sec is not None:
        outer = f"timeout -s TERM -k 5 {max(0.05, job.soft_time_limit_sec):.3f}s "
    if mpi and ranks > 1:
        launcher = spec.mpi_launcher or str(ex.get("mpi_launcher", "mpirun"))
        extra = " ".join(shlex.quote(a) for a in ex.get("mpi_extra_args", []))
        if launcher == "srun":
            flag = str(ex.get("srun_mpi_flag", "pmix"))
            opt = f"--mpi={flag}" if flag and flag != "none" else ""
            B.append(" ".join(x for x in (f"{outer}srun".strip(), opt, '-n "$SLURM_NTASKS"', "$TIMECMD", exe) if x))
        elif launcher == "mpirun_hostfile":
            slots = max(1, math.ceil(ranks / max(1, job.nodes)))
            B += ['HOSTFILE="$(mktemp)"',
                  f"scontrol show hostnames \"$SLURM_JOB_NODELIST\" | awk '{{print $1\" slots={slots}\"}}' > \"$HOSTFILE\"",
                  " ".join(x for x in (f"{outer}mpirun".strip(), extra, '--hostfile "$HOSTFILE"', '-np "$SLURM_NTASKS"',
                                       "$TIMECMD", exe) if x)]
        else:
            B.append(" ".join(x for x in (f"{outer}mpirun".strip(), extra, '-np "$SLURM_NTASKS"', "$TIMECMD", exe) if x))
    else:
        B.append(f"$TIMECMD {outer}{exe}")
    B.append("rc=$?")
    if job.soft_time_limit_sec is not None:
        B.append(f'if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then echo "SOFTLIMIT,TIMEOUT,{job.soft_time_limit_sec:.3f}"; fi')
    B.append('exit "$rc"')
    return "\n".join(L + B) + "\n"
