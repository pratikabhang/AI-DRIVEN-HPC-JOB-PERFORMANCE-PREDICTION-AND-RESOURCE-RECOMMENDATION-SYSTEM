"""SLURM job-script generation and safe command wrappers (no shell, allow-listed commands only)."""
from __future__ import annotations

import math
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Config

ALLOWED_COMMANDS = {"sbatch", "squeue", "sacct", "scancel", "scontrol", "sinfo", "srun"}
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{0,64}$")
_JOB_ID = re.compile(r"^\d{1,12}$")


class SlurmError(RuntimeError):
    pass


def run_cmd(args: list[str], timeout: float = 30) -> subprocess.CompletedProcess:
    """Run an allow-listed SLURM command. shell=False, bounded timeout, list arguments only."""
    if not args or args[0] not in ALLOWED_COMMANDS:
        raise SlurmError(f"command not allowed: {args[:1]}")
    if not shutil.which(args[0]):
        raise SlurmError(f"{args[0]} not found on PATH (SLURM not installed)")
    if any(not isinstance(a, str) for a in args):
        raise SlurmError("arguments must be strings")
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, shell=False)
    except subprocess.TimeoutExpired as exc:
        raise SlurmError(f"{args[0]} timed out after {timeout}s") from exc


def valid_job_id(job_id: str) -> str:
    if not _JOB_ID.match(str(job_id)):
        raise SlurmError(f"invalid SLURM job id: {str(job_id)[:20]!r}")
    return str(job_id)


@dataclass(frozen=True)
class JobSpec:
    application: str
    input_size: int
    cpu_cores: int
    threads: int
    mpi_processes: int
    memory_gb: float                 # TOTAL job memory (the model's definition)
    time_limit_sec: float            # SLURM wall limit (whole minutes)
    seed: int = 42
    # ---- cluster options (defaults reproduce a one-node job) -----------------------------------------
    nodes: int = 1
    mem_per_node_gb: float | None = None   # SLURM --mem is per node; None = memory_gb
    max_tasks_per_node: int = 0            # 0 = no limit (SLURM decides)
    exclusive: bool = False                # whole nodes (clean timings for dataset collection)
    soft_time_limit_sec: float | None = None   # emulated limit below SLURM's 1-minute granularity
    rlimit_data_gb: float | None = None        # emulated memory limit (prlimit --data) when cgroups are off


_MPI_LAUNCHERS = ("mpirun", "srun", "mpirun_hostfile")
_SAFE_WORD = re.compile(r"^[A-Za-z0-9_.+/-]{1,64}$")


def format_walltime(seconds: float) -> str:
    """Round UP to whole minutes (SLURM granularity) and format HH:MM:SS (D-HH:MM:SS above 24 h)."""
    minutes = max(1, math.ceil(seconds / 60.0))
    days, rem = divmod(minutes, 1440)
    hours, mins = divmod(rem, 60)
    return f"{days}-{hours:02d}:{mins:02d}:00" if days else f"{hours:02d}:{mins:02d}:00"


def job_name(app: str) -> str:
    return f"hpcadv_{app}"


def _mpi_command(spec: JobSpec, cfg: Config, exe: str, outer: str) -> list[str]:
    """Lines that launch the MPI program. mpirun uses Open MPI's SLURM integration; srun needs PMIx/PMI2;
    mpirun_hostfile builds a hostfile from the allocation (needs passwordless ssh between nodes)."""
    ex = cfg["execution"]
    launcher = str(ex.get("mpi_launcher", "mpirun"))
    if launcher not in _MPI_LAUNCHERS:
        raise SlurmError(f"unknown mpi_launcher {launcher!r}; choose from {', '.join(_MPI_LAUNCHERS)}")
    extra = " ".join(shlex.quote(a) for a in ex.get("mpi_extra_args", []))
    args = f"$TIMECMD {exe} {spec.input_size} {spec.seed}"      # every rank is timed -> peak RSS per rank
    lines: list[str] = []
    if launcher == "srun":
        flag = str(ex.get("srun_mpi_flag", "pmix"))
        if not _SAFE_WORD.match(flag):
            raise SlurmError("unsafe srun_mpi_flag in config")
        mpi_opt = f"--mpi={flag}" if flag and flag != "none" else ""
        lines.append(" ".join(x for x in (f"{outer}srun".strip(), mpi_opt, '-n "$SLURM_NTASKS"', args) if x))
        return lines
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        lines.append("export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1  # root only (containers)")
    if launcher == "mpirun_hostfile":
        slots = max(1, math.ceil(spec.mpi_processes / max(1, spec.nodes)))
        lines += ['HOSTFILE="$(mktemp)"',
                  f"scontrol show hostnames \"$SLURM_JOB_NODELIST\" | awk '{{print $1\" slots={slots}\"}}' > \"$HOSTFILE\"",
                  " ".join(x for x in (f"{outer}mpirun".strip(), extra, '--hostfile "$HOSTFILE"',
                                       '-np "$SLURM_NTASKS"', args) if x)]
    else:
        lines.append(" ".join(x for x in (f"{outer}mpirun".strip(), extra, '-np "$SLURM_NTASKS"', args) if x))
    return lines


def render_script(spec: JobSpec, cfg: Config) -> str:
    """Build a job script from a fixed template. Only validated numbers and allow-listed names are used."""
    app = spec.application
    if app not in ("matmul_seq", "matmul_omp", "matmul_mpi"):
        raise SlurmError(f"unsupported application: {app!r}")
    ints = [spec.input_size, spec.cpu_cores, spec.threads, spec.mpi_processes, spec.seed, spec.nodes,
            spec.max_tasks_per_node]
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in ints) or spec.nodes < 1:
        raise SlurmError("numeric job parameters must be non-negative integers")
    for v in (spec.memory_gb, spec.mem_per_node_gb, spec.soft_time_limit_sec, spec.rlimit_data_gb):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0):
            raise SlurmError("memory / time parameters must be finite non-negative numbers")
    bin_dir, jobs_dir = cfg.path("bin_dir"), cfg.path("jobs_dir")
    ntasks = spec.mpi_processes if app == "matmul_mpi" else 1
    cpt = spec.threads if app == "matmul_omp" else 1
    nodes = spec.nodes if app == "matmul_mpi" else 1
    mem_mb = max(1, math.ceil((spec.mem_per_node_gb if spec.mem_per_node_gb is not None else spec.memory_gb) * 1024))
    sch = cfg["scheduler"]
    lines = ["#!/bin/bash", f"#SBATCH --job-name={job_name(app)}"]
    if app == "matmul_mpi" and (nodes > 1 or cfg.data.get("cluster", {}).get("force_nodes_flag", False)):
        lines.append(f"#SBATCH --nodes={nodes}")
    lines += [f"#SBATCH --ntasks={ntasks}"]
    if nodes > 1 and spec.max_tasks_per_node:
        lines.append(f"#SBATCH --ntasks-per-node={spec.max_tasks_per_node}")
    lines += [f"#SBATCH --cpus-per-task={cpt}", f"#SBATCH --mem={mem_mb}M",
              f"#SBATCH --time={format_walltime(spec.time_limit_sec)}",
              f"#SBATCH --output={jobs_dir}/%x_%j.out"]
    if spec.exclusive:
        lines.append("#SBATCH --exclusive")
    for key in ("partition", "account", "qos"):
        val = str(sch.get(key, "") or "")
        if val:
            if not _SAFE_NAME.match(val):
                raise SlurmError(f"unsafe {key} name in config")
            lines.append(f"#SBATCH --{key}={val}")
    exe = shlex.quote(str(bin_dir / app))
    body = ["", "set -uo pipefail"]
    mods = [str(m) for m in cfg["execution"].get("module_loads", [])]
    if mods:
        if not all(_SAFE_WORD.match(m) for m in mods):
            raise SlurmError("unsafe module name in config [execution].module_loads")
        body.append("if command -v module >/dev/null 2>&1; then module load " + " ".join(mods) + "; fi")
    body += ['echo "JOBINFO,${SLURM_JOB_ID:-none},$(hostname),${SLURM_NTASKS:-1},${SLURM_CPUS_PER_TASK:-1}"',
             'echo "NODELIST,${SLURM_JOB_NODELIST:-none},${SLURM_JOB_NUM_NODES:-1}"',
             'TIMECMD=""']
    if cfg["execution"].get("use_time_wrapper", True):
        body.append('if [ -x /usr/bin/time ]; then TIMECMD="/usr/bin/time -f TIMEV,%e,%M"; fi')
    outer = ""
    if spec.soft_time_limit_sec is not None:                    # emulated wall limit (sub-minute sweeps)
        outer = f"timeout -s TERM -k 3 {max(0.05, spec.soft_time_limit_sec):.3f}s "
    prefix = "$TIMECMD " + outer
    if spec.rlimit_data_gb is not None and app != "matmul_mpi":  # emulated memory limit
        prefix += f"prlimit --data={int(spec.rlimit_data_gb * 1024**3)} -- "
    if app == "matmul_omp":
        body += ["export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK",
                 f"export OMP_PROC_BIND={shlex.quote(cfg['execution']['omp_proc_bind'])}",
                 f"export OMP_PLACES={shlex.quote(cfg['execution']['omp_places'])}",
                 f"{prefix}{exe} {spec.input_size} {spec.seed}"]
    elif app == "matmul_mpi":
        body += _mpi_command(spec, cfg, exe, outer)
    else:
        body.append(f"{prefix}{exe} {spec.input_size} {spec.seed}")
    body.append("rc=$?")
    if spec.soft_time_limit_sec is not None:
        body.append(f'if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then echo "SOFTLIMIT,TIMEOUT,{spec.soft_time_limit_sec:.3f}"; fi')
    body.append('exit "$rc"')
    return "\n".join(lines + body) + "\n"


def write_script(text: str, cfg: Config, tag: str) -> Path:
    jobs_dir = cfg.path("jobs_dir")
    jobs_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", tag)[:60]
    path = jobs_dir / f"{safe}.sh"
    path.write_text(text)
    path.chmod(0o750)
    return path


def make_jobspec(wl, cfg: Config, hw, **overrides) -> JobSpec:
    """JobSpec for a validated Workload on this hardware (node count, per-node memory, tasks per node)."""
    from .cluster import per_node_memory_gb, ranks_per_node
    nodes = hw.nodes_for(wl.application, wl.workers)
    kw = dict(application=wl.application, input_size=wl.input_size, cpu_cores=wl.cpu_cores, threads=wl.threads,
              mpi_processes=wl.mpi_processes, memory_gb=wl.memory_gb, time_limit_sec=wl.time_limit_sec,
              seed=cfg["execution"]["seed"], nodes=nodes,
              mem_per_node_gb=per_node_memory_gb(wl.application, wl.memory_gb, wl.workers, nodes),
              max_tasks_per_node=(hw.cores_per_node if hw.placement == "pack" else
                                  ranks_per_node(wl.workers, nodes)) if nodes > 1 else 0)
    kw.update(overrides)
    return JobSpec(**kw)
