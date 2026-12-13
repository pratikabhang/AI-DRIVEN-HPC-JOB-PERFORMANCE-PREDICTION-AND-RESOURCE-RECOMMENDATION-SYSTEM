"""Local direct benchmark execution (NOT SLURM). Measures wall time, peak RSS and CPU time via wait4(),
enforces a time limit (kill -> TIMEOUT) and an emulated memory limit (prlimit --data -> allocation fails)."""
from __future__ import annotations

import os
import shutil
import signal
import tempfile
import time
from pathlib import Path

from .config import Config, Hardware
from .features import GIB
from .parsing import parse_result_line, parse_time_wrapper

OOM_MARKERS = ("allocation failed", "Cannot allocate memory", "std::bad_alloc")


def build_command(app: str, n: int, procs: int, seed: int, bin_dir: Path, cfg: Config,
                  oversubscribe: bool = False) -> list[str]:
    exe = str(Path(bin_dir) / app)
    if app == "matmul_mpi":
        cmd = ["mpirun"]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.append("--allow-run-as-root")
        if oversubscribe:  # more ranks than cores: only for pipeline experiments (rows are flagged)
            cmd += ["--oversubscribe", "--mca", "mpi_yield_when_idle", "1"]
        cmd += list(cfg["execution"].get("mpi_extra_args", []))
        return cmd + ["-np", str(int(procs)), exe, str(int(n)), str(int(seed))]
    return [exe, str(int(n)), str(int(seed))]


def classify(timed_out: bool, exit_code: int, program_status: str | None, stderr: str) -> str:
    if timed_out:
        return "TIMEOUT"
    if exit_code == 0 and program_status == "OK":
        return "SUCCESS"
    if program_status == "WRONG":
        return "WRONG_RESULT"
    if any(m in stderr for m in OOM_MARKERS) or exit_code in (-9, 137):
        return "OUT_OF_MEMORY"
    return "FAILED"


def run_benchmark(app: str, n: int, threads: int, procs: int, cfg: Config, hw: Hardware,
                  memory_limit_gb: float | None = None, time_limit_sec: float | None = None,
                  seed: int | None = None) -> dict:
    """Run one benchmark process and return a measurement dictionary (never raises for job failures)."""
    seed = cfg["execution"]["seed"] if seed is None else seed
    bin_dir = cfg.path("bin_dir")
    out = {"application": app, "input_size": n, "threads": threads, "mpi_processes": procs,
           "memory_limit_gb": memory_limit_gb, "time_limit_sec": time_limit_sec, "memory_enforcement": "none",
           "runtime_sec": None, "compute_sec": None, "checksum": None, "elapsed_sec": None,
           "cpu_time_sec": None, "cpu_utilization": None, "max_rss_gb": None, "exit_code": None,
           "status": "FAILED", "stderr_tail": "", "stdout_tail": ""}
    exe = bin_dir / app
    if not exe.exists():
        out["stderr_tail"] = f"binary not found: {exe} (run `make build`)"
        return out
    if app == "matmul_mpi" and not shutil.which("mpirun"):
        out["stderr_tail"] = "mpirun not found (sudo apt install openmpi-bin libopenmpi-dev)"
        return out

    cmd = build_command(app, n, procs, seed, bin_dir, cfg, oversubscribe=procs > hw.physical_cores)
    if memory_limit_gb and app != "matmul_mpi" and shutil.which("prlimit"):
        cmd = ["prlimit", f"--data={int(memory_limit_gb * GIB)}", "--"] + cmd
        out["memory_enforcement"] = "rlimit_data"
    # ru_maxrss of a forked child inherits the parent's RSS high-water mark, so peak memory is read from
    # /usr/bin/time (small wrapper process) when available; wait4() rusage is the fallback.
    time_bin = "/usr/bin/time" if os.access("/usr/bin/time", os.X_OK) else None
    time_file = None
    if time_bin:
        fd, time_file = tempfile.mkstemp(prefix="hpcadv_time_")
        os.close(fd)
        cmd = [time_bin, "-o", time_file, "-f", "TIMEV,%e,%M"] + cmd
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": str(int(threads)), "OMP_PROC_BIND": cfg["execution"]["omp_proc_bind"],
                "OMP_PLACES": cfg["execution"]["omp_places"]})
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update({"OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1"})

    import subprocess
    with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
        t_start = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env, start_new_session=True, shell=False)
        timed_out = False
        while True:
            pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            if time_limit_sec is not None and time.monotonic() - t_start > time_limit_sec:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                pid, status, ru = os.wait4(proc.pid, 0)
                break
            time.sleep(0.004)
        wall = time.monotonic() - t_start
        exit_code = os.waitstatus_to_exitcode(status)
        proc.returncode = exit_code
        fo.seek(0); fe.seek(0)
        stdout = fo.read().decode(errors="replace")
        stderr = fe.read().decode(errors="replace")

    res = parse_result_line(stdout)
    rss_gb = round(ru.ru_maxrss / 1024 / 1024, 6)   # Linux ru_maxrss is KiB (fallback value)
    if time_file:
        try:
            tw = parse_time_wrapper(Path(time_file).read_text())
            if tw:
                rss_gb = round(tw["max_rss_gb"], 6)
        except OSError:
            pass
        finally:
            Path(time_file).unlink(missing_ok=True)
    out.update({"exit_code": exit_code, "elapsed_sec": round(wall, 6),
                "cpu_time_sec": round(ru.ru_utime + ru.ru_stime, 6), "max_rss_gb": rss_gb,
                "stdout_tail": stdout[-400:], "stderr_tail": stderr[-400:]})
    workers = max(1, threads * procs)
    out["cpu_utilization"] = round(out["cpu_time_sec"] / (wall * workers), 4) if wall > 0 else None
    if res and not timed_out:
        out.update({"runtime_sec": res["runtime_sec"], "compute_sec": res["compute_sec"],
                    "checksum": res["checksum"]})
    out["status"] = classify(timed_out, exit_code, res["program_status"] if res else None, stderr)
    return out
