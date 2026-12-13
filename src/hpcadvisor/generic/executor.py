"""Run one configuration of ANY application and measure it (runtime, peak memory, outcome).

LocalExecutor runs the program on this machine (development, laptops, single servers).
SlurmExecutor submits a generated script with `sbatch --wait` (the cluster path, used for profiling campaigns).
Both return a RunResult; the runtime is the program's own timer when spec.runtime_regex is set, otherwise the
measured wall time of the command."""
from __future__ import annotations

import os
import re
import resource  # noqa: F401
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

from ..config import Config, Hardware
from ..parsing import parse_time_wrapper
from ..runner import OOM_MARKERS
from ..scheduler import SlurmScheduler
from ..slurm import SlurmError
from .appspec import AppSpec
from .scriptgen import GenericJob, render_generic_script, slurm_job_name

OOM_TEXT = OOM_MARKERS + ("MemoryError", "out of memory", "Out of memory", "oom-kill", "OOM")


@dataclass
class RunResult:
    status: str                      # SUCCESS | TIMEOUT | OUT_OF_MEMORY | FAILED | WRONG_OUTPUT
    runtime_sec: float | None = None
    peak_rss_gb: float | None = None
    exit_code: int | None = None
    wall_sec: float | None = None
    scheduler_job_id: str | None = None
    note: str = ""
    tail: str = ""
    extra: dict = field(default_factory=dict)


def extract_runtime(spec: AppSpec, text: str) -> float | None:
    if not spec.runtime_regex:
        return None
    m = None
    for m in re.finditer(spec.runtime_regex, text):  # noqa: B007  (m is used after the loop: the LAST match wins)
        pass                          # the LAST match wins (programs print progress first)
    if m is None:
        return None
    try:
        v = float(m.group(1))
        return v if v >= 0 else None
    except (ValueError, IndexError):
        return None


def classify_text(spec: AppSpec, rc: int | None, text: str, timed_out: bool) -> str:
    if timed_out:
        return "TIMEOUT"
    if rc == 0:
        if spec.success_regex and not re.search(spec.success_regex, text):
            return "WRONG_OUTPUT"
        return "SUCCESS"
    if rc in (-9, 137) or any(m in text for m in OOM_TEXT):
        return "OUT_OF_MEMORY"
    return "FAILED"


class LocalExecutor:
    mode = "local"

    def __init__(self, cfg: Config, hw: Hardware):
        self.cfg, self.hw = cfg, hw

    def argv(self, spec: AppSpec, values: dict, ranks: int, threads: int) -> list[str]:
        mpi = spec.parallelism in ("mpi", "hybrid")
        argv = spec.build_argv(values, ranks if mpi else 1, threads if spec.parallelism in ("openmp", "hybrid") else 1, self.cfg)
        if mpi and ranks > 1:
            mpirun = shutil.which("mpirun")
            if not mpirun:
                raise SlurmError("mpirun not found: install Open MPI or use the SLURM executor")
            extra = list(self.cfg["execution"].get("mpi_extra_args", []))
            if ranks > self.hw.physical_cores:
                extra.append("--oversubscribe")
            if os.geteuid() == 0:
                extra.append("--allow-run-as-root")
            argv = [mpirun, *extra, "-np", str(ranks), *argv]
        return argv

    def run(self, spec: AppSpec, values: dict, ranks: int = 1, threads: int = 1, time_limit_sec: float | None = None,
            mem_limit_gb: float | None = None, **_) -> RunResult:
        limit = float(time_limit_sec or spec.profile_time_limit_sec)
        argv = self.argv(spec, values, ranks, threads)
        timecmd = ["/usr/bin/time", "-f", "TIMEV,%e,%M"] if os.access("/usr/bin/time", os.X_OK) else []
        env = {**os.environ, "OMP_NUM_THREADS": str(threads if spec.parallelism in ("openmp", "hybrid") else 1),
               "OMP_PROC_BIND": self.cfg["execution"]["omp_proc_bind"], "OMP_PLACES": self.cfg["execution"]["omp_places"]}
        env.update(dict(spec.env))
        cmd = argv if not timecmd else self._wrap_time(timecmd, argv)

        def limits():
            if mem_limit_gb:
                b = int(mem_limit_gb * 1024 ** 3)
                resource.setrlimit(resource.RLIMIT_DATA, (b, b))
        with tempfile.TemporaryFile() as out:
            t0 = time.perf_counter()
            try:
                p = subprocess.Popen(cmd, cwd=spec.workdir_path(self.cfg), stdout=out, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True, preexec_fn=limits if mem_limit_gb else None)
            except OSError as exc:
                return RunResult("FAILED", note=f"cannot start: {exc}")
            timed_out = False
            rusage = None
            while True:
                pid, status, rusage = os.wait4(p.pid, os.WNOHANG)
                if pid:
                    break
                if time.perf_counter() - t0 > limit:
                    timed_out = True
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    _, status, rusage = os.wait4(p.pid, 0)
                    break
                time.sleep(0.01)
            wall = time.perf_counter() - t0
            out.seek(0)
            text = out.read().decode("utf-8", "replace")
        rc = os.waitstatus_to_exitcode(status)
        st = classify_text(spec, rc, text, timed_out)
        tv = parse_time_wrapper(text)
        rss = tv["max_rss_gb"] if tv else (rusage.ru_maxrss / 1024 / 1024 if rusage else None)   # KiB -> GiB
        rt = extract_runtime(spec, text)
        if rt is None:
            rt = tv["elapsed_wall_sec"] if tv else wall
        return RunResult(st, rt if st == "SUCCESS" else (rt if rt else None), rss, rc, wall, None,
                         "rss from /usr/bin/time" if tv else "rss from wait4 rusage (install `time` for exact values)",
                         text[-1500:])

    @staticmethod
    def _wrap_time(timecmd: list[str], argv: list[str]) -> list[str]:
        # MPI: time every rank (peak RSS per process) - put the wrapper behind `-np N`
        if os.path.basename(argv[0]) == "mpirun" and "-np" in argv:
            i = argv.index("-np") + 2
            return argv[:i] + timecmd + argv[i:]
        return timecmd + argv


class SlurmExecutor:
    mode = "slurm"

    def __init__(self, cfg: Config, hw: Hardware):
        self.cfg, self.hw = cfg, hw
        self.sched = SlurmScheduler(cfg)

    def job_for(self, spec: AppSpec, ranks: int, threads: int, mem_per_node_gb: float, time_limit_sec: float,
                soft: float | None = None, exclusive: bool = False) -> GenericJob:
        mpi = spec.parallelism in ("mpi", "hybrid")
        nodes = self.hw.nodes_for("matmul_mpi" if mpi else "matmul_omp", ranks)
        per_node = max(1, self.hw.cores_per_node // max(1, threads)) if mpi else 0
        return GenericJob(ranks, threads, nodes, mem_per_node_gb, time_limit_sec,
                          per_node if nodes > 1 else 0, exclusive, soft)

    def run(self, spec: AppSpec, values: dict, ranks: int = 1, threads: int = 1, time_limit_sec: float | None = None,
            mem_limit_gb: float | None = None, mem_per_node_gb: float | None = None, exclusive: bool | None = None, **_) -> RunResult:
        soft = float(time_limit_sec or spec.profile_time_limit_sec)
        cl = self.cfg.data.get("cluster", {})
        mem = mem_per_node_gb or max(1.0, self.hw.max_node_memory_gb * 0.9)       # generous: we MEASURE the real peak
        job = self.job_for(spec, ranks, threads, mem, max(120.0, soft + 90), soft,
                           bool(cl.get("exclusive_benchmarks", True)) and self.hw.cluster if exclusive is None else exclusive)
        script = render_generic_script(spec, values, job, self.cfg)
        d = self.cfg.path("jobs_dir")
        d.mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix=f"{spec.name}_run_", suffix=".sh", dir=d)
        with os.fdopen(fd, "w") as fh:
            fh.write(script)
        os.chmod(path, 0o750)
        try:
            jid = self.sched.submit_and_wait(path, job.time_limit_sec + 900)
        except SlurmError as exc:
            return RunResult("FAILED", note=str(exc)[:200])
        return outcome_to_result(self.cfg, spec, self.sched, jid)


def outcome_to_result(cfg: Config, spec: AppSpec, sched, jid: str) -> RunResult:
    out = cfg.path("jobs_dir") / f"{slurm_job_name(spec)}_{jid}.out"
    text = out.read_text(errors="replace") if out.exists() else ""
    acc = sched.accounting(jid) or {}
    state = str(acc.get("state", "UNKNOWN")).split()[0]
    rc = None
    m = re.match(r"^(\d+):", str(acc.get("exit_code", "")))
    if m:
        rc = int(m.group(1))
    timed_out = state.startswith("TIMEOUT") or "SOFTLIMIT,TIMEOUT" in text
    st = classify_text(spec, 0 if state.startswith("COMPLETED") else (rc if rc else 1), text, timed_out)
    if state.startswith("OUT_OF_MEMORY"):
        st = "OUT_OF_MEMORY"
    tv = parse_time_wrapper(text)
    rss = tv["max_rss_gb"] if tv else acc.get("max_rss_gb")
    rt = extract_runtime(spec, text)
    if rt is None:
        rt = tv["elapsed_wall_sec"] if tv else acc.get("elapsed_sec")
    return RunResult(st, rt if st == "SUCCESS" else None, rss, rc, acc.get("elapsed_sec"), jid,
                     f"state={state}", text[-1500:], {"state": state, "output": str(out)})
