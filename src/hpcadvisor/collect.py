"""Automated, reproducible benchmark data collection (local direct execution or real SLURM)."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Config, Hardware
from .dataset import RAW_COLUMNS
from .environment import write_env_json
from .cluster import per_node_memory_gb
from .features import est_mem_gb
from .runner import run_benchmark

PROFILES = {
    # smoke: seconds, for tests/demo.  quick: ~5 min on a laptop.  full: the synopsis matrix for a real node.
    "smoke": dict(sizes=[128, 256], workers=[1, 2], reps=2, time_limit=600, risk_mem_sizes=[768],
                  risk_time_sizes=[512], risk_reps=1),
    "quick": dict(sizes=[128, 256, 384, 512, 648, 768, 816, 1024, 1536, 2048], workers=[1, 2, 4], reps=3,
                  time_limit=600, risk_mem_sizes=[1024, 1536, 2048], risk_time_sizes=[1024, 1536, 2048],
                  risk_reps=2),
    # cluster: sized for a small SLURM cluster (e.g. 1 master + 3 workers). workers="auto" derives the OpenMP and
    # MPI worker lists from the detected topology (1 .. cores_per_node on one node; MPI up to all cores / nodes).
    "cluster": dict(sizes=[256, 512, 768, 1024, 1536, 2048, 3072, 4096], workers="auto", reps=3, time_limit=3600,
                    risk_mem_sizes=[1024, 2048, 3072], risk_time_sizes=[2048, 3072, 4096], risk_reps=2),
    "cluster_full": dict(sizes=[512, 1024, 2048, 3072, 4096, 6144, 8192, 10000], workers="auto", reps=3,
                         time_limit=7200, risk_mem_sizes=[2048, 4096, 6144], risk_time_sizes=[4096, 6144, 8192],
                         risk_reps=2),
    "full": dict(sizes=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 10000, 5040, 6352],
                 workers=[1, 2, 4, 8], reps=3, time_limit=7200, risk_mem_sizes=[4000, 6000, 8000],
                 risk_time_sizes=[4000, 8000], risk_reps=2),
}
MEM_FACTORS = [0.5, 0.9, 1.5]
TIME_FACTORS = [0.4, 0.8, 1.5]


@dataclass
class Experiment:
    sweep: str
    application: str
    input_size: int
    threads: int
    mpi_processes: int
    memory_gb: float
    time_limit_sec: float
    mem_limit_enforced: bool = False
    nodes: int = 1

    @property
    def workers(self) -> int:
        return self.threads * self.mpi_processes

    @property
    def kind(self) -> str:
        return self.application.split("_")[1]


def memory_tier(app: str, n: int, procs: int, cfg: Config) -> float:
    need = 1.5 * est_mem_gb(app, n, procs)
    tiers = cfg["recommendation"]["memory_tiers_gb"]
    return next((t for t in tiers if t >= need), float(tiers[-1]))


def auto_workers(hw: Hardware) -> tuple[list[int], list[int]]:
    """(OpenMP workers, MPI workers) for a topology: powers of two up to the limit plus whole-node multiples."""
    cpn, total = max(1, hw.cores_per_node), hw.max_cores
    omp = {2**i for i in range(0, 12) if 2**i <= cpn} | {cpn}
    mpi = {2**i for i in range(0, 12) if 2**i <= total} | {k * cpn for k in range(1, hw.nodes + 1)
                                                         if k * cpn <= total} | {total}
    return sorted(omp), sorted(mpi)


def configs_for(sizes: list[int], workers, max_cores: int, allow_over: bool, hw: Hardware | None = None):
    if workers == "auto":
        if hw is None:
            raise ValueError("workers='auto' needs the hardware description")
        w_omp, w_mpi = auto_workers(hw)
    else:
        w_omp = w_mpi = list(workers)
        if hw is not None and hw.cluster:                  # OpenMP cannot span nodes
            w_omp = [w for w in w_omp if allow_over or w <= hw.cores_per_node]
    w_omp = [w for w in w_omp if allow_over or w <= max_cores]
    w_mpi = [w for w in w_mpi if allow_over or w <= max_cores]
    for n in sizes:
        yield n, "matmul_seq", 1, 1
        for w in w_omp:
            yield n, "matmul_omp", w, 1
        for w in w_mpi:
            yield n, "matmul_mpi", 1, w


def runtime_matrix(profile: str, cfg: Config, hw: Hardware, allow_over: bool) -> list[Experiment]:
    p = PROFILES[profile]
    out = []
    for n, app, th, pr in configs_for(p["sizes"], p["workers"], hw.max_cores, allow_over, hw):
        mem = memory_tier(app, n, pr, cfg)
        nodes = hw.nodes_for(app, th * pr)
        if hw.cluster and (mem > hw.max_memory_gb or per_node_memory_gb(app, mem, th * pr, nodes) > hw.max_node_memory_gb):
            continue                                       # does not fit the nodes: never submit such a job
        out.append(Experiment("runtime", app, n, th, pr, mem, p["time_limit"], True, nodes))
    return out


def risk_memory_matrix(profile: str, cfg: Config, hw: Hardware, allow_over: bool) -> list[Experiment]:
    """Memory limit = factor x estimated need (seq/OpenMP only: the rlimit emulation does not apply to MPI)."""
    p = PROFILES[profile]
    out = []
    for n in p["risk_mem_sizes"]:
        for app, th in (("matmul_seq", 1), ("matmul_omp", 1), ("matmul_omp", 2)):
            if th > hw.max_cores and not allow_over:
                continue
            if th > hw.cores_per_node and not allow_over:
                continue
            for f in MEM_FACTORS:
                out.append(Experiment("risk_mem", app, n, th, 1, round(f * est_mem_gb(app, n, 1), 6),
                                      p["time_limit"], True))
    return out


def risk_time_matrix(profile: str, medians: dict, hw: Hardware, allow_over: bool) -> list[Experiment]:
    """Deliberately short wall-time limits = factor x measured median runtime of the same configuration."""
    p = PROFILES[profile]
    out = []
    for n in p["risk_time_sizes"]:
        for app, th, pr in (("matmul_seq", 1, 1), ("matmul_omp", 2, 1), ("matmul_mpi", 1, 2)):
            if th * pr > hw.max_cores and not allow_over:
                continue
            if app == "matmul_omp" and th > hw.cores_per_node and not allow_over:
                continue
            med = medians.get((app, n, th * pr))
            if not med:
                continue
            for f in TIME_FACTORS:
                out.append(Experiment("risk_time", app, n, th, pr, memory_tier(app, n, pr, Config({"recommendation": {
                    "memory_tiers_gb": [0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256]}}, Path("."))),
                    max(0.05, round(f * med, 4)), False, hw.nodes_for(app, th * pr)))
    return out


def _row(exp: Experiment, res: dict, run_id: str, profile: str, mode: str, rep: int, warm: bool,
         hw: Hardware, env_id: str, job_id: str = "", job_state: str = "") -> dict:
    return {
        "run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_origin": "measured", "execution_mode": mode, "profile": profile, "sweep": exp.sweep,
        "application": exp.application, "implementation_type": exp.kind, "input_size": exp.input_size,
        "cpu_cores": exp.workers, "threads": exp.threads, "mpi_processes": exp.mpi_processes,
        "memory_gb": exp.memory_gb, "gpu": 0, "time_limit_sec": exp.time_limit_sec,
        "requested_resources": f"cores={exp.workers};mem_gb={exp.memory_gb};time_s={exp.time_limit_sec}",
        "repetition": rep, "is_warmup": int(warm), "runtime_sec": res.get("runtime_sec"),
        "compute_sec": res.get("compute_sec"), "elapsed_sec": res.get("elapsed_sec"),
        "cpu_time_sec": res.get("cpu_time_sec"), "cpu_utilization": res.get("cpu_utilization"),
        "max_rss_gb": res.get("max_rss_gb"), "status": res["status"], "exit_code": res.get("exit_code"),
        "job_state": job_state or res["status"], "scheduler_job_id": job_id, "checksum": res.get("checksum"),
        "memory_enforcement": res.get("memory_enforcement", "none"),
        "host_cores": hw.host_cores_for(exp.application),
        "oversubscribed": int(exp.workers > hw.host_cores_for(exp.application)), "environment_id": env_id,
        "nodes": exp.nodes,
    }


def _execute_slurm(exp: Experiment, cfg: Config, hw: Hardware) -> tuple[dict, str, str]:
    """One run through real sbatch --wait. The two risk sweeps use EMULATED limits (documented in the dataset
    column memory_enforcement): memory via prlimit --data, wall time via `timeout`, because SLURM's own limits
    are whole minutes and cgroup memory enforcement may be off."""
    from .scheduler import SlurmScheduler, outcome_from_slurm
    from .slurm import job_name, make_jobspec, render_script, write_script
    from .validation import Workload
    cl = cfg.data.get("cluster", {})
    sched = SlurmScheduler(cfg)
    wl = Workload(exp.application, exp.input_size, exp.workers, exp.threads, exp.mpi_processes, exp.memory_gb, 0,
                  exp.time_limit_sec)
    over: dict = {"exclusive": bool(cl.get("exclusive_benchmarks", True)) and hw.cluster}
    enforcement = "slurm"
    if exp.sweep == "risk_mem":                              # emulated memory limit, generous SLURM allocation
        floor = float(cl.get("slurm_mem_floor_gb", 0.5))
        over.update(rlimit_data_gb=exp.memory_gb, mem_per_node_gb=max(exp.memory_gb * 2, floor))
        enforcement = "rlimit_data"
    elif exp.sweep == "risk_time":                           # emulated wall limit below SLURM's granularity
        over.update(soft_time_limit_sec=exp.time_limit_sec, time_limit_sec=max(120.0, exp.time_limit_sec + 90))
        enforcement = "timeout_soft"
    spec = make_jobspec(wl, cfg, hw, **over)
    path = write_script(render_script(spec, cfg), cfg,
                        f"collect_{exp.application}_{exp.input_size}_{exp.workers}_{exp.sweep}")
    jid = sched.submit_and_wait(path, spec.time_limit_sec + 600)
    out_file = cfg.path("jobs_dir") / f"{job_name(exp.application)}_{jid}.out"
    text = out_file.read_text(errors="replace") if out_file.exists() else ""
    oc = outcome_from_slurm(sched.accounting(jid), text) or {"state": "UNKNOWN", "status": "FAILED"}
    res = {"status": oc["status"], "runtime_sec": oc.get("runtime_sec"), "elapsed_sec": oc.get("elapsed_sec"),
           "cpu_time_sec": oc.get("cpu_time_sec"), "max_rss_gb": oc.get("max_rss_gb"),
           "exit_code": oc.get("exit_code"), "checksum": oc.get("checksum"),
           "memory_enforcement": enforcement}
    return res, jid, oc["state"]


def _ckey(sweep, app, n, th, pr, mem, tl) -> tuple:
    return (str(sweep), str(app), int(n), int(th), int(pr), round(float(mem), 5), round(float(tl), 3))


def collect(profile: str, mode: str, cfg: Config, hw: Hardware, allow_oversubscribe: bool = False,
            out_path: Path | None = None, log=print, resume: bool = False,
            time_budget_sec: float | None = None) -> tuple[Path, bool]:
    """Run the experiment matrix. Returns (csv_path, finished).
    resume=True continues an interrupted file (incomplete configurations are discarded and re-run);
    time_budget_sec stops cleanly at a configuration boundary so long collections can be run in chunks."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    if mode not in ("local", "slurm"):
        raise ValueError("mode must be local or slurm")
    raw_dir = cfg.path("raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    p = PROFILES[profile]
    kept_rows: list[dict] = []
    if resume:
        if not out_path or not Path(out_path).exists():
            raise ValueError("resume needs an existing out_path")
        stamp = Path(out_path).stem.split("_")[-1]
        with open(out_path, newline="") as fh:
            existing = list(csv.DictReader(fh))
        groups: dict = {}
        for r in existing:
            k = _ckey(r["sweep"], r["application"], r["input_size"], r["threads"], r["mpi_processes"],
                      r["memory_gb"], r["time_limit_sec"])
            groups.setdefault(k, []).append(r)
        reps_for = {"runtime": p["reps"], "risk_mem": p["risk_reps"], "risk_time": p["risk_reps"]}
        for k, rows in groups.items():
            nonwarm = [r for r in rows if r["is_warmup"] == "0"]
            if len(nonwarm) == reps_for.get(k[0], 0) and len(nonwarm) < len(rows):
                kept_rows += rows
    out_path = Path(out_path) if out_path else raw_dir / f"runs_{profile}_{stamp}.csv"
    envf = raw_dir / f"env_{profile}_{stamp}.json"
    if not envf.exists():
        env = write_env_json(envf, hw)
        env["oversubscription_allowed"] = allow_oversubscribe
        envf.write_text(json.dumps(env, indent=2))
    env_id = hashlib.sha256(envf.read_bytes()).hexdigest()[:12]
    done_keys = {_ckey(r["sweep"], r["application"], r["input_size"], r["threads"], r["mpi_processes"],
                       r["memory_gb"], r["time_limit_sec"]) for r in kept_rows}
    counter = max([int(r["run_id"].rsplit("-", 1)[1]) for r in kept_rows], default=0)
    seen_runtimes: dict = {}
    for r in kept_rows:
        if r["sweep"] == "runtime" and r["status"] == "SUCCESS" and r["is_warmup"] == "0":
            seen_runtimes.setdefault((r["application"], int(r["input_size"]),
                                      int(r["threads"]) * int(r["mpi_processes"])), []).append(float(r["runtime_sec"]))
    t_start = time.monotonic()
    finished = True

    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RAW_COLUMNS)
        w.writeheader()
        for r in kept_rows:
            w.writerow(r)
        fh.flush()

        def run_one(exp: Experiment, rep: int, warm: bool) -> dict:
            nonlocal counter
            counter += 1
            run_id = f"{profile}-{stamp}-{counter:05d}"
            if mode == "local":
                res = run_benchmark(exp.application, exp.input_size, exp.threads, exp.mpi_processes, cfg, hw,
                                    memory_limit_gb=exp.memory_gb if exp.mem_limit_enforced else None,
                                    time_limit_sec=exp.time_limit_sec)
                jid, jstate = "", ""
            else:
                res, jid, jstate = _execute_slurm(exp, cfg, hw)
            row = _row(exp, res, run_id, profile, mode, rep, warm, hw, env_id, jid, jstate)
            w.writerow(row)
            fh.flush()
            return row

        def sweep(exps: list[Experiment], reps: int, label: str) -> bool:
            todo = [e for e in exps if _ckey(e.sweep, e.application, e.input_size, e.threads, e.mpi_processes,
                                              e.memory_gb, e.time_limit_sec) not in done_keys]
            log(f"[{label}] {len(exps)} configurations ({len(exps) - len(todo)} already done), "
                f"{reps} repetitions + 1 warm-up each")
            for i, exp in enumerate(todo, 1):
                if time_budget_sec is not None and time.monotonic() - t_start > time_budget_sec:
                    return False
                run_one(exp, 0, True)  # warm-up (recorded, excluded from the dataset)
                for rep in range(1, reps + 1):
                    row = run_one(exp, rep, False)
                    if exp.sweep == "runtime" and row["status"] == "SUCCESS":
                        seen_runtimes.setdefault((exp.application, exp.input_size, exp.workers), []).append(
                            row["runtime_sec"])
                if i % 10 == 0 or i == len(todo):
                    log(f"  {label}: {i}/{len(todo)} remaining configurations done")
            return True

        finished = sweep(runtime_matrix(profile, cfg, hw, allow_oversubscribe), p["reps"], "runtime")
        if finished:
            finished = sweep(risk_memory_matrix(profile, cfg, hw, allow_oversubscribe), p["risk_reps"], "risk_mem")
        if finished:
            medians = {k: statistics.median(v) for k, v in seen_runtimes.items() if v}
            finished = sweep(risk_time_matrix(profile, medians, hw, allow_oversubscribe), p["risk_reps"], "risk_time")
    log(f"{'FINISHED' if finished else 'PARTIAL (resume to continue)'}: {out_path}")
    return out_path, finished


if __name__ == "__main__":
    sys.exit("use: python -m hpcadvisor.cli collect --profile quick")
