"""`hpcadv check-cluster`: verify that a SLURM cluster (master + workers) can run the advisor's jobs.

Checks, in order: nodes (sinfo) -> shared filesystem (binaries, jobs dir, /usr/bin/time visible on every node)
-> real sbatch test jobs: sequential, OpenMP, single-node MPI and a TWO-NODE MPI job with each MPI launcher.
Exit code 0 only when everything the advisor needs works."""
from __future__ import annotations

import re
from pathlib import Path

from .config import Config, Hardware
from .parsing import parse_result_line
from .scheduler import SlurmScheduler
from .slurm import JobSpec, SlurmError, job_name, render_script, run_cmd, write_script


def _srun_all_nodes(hw: Hardware, args: list[str], timeout: float = 60):
    base = ["srun", f"--nodes={hw.nodes}", "--ntasks-per-node=1", "--time=00:02:00", "--label"]
    if hw.partition:
        base.append(f"--partition={hw.partition}")
    return run_cmd(base + args, timeout)


def _line(ok: bool, text: str) -> str:
    return f"  [{'ok' if ok else 'FAIL'}] {text}"


def _run_job(cfg: Config, spec: JobSpec, launcher: str | None = None, wait: float = 240):
    c = cfg.override(execution={"mpi_launcher": launcher}) if launcher else cfg
    sched = SlurmScheduler(c)
    path = write_script(render_script(spec, c), c, f"check_{spec.application}_{spec.nodes}n_{launcher or 'x'}")
    jid = sched.submit_and_wait(path, wait)
    out = c.path("jobs_dir") / f"{job_name(spec.application)}_{jid}.out"
    text = out.read_text(errors="replace") if out.exists() else ""
    return jid, text, parse_result_line(text)


def check_cluster(cfg: Config, hw: Hardware, quick: bool = False, log=print) -> int:
    problems: list[str] = []
    log(f"Cluster: {hw.nodes} node(s) x {hw.cores_per_node} cores, {hw.node_memory_gb} GB/node "
        f"(advisor may request {hw.max_node_memory_gb} GB per node), placement={hw.placement}")
    if not hw.cluster:
        log("  [FAIL] SLURM cluster not detected (sinfo unreachable). Run on the master node with SLURM running "
            "and scheduler.mode = \"slurm\".")
        return 1
    log("  nodes: " + ", ".join(hw.node_names))
    for n in hw.notes:
        log(f"  [warn] {n}")
    if hw.nodes < 2:
        log("  [warn] only one usable node: multi-node MPI cannot be tested")

    # ---- 1. shared filesystem --------------------------------------------------------------------------
    log("1. shared filesystem / software on every node")
    bin_dir, jobs_dir = cfg.path("bin_dir"), cfg.path("jobs_dir")
    jobs_dir.mkdir(parents=True, exist_ok=True)
    for label, flag, path in (("binary matmul_seq", "-x", bin_dir / "matmul_seq"),
                              ("binary matmul_omp", "-x", bin_dir / "matmul_omp"),
                              ("binary matmul_mpi", "-x", bin_dir / "matmul_mpi"),
                              ("jobs directory", "-d", jobs_dir), ("/usr/bin/time", "-x", Path("/usr/bin/time"))):
        try:
            r = _srun_all_nodes(hw, ["test", flag, str(path)])
            ok = r.returncode == 0
        except SlurmError as exc:
            ok, r = False, None
            log(f"     {exc}")
        log(_line(ok, f"{label}: {path}"))
        if not ok:
            problems.append(f"{label} not visible on every node ({path}) - share the project directory (NFS) at the "
                            "same path and install `time` on the workers")
    try:
        r = _srun_all_nodes(hw, ["sh", "-c", "command -v mpirun"])
        log(_line(r.returncode == 0, "mpirun on every node"))
        if r.returncode != 0:
            problems.append("mpirun missing on some node (sudo apt install openmpi-bin libopenmpi-dev)")
    except SlurmError as exc:
        log(f"     {exc}")
    if problems:
        log("Stopping: fix the shared-filesystem problems first.")
        for p in problems:
            log("  -> " + p)
        return 1

    # ---- 2. real jobs -----------------------------------------------------------------------------------
    log("2. real test jobs through sbatch --wait")
    tests = [("sequential n=256", JobSpec("matmul_seq", 256, 1, 1, 1, 0.5, 120), None),
             ("OpenMP 2 threads n=256", JobSpec("matmul_omp", 256, min(2, hw.cores_per_node), min(2, hw.cores_per_node),
                                                1, 0.5, 120), None),
             ("MPI 2 ranks, 1 node", JobSpec("matmul_mpi", 256, 2, 1, 2, 0.5, 120), None)]
    for label, spec, launcher in tests:
        try:
            jid, text, res = _run_job(cfg, spec, launcher)
            ok = bool(res and res["program_status"] == "OK")
            log(_line(ok, f"{label} (job {jid})" + (f" runtime {res['runtime_sec']:.4f}s" if ok else "")))
            if not ok:
                problems.append(f"{label} failed; see jobs/hpcadv_{spec.application}_{jid}.out")
        except SlurmError as exc:
            log(_line(False, f"{label}: {str(exc)[:120]}"))
            problems.append(f"{label}: {exc}")

    if hw.nodes >= 2 and not quick:
        log("3. two-node MPI job with each launcher (choose the first that works for [execution].mpi_launcher)")
        working = []
        for launcher in ("mpirun", "srun", "mpirun_hostfile"):
            spec = JobSpec("matmul_mpi", 256, 2, 1, 2, 0.5, 180, nodes=2, max_tasks_per_node=1)
            try:
                jid, text, res = _run_job(cfg, spec, launcher, wait=300)
                ok = bool(res and res["program_status"] == "OK")
                nl = re.search(r"^NODELIST,(\S+),(\d+)", text, re.M)
                nodes_used = int(nl.group(2)) if nl else 0
                ok = ok and nodes_used == 2
                log(_line(ok, f"launcher={launcher:16s} job {jid}, nodes used: {nodes_used}"))
                if ok:
                    working.append(launcher)
            except SlurmError as exc:
                log(_line(False, f"launcher={launcher}: {str(exc)[:100]}"))
        if working:
            cur = cfg["execution"].get("mpi_launcher", "mpirun")
            if cur in working:
                log(f"  configured mpi_launcher = \"{cur}\" works.")
            else:
                log(f"  -> set  [execution] mpi_launcher = \"{working[0]}\"  in config/config.toml "
                    f"(configured \"{cur}\" does not work).")
                problems.append("configured mpi_launcher does not work across nodes")
        else:
            problems.append("no MPI launcher works across 2 nodes: check passwordless ssh / PMIx / firewall "
                            "(docs/10_CLUSTER_GUIDE.md, section Troubleshooting)")
    log("RESULT: " + ("cluster OK - run `make cluster-dataset`" if not problems else "problems found"))
    for p in problems:
        log("  -> " + p)
    return 0 if not problems else 1
