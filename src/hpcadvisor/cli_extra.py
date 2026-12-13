"""Terminal experience: `status`, `doctor`, `versions`, `wizard`, `watch` (colour output when attached to a terminal)."""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from . import __version__

TTY = sys.stdout.isatty()
C = {"ok": "\033[32m", "warn": "\033[33m", "bad": "\033[31m", "dim": "\033[2m", "b": "\033[1m", "info": "\033[36m", "end": "\033[0m"}


def col(kind: str, text: str) -> str:
    return f"{C[kind]}{text}{C['end']}" if TTY else text


def _ctx(args):
    from .cli import _ctx as base_ctx
    return base_ctx(args)


def cmd_status(args) -> int:
    from . import live
    from .models import load_active
    cfg, hw, db = _ctx(args)
    s = live.summary(cfg, hw, ttl=0)
    print(col("b", f"HPC AI Advisor {__version__}") + f"  | scheduler mode: {cfg['scheduler']['mode']}  | {hw.nodes} node(s) x {hw.cores_per_node or hw.physical_cores} core(s)")
    slurm = "ON" if s["controller_up"] else ("OFF" if s["mode"] == "slurm" else "not used")
    print(f"SLURM: {col('ok' if s['controller_up'] else 'warn', slurm)}   nodes connected: "
          f"{col('ok' if s['all_connected'] else 'warn', str(s['nodes_connected']) + '/' + str(s['nodes_total']))}   {col('dim', s['message'])}")
    if s["mode"] == "slurm" and s["controller_up"]:
        for n in live.cluster_status(cfg, hw)["nodes"]:
            tag = col("ok", "CONNECTED    ") if n["connected"] else col("bad", "NOT CONNECTED")
            print(f"  {n['name']:<14s} {tag} state={n['state']:<9s} cpus {n['cpus_alloc']}/{n['cpus']}  mem {n['mem_alloc_gb']}/{n['memory_gb']} GB"
                  + (f"  jobs={','.join(n['jobs'])}" if n["jobs"] else ""))
    jobs = db.list_jobs(500)
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j["state"]] = counts.get(j["state"], 0) + 1
    print(f"jobs: {len(jobs)} total  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    act = load_active(cfg.path("models_dir"))
    print(f"models: runtime={act.get('runtime') or 'none (fallback formula)'}  risk={act.get('risk') or 'none (heuristic)'}")
    return 0


def cmd_versions(args) -> int:
    from . import versions as V
    cfg, hw, _ = _ctx(args)
    root = Path(__file__).resolve().parents[2]
    out: dict = {"local": V.local_versions(), "python_packages": V.python_packages(), "requirement_mismatches": V.requirement_mismatches(root / "requirements.txt")}
    if args.cluster:
        from .slurm import SlurmError
        try:
            per = V.cluster_versions(cfg, hw.nodes)
            out["cluster"] = {"per_node": per, "comparison": V.compare(per)}
        except SlurmError as exc:
            out["cluster_error"] = str(exc)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    print(col("b", "This machine"))
    for k, v in out["local"].items():
        print(f"  {k:<9s} {v}")
    print(col("b", "Python packages (installed vs pinned in requirements.txt)"))
    for k, v in out["python_packages"].items():
        print(f"  {k:<14s} {v}")
    for m in out["requirement_mismatches"]:
        print("  " + col("bad", f"MISMATCH {m['package']}: installed {m['installed']} but requirements.txt pins {m['pinned']}  -> pip install -r requirements.txt"))
    bad = bool(out["requirement_mismatches"])
    if "cluster" in out:
        print(col("b", "Cluster nodes (must all be identical)"))
        for tool, e in out["cluster"]["comparison"].items():
            print(f"  {tool:<9s} {col('ok', 'SAME     ') if e['consistent'] else col('bad', 'DIFFERENT')} " + ("" if e["consistent"] else "  ".join(f"{n}={v}" for n, v in e["values"].items())))
            bad |= not e["consistent"]
        if bad:
            print(col("warn", "Fix: run  bash scripts/cluster/sync_versions.sh  on the master (installs the same package versions on every node)."))
    elif "cluster_error" in out:
        print(col("warn", f"cluster check skipped: {out['cluster_error']}"))
    return 1 if bad else 0


def cmd_doctor(args) -> int:
    from . import live
    from . import versions as V
    from .scheduler import SlurmScheduler
    cfg, hw, db = _ctx(args)
    results: list[tuple[str, str, str, str]] = []

    def add(level: str, name: str, detail: str, fix: str = "") -> None:
        results.append((level, name, detail, fix))

    add("ok" if sys.version_info >= (3, 10) else "bad", "Python >= 3.10", sys.version.split()[0], "install python3.10+")
    root = Path(__file__).resolve().parents[2]
    mm = V.requirement_mismatches(root / "requirements.txt")
    add("ok" if not mm else "warn", "Python packages match requirements.txt", "all pinned versions installed" if not mm else ", ".join(f"{m['package']} {m['installed']}!={m['pinned']}" for m in mm), "pip install -r requirements.txt")
    for tool, fix in (("gcc", "sudo apt install build-essential"), ("mpirun", "sudo apt install openmpi-bin libopenmpi-dev"), ("make", "sudo apt install make")):
        add("ok" if shutil.which(tool) else "bad", f"{tool} installed", shutil.which(tool) or "not found", fix)
    bdir = cfg.path("bin_dir")
    bins = [p for p in bdir.glob("*") if p.is_file()] if bdir.exists() else []
    add("ok" if bins else "bad", "benchmark programs built", f"{len(bins)} binaries in {bdir}", "make build")
    try:
        add("ok" if db.integrity_check() == "ok" else "bad", "database integrity", f"schema v{db.schema_version()}", "make init-db / restore a backup")
    except sqlite3.Error as exc:
        add("bad", "database integrity", str(exc), "make init-db")
    from .models import load_active
    act = load_active(cfg.path("models_dir"))
    add("ok" if act.get("runtime") else "warn", "trained runtime model", act.get("runtime") or "none - labelled fallback is used", "make dataset && make train")
    add("ok" if act.get("risk") else "warn", "trained risk model", act.get("risk") or "none - heuristic rules are used", "make train")
    mode = cfg["scheduler"]["mode"]
    add("ok" if mode in ("slurm", "local") else "warn", "scheduler mode", mode, 'set [scheduler] mode = "slurm" in config/config.toml for the cluster')
    add("ok" if shutil.which("sbatch") else ("bad" if mode == "slurm" else "warn"), "SLURM installed", shutil.which("sbatch") or "sbatch not found", "sudo apt install slurm-wlm munge")
    if mode == "slurm" and SlurmScheduler.available():
        s = live.summary(cfg, hw, ttl=0)
        add("ok" if s["controller_up"] else "bad", "SLURM controller (master) reachable", s["message"] or "UP", "sudo systemctl restart munge slurmctld  (on the master)")
        if s["controller_up"]:
            add("ok" if s["all_connected"] else "bad", "all worker nodes connected", f"{s['nodes_connected']}/{s['nodes_total']} connected" + ("" if s["all_connected"] else ": " + ", ".join(s["disconnected"])),
                "on the node: sudo systemctl restart munge slurmd ; then sudo scontrol update nodename=<node> state=resume")
            if args.cluster:
                from .slurm import SlurmError
                try:
                    cmp_ = V.compare(V.cluster_versions(cfg, s["nodes_total"]))
                    diff = [k for k, e in cmp_.items() if not e["consistent"]]
                    add("ok" if not diff else "bad", "same software versions on every node", "identical" if not diff else "different: " + ", ".join(diff), "bash scripts/cluster/sync_versions.sh")
                except SlurmError as exc:
                    add("warn", "same software versions on every node", f"could not check: {exc}", "")
    total, _, free = shutil.disk_usage(cfg.root)
    add("ok" if free > 1 << 30 else "warn", "free disk space", f"{free / 1e9:.1f} GB free of {total / 1e9:.0f} GB", "free some space")
    if args.json:
        print(json.dumps([{"level": a, "check": b, "detail": c, "fix": d} for a, b, c, d in results], indent=2))
    else:
        for level, name, detail, fix in results:
            mark = {"ok": col("ok", "[ OK ]"), "warn": col("warn", "[WARN]"), "bad": col("bad", "[FAIL]")}[level]
            print(f"{mark} {name}: {detail}")
            if level != "ok" and fix:
                print(col("dim", f"        fix: {fix}"))
        n_bad, n_warn = sum(r[0] == "bad" for r in results), sum(r[0] == "warn" for r in results)
        print(f"\n{col('ok' if not n_bad else 'bad', 'doctor: ' + ('everything works' if not n_bad and not n_warn else f'{n_bad} problem(s), {n_warn} warning(s)'))}")
    return 1 if any(r[0] == "bad" for r in results) else 0


TERMINAL = {"COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "SUBMIT_FAILED"}


def _watch(js, db, job_id: int, interval: float, timeout: float) -> int:
    t0, last = time.monotonic(), None
    while True:
        job = js.refresh(job_id)
        sig = (job["state"], job.get("node_list"), job.get("pending_reason"))
        if sig != last:
            extra = f" on {job['node_list']}" if job.get("node_list") else ""
            why = f" ({job['pending_reason']})" if job.get("pending_reason") and job["state"] == "PENDING" else ""
            print(f"  [{time.strftime('%H:%M:%S')}] job {job_id}: {col('info', job['state'])}{extra}{why}")
            last = sig
        if job["state"] in TERMINAL:
            break
        if time.monotonic() - t0 > timeout:
            print(col("warn", f"  still running - stopped watching (the job continues). Resume with: hpcadv watch {job_id}"))
            return 2
        time.sleep(interval)
    res = db.get_result(job_id)
    pred = db.get_prediction(job["prediction_id"]) if job.get("prediction_id") else None
    if res and res.get("actual_runtime_sec") is not None and pred:
        pe = res.get("pct_error")
        print(col("b", f"  predicted {pred['predicted_runtime_sec']:.3f} s   actual {res['actual_runtime_sec']:.3f} s   error " + (f"{pe:.1f} %" if pe is not None else "n/a")))
    else:
        print(col("bad", f"  job ended as {job['state']}"))
    return 0 if job["state"] == "COMPLETED" else 1


def cmd_watch(args) -> int:
    from .jobs import JobService
    from .predict import Predictor
    cfg, hw, db = _ctx(args)
    return _watch(JobService(cfg, hw, db, Predictor(cfg, hw)), db, args.job_id, args.interval, args.timeout)


def _ask(prompt: str, default: str, yes: bool) -> str:
    if yes:
        return default
    return input(f"{prompt} [{default}]: ").strip() or default


def cmd_wizard(args) -> int:
    """Predict first, then run, then see the actual result - all in the terminal."""
    from .jobs import JobService
    from .predict import Predictor
    from .recommend import recommend
    from .validation import ValidationError, Workload, validate_workload
    cfg, hw, db = _ctx(args)
    yes = args.yes
    print(col("b", "HPC AI Advisor wizard") + col("dim", "  (press Enter to accept the value in brackets)"))
    app = _ask("Application (matmul_seq / matmul_omp / matmul_mpi)", args.app, yes)
    size = _ask("Matrix size n", str(args.size), yes)
    cores = _ask("CPU cores (threads or MPI ranks)", str(args.cores), yes)
    default_mem = args.memory if args.memory is not None else round(min(1.0, hw.max_node_memory_gb * 0.5), 3)
    mem = _ask("Memory per node in GB", str(default_mem), yes)
    try:
        wl, warns = validate_workload({"application": app, "input_size": size, "cpu_cores": cores, "memory_gb": mem}, cfg, hw)
    except ValidationError as exc:
        print(col("bad", "Invalid input: " + "; ".join(exc.messages)))
        return 2
    pred = Predictor(cfg, hw)
    p = pred.predict(wl)
    print(col("b", "\n1) PREDICTION (before running)"))
    print(f"   runtime  {p['runtime_sec']:.3f} s (upper ~{p['runtime_upper_sec']:.3f} s)   source: {p['source']}")
    print(f"   risk     {p['risk_level']} ({p['risk_prob']:.2f}, {p['risk_source']})")
    for w in warns + p["warnings"]:
        print(col("warn", "   ! " + w))
    rec = recommend(pred, wl.application, wl.input_size, cfg, hw)
    print(col("b", "\n2) RECOMMENDATION"))
    print("   " + rec["explanation"])
    if not rec["valid"]:
        print(col("bad", "   no valid configuration - nothing to run"))
        return 1
    b = rec["best"]
    if _ask("\nRun the recommended configuration now? (y/n)", "y", yes).lower() not in ("y", "yes"):
        print("Not submitted.")
        return 0
    fields = {**wl.as_dict(), "application": b["application"], "cpu_cores": b["cores"], "threads": b["threads"], "mpi_processes": b["mpi_processes"],
              "memory_gb": b["memory_gb"], "time_limit_sec": b["time_limit_sec"]}
    if "nodes" in b and "nodes" in Workload.__dataclass_fields__:
        fields["nodes"] = b["nodes"]
    js = JobService(cfg, hw, db, pred)
    out = js.submit(Workload(**fields))
    print(col("b", f"\n3) RUN  job #{out['job_id']} submitted in '{out['mode']}' mode") + col("dim", f"  (script: {out['script_path']})"))
    if out["mode"] == "mock":
        print(col("warn", "   MOCK mode: the job is SIMULATED (nothing runs); the 'actual' value below is not a measurement. Use --scheduler slurm or local for real runs."))
    print(col("b", "4) ACTUAL vs PREDICTED"))
    return _watch(js, db, out["job_id"], args.interval, args.timeout)


def register(sub) -> None:
    sub.add_parser("status", help="cluster, SLURM, jobs and models at a glance").set_defaults(fn=cmd_status)
    p = sub.add_parser("doctor", help="check everything and explain how to fix problems")
    p.add_argument("--cluster", action="store_true", help="also compare software versions on every node (needs SLURM)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("versions", help="show installed versions; --cluster compares all nodes")
    p.add_argument("--cluster", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_versions)
    p = sub.add_parser("wizard", help="guided terminal flow: predict -> recommend -> run -> actual vs predicted")
    p.add_argument("--app", default="matmul_omp")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--cores", type=int, default=1)
    p.add_argument("--memory", type=float, default=None, help="GB per node (default: half of a node, at most 1 GB)")
    p.add_argument("--yes", action="store_true", help="accept all defaults (non-interactive)")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.set_defaults(fn=cmd_wizard)
    p = sub.add_parser("watch", help="follow a job until it ends and show actual vs predicted")
    p.add_argument("job_id", type=int)
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.set_defaults(fn=cmd_watch)
