"""Command-line interface:  python -m hpcadvisor.cli <command>   (or `hpcadv <command>` after pip install -e .)"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

from . import __version__
from .config import Config, Hardware, detect_hardware, load_config
from .database import Database


def _ctx(args) -> tuple[Config, Hardware, Database]:
    cfg = load_config(getattr(args, "config", None))
    hw = detect_hardware(cfg)
    db = Database(cfg.path("db"))
    db.init()
    return cfg, hw, db


def cmd_check_env(args) -> int:
    cfg = load_config(args.config)
    hw = detect_hardware(cfg)
    from .scheduler import SlurmScheduler
    tools = {t: shutil.which(t) for t in ("gcc", "mpicc", "mpirun", "sbatch", "squeue", "sacct", "srun", "sqlite3",
                                          "nvidia-smi", "prlimit")}
    bins = {b: (cfg.path("bin_dir") / b).exists() for b in ("matmul_seq", "matmul_omp", "matmul_mpi")}
    print(f"HPC AI Advisor {__version__}  |  Python {platform.python_version()}  |  {platform.platform()}")
    print(f"CPU: {hw.cpu_model} | physical cores {hw.physical_cores} | logical {hw.logical_cpus} | RAM {hw.memory_gb} GB")
    print(f"Advisor limits: max_cores={hw.max_cores} max_memory_gb={hw.max_memory_gb} gpu_available={hw.gpu_available} "
          f"(GPU detected: {hw.gpu_detected})")
    if hw.cluster:
        print(f"CLUSTER: {hw.nodes} compute node(s) [{', '.join(hw.node_names)}] x {hw.cores_per_node} cores, "
              f"{hw.node_memory_gb} GB RAM/node (request limit {hw.max_node_memory_gb} GB/node), partition "
              f"{hw.partition or '(default)'}, placement {hw.placement}")
        for n in hw.notes:
            print(f"  [warn] {n}")
        print("  next: `hpcadv check-cluster` verifies the shared filesystem and multi-node MPI")
    elif cfg["scheduler"]["mode"] == "slurm":
        print("  [warn] scheduler.mode = slurm but no cluster was detected: single-machine limits used. Reason: "
              + (cfg.cluster_error or "unknown"))
    for t, p in tools.items():
        print(f"  [{'ok' if p else '--'}] {t:10s} {p or 'not found'}")
    for b, ok in bins.items():
        print(f"  [{'ok' if ok else '--'}] binary {b}")
    print(f"SLURM usable: {SlurmScheduler.available()} | configured scheduler mode: {cfg['scheduler']['mode']}")
    critical = [not tools["gcc"], not all(bins.values())]
    if any(critical):
        print("MISSING: run `make build` (needs gcc + openmpi) - see docs/INSTALL_UBUNTU.md")
        return 1
    print("environment OK")
    return 0


def cmd_check_cluster(args) -> int:
    from .cluster_check import check_cluster
    cfg = load_config(args.config)
    return check_cluster(cfg, detect_hardware(cfg), quick=args.quick)


def cmd_cluster_info(args) -> int:
    cfg = load_config(args.config)
    hw = detect_hardware(cfg)
    print(json.dumps(hw.as_dict(), indent=2))
    return 0


def cmd_init_db(args) -> int:
    cfg = load_config(args.config)
    db = Database(cfg.path("db"))
    print(f"schema version {db.init()} | integrity: {db.integrity_check()} | {db.path}")
    return 0


def cmd_collect(args) -> int:
    from .collect import collect
    cfg, hw, _ = _ctx(args)
    mode = args.mode or ("slurm" if cfg["scheduler"]["mode"] == "slurm" else "local")
    path, done = collect(args.profile, mode, cfg, hw, allow_oversubscribe=args.allow_oversubscribe,
                         out_path=Path(args.resume) if args.resume else None, resume=bool(args.resume),
                         time_budget_sec=args.time_budget)
    print("finished" if done else f"partial - continue with: hpcadv collect --profile {args.profile} --resume {path}")
    return 0


def cmd_build_dataset(args) -> int:
    from .dataset import build_clean_dataset
    cfg, hw, db = _ctx(args)
    path, rep = build_clean_dataset(cfg, args.include_synthetic)
    print(json.dumps({k: v for k, v in rep.items() if k != "missing_values"}, indent=2))
    import pandas as pd
    n = db.import_runs(pd.read_csv(path))
    print(f"clean dataset -> {path} | {n} new rows imported into the database")
    return 0


def cmd_make_sample(args) -> int:
    from .synthetic import make_synthetic
    cfg = load_config(args.config)
    out = cfg.path("sample_dir") / "sample_runs_SYNTHETIC.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic().to_csv(out, index=False)
    print(f"SYNTHETIC sample (formula-generated, NOT measurements) -> {out}")
    return 0


def cmd_train(args) -> int:
    from .dataset import build_clean_dataset, load_clean
    from .models import InsufficientDataError, next_version, set_active, train_risk, train_runtime
    cfg, hw, db = _ctx(args)
    path, rep = build_clean_dataset(cfg, args.include_synthetic)
    df = load_clean(cfg, args.include_synthetic)
    md = cfg.path("models_dir")
    for kind, fn in (("runtime", train_runtime), ("risk", train_risk)):
        if args.only and args.only != kind:
            continue
        ver = next_version(md, kind)
        try:
            meta = fn(df, cfg, ver, md, rep["sha256"], allow_synthetic=args.include_synthetic)
        except InsufficientDataError as exc:
            print(f"[{kind}] NOT TRAINED: {exc}")
            continue
        best = meta["cv_metrics"][meta["algorithm"]]
        db.register_model(kind, ver, meta["algorithm"], meta["n_usable_total"], rep["sha256"],
                          {"cv": best, "validation": meta["validation_metrics"].get(meta["algorithm"], {})},
                          meta["artifact_path"], "active", "manual training")
        set_active(md, kind, ver)
        print(f"[{kind}] {ver}: selected={meta['algorithm']} baseline={meta['is_baseline']} "
              f"trained {meta['n_train']} / validation {meta['n_validation']} rows -> {meta['artifact_path']}")
    return 0


def cmd_evaluate(args) -> int:
    from .models import load_active
    cfg = load_config(args.config)
    md = cfg.path("models_dir")
    act = load_active(md)
    if not act:
        print("no trained models: run `hpcadv train`")
        return 1
    for kind, ver in act.items():
        if not ver:
            continue
        meta = json.loads((md / f"{kind}_{ver}.json").read_text())
        print(f"\n== {kind} {ver}  algorithm={meta['algorithm']}  trained_on_synthetic={meta['trained_on_synthetic']}")
        for split in ("cv_metrics", "validation_metrics", "extrapolation_metrics"):
            m = meta.get(split) or {}
            if not m:
                continue
            print(f"-- {split}")
            for name, v in m.items():
                if isinstance(v, dict):
                    print(f"   {name:22s} " + "  ".join(f"{k}={x:.4g}" for k, x in v.items() if isinstance(x, (int, float))))
                else:
                    print(f"   {name}: {v}")
    return 0


def cmd_predict(args) -> int:
    from .predict import Predictor
    from .validation import validate_workload
    cfg, hw, _ = _ctx(args)
    wl, warns = validate_workload({"application": args.app, "input_size": args.size, "cpu_cores": args.cores,
                                   "memory_gb": args.memory, "time_limit_sec": args.time_limit}, cfg, hw)
    out = Predictor(cfg, hw).predict(wl)
    print(json.dumps({**out, "validation_warnings": warns}, indent=2))
    return 0


def cmd_recommend(args) -> int:
    from .predict import Predictor
    from .recommend import recommend
    from .slurm import make_jobspec, render_script
    cfg, hw, _ = _ctx(args)
    rec = recommend(Predictor(cfg, hw), args.app, args.size, cfg, hw, args.deadline, args.goal,
                    search_implementations=args.auto_impl)
    print(rec["explanation"])
    for c in rec["candidates"]:
        flag = "*" if c["selected"] else " "
        print(f" {flag} {c['application']:11s} cores={c['cores']:<3d} nodes={c['nodes']:<2d} mem={c['memory_gb']:<6} t={c['runtime_sec']:.3f}s "
              f"risk={c['risk_level']:6s} eff={c['efficiency']} co2e={c['carbon_g']:.3g}g " + ("EXCLUDED: " + "; ".join(c["excluded"]) if c["excluded"] else ""))
    if rec["valid"]:
        b = rec["best"]
        from .validation import Workload
        wl_ = Workload(b["application"], args.size, b["cores"], b["threads"], b["mpi_processes"], b["memory_gb"], 0,
                       b["time_limit_sec"])
        print("\n" + render_script(make_jobspec(wl_, cfg, hw), cfg))
    return 0 if rec["valid"] else 2


def cmd_report(args) -> int:
    from .analysis import generate_all
    from .dataset import load_clean
    cfg, hw, db = _ctx(args)
    out = generate_all(cfg, load_clean(cfg, args.include_synthetic), cfg.path("models_dir"), db)
    print(json.dumps(out, indent=2))
    return 0


def cmd_retrain(args) -> int:
    from .feedback import retrain
    cfg, hw, db = _ctx(args)
    print(json.dumps(retrain(cfg, hw, db, force=args.force, include_synthetic=args.include_synthetic), indent=2, default=str))
    return 0


def cmd_backup(args) -> int:
    from datetime import datetime
    cfg, hw, db = _ctx(args)
    dest = db.path.parent / "backups" / f"hpcadvisor_{datetime.now():%Y%m%d_%H%M%S}.db"
    print(f"backup written: {db.backup(dest)}")
    return 0


def cmd_monitor(args) -> int:
    """Poll unfinished SLURM jobs until they are finished (closes the feedback loop without the dashboard)."""
    import time
    from .jobs import LOCAL_TERMINAL, JobService
    from .predict import Predictor
    cfg, hw, db = _ctx(args)
    js = JobService(cfg, hw, db, Predictor(cfg, hw))
    while True:
        pend = [j for j in db.list_jobs(500) if j["state"] not in LOCAL_TERMINAL and j["execution_mode"] != "local"
                and j["state"] != "SUBMIT_FAILED"]
        for j in pend:
            print(f"job {j['id']}: {js.refresh(j['id'])['state']}")
        if not pend or args.once:
            return 0
        time.sleep(cfg["scheduler"]["poll_interval_sec"])


def cmd_serve(args) -> int:
    from .web.app import create_app
    cfg = load_config(args.config)
    app = create_app(cfg)
    app.run(host=args.host or cfg["web"]["host"], port=args.port or cfg["web"]["port"], debug=False)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hpcadv", description=__doc__)
    ap.add_argument("--config", help="path to config.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-env").set_defaults(fn=cmd_check_env)
    from .generic.cli_app import add_subcommands
    add_subcommands(sub)
    from .green.cli_green import add_green_subcommands
    add_green_subcommands(sub)
    sub.add_parser("init-db").set_defaults(fn=cmd_init_db)
    p = sub.add_parser("check-cluster", help="verify shared filesystem and multi-node jobs on the SLURM cluster")
    p.set_defaults(fn=cmd_check_cluster); p.add_argument("--quick", action="store_true", help="skip the 2-node launcher tests")
    sub.add_parser("cluster-info", help="print the detected cluster topology as JSON").set_defaults(fn=cmd_cluster_info)
    p = sub.add_parser("collect"); p.set_defaults(fn=cmd_collect)
    p.add_argument("--profile", default="quick", choices=["smoke", "quick", "cluster", "cluster_full", "full"])
    p.add_argument("--mode", default=None, choices=["local", "slurm"],
                   help="default: slurm when [scheduler].mode = slurm, else local")
    p.add_argument("--allow-oversubscribe", action="store_true", help="also run workers > physical cores (rows flagged)")
    p.add_argument("--time-budget", type=float, default=None, help="stop cleanly after N seconds (resume later)")
    p.add_argument("--resume", help="continue an interrupted raw CSV")
    for name, fn in (("build-dataset", cmd_build_dataset), ("train", cmd_train), ("report", cmd_report), ("retrain", cmd_retrain)):
        p = sub.add_parser(name); p.set_defaults(fn=fn)
        p.add_argument("--include-synthetic", action="store_true", help="include SYNTHETIC sample rows (demo only)")
        if name == "train":
            p.add_argument("--only", choices=["runtime", "risk"])
        if name == "retrain":
            p.add_argument("--force", action="store_true")
    sub.add_parser("make-sample").set_defaults(fn=cmd_make_sample)
    sub.add_parser("evaluate").set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("predict"); p.set_defaults(fn=cmd_predict)
    p.add_argument("--app", required=True); p.add_argument("--size", type=int, required=True)
    p.add_argument("--cores", type=int, default=1); p.add_argument("--memory", type=float, required=True)
    p.add_argument("--time-limit", type=float, default=None)
    p = sub.add_parser("recommend"); p.set_defaults(fn=cmd_recommend)
    p.add_argument("--app", default="matmul_omp"); p.add_argument("--size", type=int, required=True)
    p.add_argument("--deadline", type=float, default=None)
    p.add_argument("--goal", default="balanced", choices=["balanced", "fastest", "cheapest", "greenest"])
    p.add_argument("--auto-impl", action="store_true", help="compare seq/OpenMP/MPI")
    sub.add_parser("backup-db").set_defaults(fn=cmd_backup)
    p = sub.add_parser("monitor"); p.set_defaults(fn=cmd_monitor); p.add_argument("--once", action="store_true")
    p = sub.add_parser("serve"); p.set_defaults(fn=cmd_serve)
    p.add_argument("--host"); p.add_argument("--port", type=int)
    from .cli_extra import register as _register_extra
    _register_extra(sub)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except Exception as exc:  # friendly one-line errors for the CLI; set HPCADV_DEBUG=1 for a traceback
        import os
        if os.environ.get("HPCADV_DEBUG"):
            raise
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
