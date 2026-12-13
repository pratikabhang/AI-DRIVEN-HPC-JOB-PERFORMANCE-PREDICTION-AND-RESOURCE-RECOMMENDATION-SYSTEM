"""`hpcadv app ...` and `hpcadv history-*` commands (any-application advisor)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from ..config import detect_hardware, load_config
from ..validation import ValidationError
from .history import FORMAT, analyse, parse_sacct
from .modeling import ModelError
from .service import GenericService


def _svc(args, sync: bool = True) -> GenericService:
    cfg = load_config(args.config)
    return GenericService(cfg, detect_hardware(cfg), sync=sync)


def _kv(items: list[str]) -> dict:
    out = {}
    for it in items:
        if "=" not in it:
            raise ValidationError([f"'{it}': give inputs as name=value"])
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _guard(fn):
    def run(args):
        try:
            return fn(args) or 0
        except (ValidationError, ModelError, KeyError) as exc:
            msg = "; ".join(exc.messages) if isinstance(exc, ValidationError) else (f"unknown application {exc}" if isinstance(exc, KeyError) else str(exc))
            print(f"error: {msg}", file=sys.stderr)
            return 2
    return run


@_guard
def cmd_add(args):
    svc = _svc(args)
    for f in args.files:
        spec = svc.register(json.loads(Path(f).read_text()))
        print(f"registered {spec.name} ({spec.parallelism}, {len(spec.params)} input(s)) from {f}")


@_guard
def cmd_list(args):
    svc = _svc(args)
    print(f"{'application':18s} {'kind':8s} {'runs ok':>8s}  model")
    for sp in svc.registry.all():
        ov = svc.overview(sp.name)
        m = ov["model"]
        desc = (f"v{m['version']} {m['algo']}: median error {m['metrics']['runtime']['cv_mdape']:.1f}%, mean {m['metrics']['runtime']['cv_mape']:.1f}% "
                f"(n={m['n_rows']})" if m else "not profiled")
        print(f"{sp.name:18s} {sp.parallelism:8s} {ov['counts'].get('SUCCESS', 0):8d}  {desc}")


@_guard
def cmd_show(args):
    svc = _svc(args)
    spec = svc.spec(args.name)
    print(json.dumps(spec.as_dict(), indent=2))
    ov = svc.overview(args.name)
    print("runs:", ov["counts"])
    if ov["model"]:
        print(json.dumps(ov["model"]["metrics"]["runtime"], indent=2))


@_guard
def cmd_remove(args):
    _svc(args).registry.remove(args.name)
    print("removed (stored runs and models are kept)")


@_guard
def cmd_profile(args):
    svc = _svc(args, sync=False)
    cid = svc.profile(args.name, target_mape=args.target, max_runs=args.max_runs, max_minutes=args.max_minutes)
    seen = ""
    while svc.campaign_running(args.name):
        c = svc.store.campaign(cid)
        if c["log"] != seen:
            print(c["log"][len(seen):].rstrip() if c["log"].startswith(seen) else c["log"].splitlines()[-1], flush=True)
            seen = c["log"]
        time.sleep(1.0)
    c = svc.store.campaign(cid)
    print(c["log"][len(seen):].rstrip() if c["log"].startswith(seen) else "")
    print("RESULT:", c["message"])
    return 0 if c["state"] == "done" else 1


@_guard
def cmd_train(args):
    r = _svc(args).train(args.name, "always" if args.force else "auto")
    m = r["runtime"]
    print(f"model v{r['version']} {m['algo']} ({'promoted' if r['promoted'] else 'NOT promoted'}: {r['note']}); "
          f"cv median {m['cv_mdape']:.1f}% mean {m['cv_mape']:.1f}%" + (f", extrapolation {m['extrap_mape']:.1f}%" if m.get('extrap_mape') is not None else ""))


@_guard
def cmd_recommend(args):
    svc = _svc(args)
    res = svc.advise(args.name, _kv(args.input), args.goal, args.deadline, args.risk)
    print(res["explanation"])
    for w in res["warnings"]:
        print("WARNING:", w)
    if args.all:
        for c in res["candidates"]:
            print(f"  ranks={c['ranks']:3d} thr={c['threads']:3d} nodes={c['nodes']} mem={c['mem_per_node_gb']:g}GB t={c['runtime']:.4g}s "
                  f"[{c['lower']:.3g},{c['upper']:.3g}] risk={c['risk']:.1%} eff={c['efficiency']:.0%} co2e={c['carbon_g']:.3g}g "
                  + ("EXCLUDED: " + "; ".join(c["excluded"]) if c["excluded"] else "valid"))
    g = res.get("green")
    if g:
        print(f"carbon: {g['best']['carbon_g']:.3g} g CO2e; {g['saving_vs_fastest_pct']:.0f}% less than the fastest valid configuration, "
              f"{g['extra_vs_greenest_pct']:.0f}% above the greenest ({g['greenest']['workers']} core(s))")
    return 0 if res["valid"] else 1


@_guard
def cmd_run(args):
    svc = _svc(args)
    vals = _kv(args.input)
    if args.ranks and args.threads:
        r, t = args.ranks, args.threads
    else:
        best = svc.advise(args.name, vals, args.goal)["best"]
        if not best:
            print("error: no valid configuration", file=sys.stderr)
            return 1
        r, t = best["ranks"], best["threads"]
    job = svc.submit(args.name, vals, r, t)
    print(f"job {job['id']} submitted ({job['mode']}), {r} rank(s) x {t} thread(s)")
    while not job["finished"]:
        time.sleep(2)
        job = svc.refresh(job["id"])
    pr = svc.store.get_prediction(job["prediction_id"]) if job["prediction_id"] else None
    print(f"{job['status']}: actual {job['actual_runtime']}s" + (f", predicted {pr['runtime_pred']:.4g}s, error {job['error_pct']:.1f}%" if pr and job["error_pct"] is not None else ""))


@_guard
def cmd_history_fetch(args):
    from ..slurm import run_cmd
    a = ["sacct", "-a", "-P", f"--starttime={args.since}", f"--format={FORMAT}"]
    r = run_cmd(a, 120)
    if r.returncode != 0:
        print("sacct failed (is slurmdbd running?): " + r.stderr.strip()[:200], file=sys.stderr)
        return 1
    Path(args.out).write_text(r.stdout)
    print(f"wrote {args.out} ({len(r.stdout.splitlines())} lines)")


@_guard
def cmd_history_report(args):
    rep = analyse(parse_sacct(Path(args.file).read_text()), args.min_jobs)
    print(f"{rep['n_jobs']} finished jobs, {rep['core_hours']:.1f} core-hours, idle-core waste {rep['wasted_core_hours']:.1f} h ({rep['waste_pct']:.0f}%)")
    for a in rep["applications"][:args.top]:
        print(f"\n{a['name']}: {a['jobs']} jobs, {a['core_hours']:.1f} core-hours; ok/timeout/oom/failed {a['completed']}/{a['timeouts']}/{a['oom']}/{a['failed']}")
        for s in a["suggestions"]:
            print("   -", s)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))


def add_subcommands(sub):
    app = sub.add_parser("app", help="any-application advisor: register / profile / predict / recommend / run")
    s = app.add_subparsers(dest="app_cmd", required=True)
    p = s.add_parser("add"); p.set_defaults(fn=cmd_add); p.add_argument("files", nargs="+")
    s.add_parser("list").set_defaults(fn=cmd_list)
    p = s.add_parser("show"); p.set_defaults(fn=cmd_show); p.add_argument("name")
    p = s.add_parser("remove"); p.set_defaults(fn=cmd_remove); p.add_argument("name")
    p = s.add_parser("profile", help="run real jobs to learn the application (cost-aware, stops at the target accuracy)")
    p.set_defaults(fn=cmd_profile); p.add_argument("name")
    p.add_argument("--target", type=float, help="target cross-validated error in percent")
    p.add_argument("--max-runs", type=int); p.add_argument("--max-minutes", type=float)
    p = s.add_parser("train"); p.set_defaults(fn=cmd_train); p.add_argument("name"); p.add_argument("--force", action="store_true")
    p = s.add_parser("recommend"); p.set_defaults(fn=cmd_recommend); p.add_argument("name")
    p.add_argument("input", nargs="*", help="inputs as name=value"); p.add_argument("--goal", default="balanced", choices=["balanced", "fastest", "cheapest", "greenest"])
    p.add_argument("--deadline", type=float); p.add_argument("--risk", type=float, help="max failure probability, e.g. 0.05")
    p.add_argument("--all", action="store_true", help="list every candidate")
    p = s.add_parser("run", help="run a real job (recommended resources unless --ranks/--threads given)")
    p.set_defaults(fn=cmd_run); p.add_argument("name"); p.add_argument("input", nargs="*")
    p.add_argument("--ranks", type=int); p.add_argument("--threads", type=int)
    p.add_argument("--goal", default="balanced", choices=["balanced", "fastest", "cheapest", "greenest"])
    p = sub.add_parser("history-fetch", help="export finished jobs from SLURM accounting (sacct)")
    p.set_defaults(fn=cmd_history_fetch); p.add_argument("--since", default="2025-01-01"); p.add_argument("--out", default="sacct.csv")
    p = sub.add_parser("history-report", help="right-sizing report from a sacct export")
    p.set_defaults(fn=cmd_history_report); p.add_argument("file"); p.add_argument("--min-jobs", type=int, default=5)
    p.add_argument("--top", type=int, default=15); p.add_argument("--json")
