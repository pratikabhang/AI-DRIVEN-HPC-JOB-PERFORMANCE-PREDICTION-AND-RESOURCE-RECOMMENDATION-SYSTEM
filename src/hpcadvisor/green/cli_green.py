"""`hpcadv green ...` commands: profile, estimate, advisor-job footprint, sacct export and carbon report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ..config import _cpu_model, detect_hardware, load_config
from ..validation import ValidationError
from .accounting import carbon_report, report_csv
from .core import GreenConfigError, GreenProfile, equivalences, estimate, fmt_carbon, fmt_energy


def _guard(fn):
    def run(args):
        try:
            return fn(args) or 0
        except (GreenConfigError, ValidationError, OSError) as exc:
            msg = "; ".join(exc.messages) if isinstance(exc, ValidationError) else str(exc)
            print(f"error: {msg}", file=sys.stderr)
            return 2
    return run


@_guard
def cmd_info(args):
    cfg = load_config(args.config)
    hw = detect_hardware(cfg)
    p = GreenProfile.from_config(cfg, hw.partition)
    print(f"profile            : {p.name} (location: {p.location})")
    print(f"detected CPU       : {_cpu_model()}   <- look up its TDP and divide by its cores to set tdp_per_core_w")
    print(f"TDP per core       : {p.tdp_per_core_w} W" + ("   (Green Algorithms default for an unknown CPU)" if p.tdp_per_core_w == 12.0 else ""))
    print(f"memory power       : {p.mem_power_w_per_gb} W/GB")
    print(f"PUE                : {p.pue}")
    print(f"carbon intensity   : {p.carbon_intensity_g_per_kwh} g CO2e/kWh" +
          ("   <- PLACEHOLDER, set your own value" if p.carbon_intensity_g_per_kwh == 700.0 else ""))
    print(f"core usage         : {p.cpu_usage}")
    parts = (cfg.data.get("green", {}) or {}).get("partitions", {}) or {}
    if parts:
        print("partition profiles :", ", ".join(sorted(parts)))


@_guard
def cmd_estimate(args):
    cfg = load_config(args.config)
    p = GreenProfile.from_config(cfg, args.partition or "")
    f = estimate(args.runtime, args.cores, args.mem, p, args.usage)
    eq = equivalences(f.carbon_g, p)
    print(f"energy {fmt_energy(f.energy_kwh)} (cores {fmt_energy(f.cores_kwh)}, memory {fmt_energy(f.memory_kwh)}); "
          f"carbon {fmt_carbon(f.carbon_g)} CO2e = {eq['car_km']:.3g} km by car = {eq['tree_months']:.3g} tree-months = {eq['flight_km']:.3g} km flown")


@_guard
def cmd_jobs(args):
    from ..generic.service import GenericService
    cfg = load_config(args.config)
    svc = GenericService(cfg, detect_hardware(cfg), sync=True)
    s = svc.green_summary()
    t = s["totals"]
    print(f"{t['jobs']} finished advisor job(s): {fmt_energy(t['energy_kwh'])}, {fmt_carbon(t['carbon_g'])} CO2e "
          f"({t['failed_jobs']} failed/timeout job(s) = {fmt_carbon(t['failed_carbon_g'])}, {s['failed_share_pct']:.0f}%)")
    for a in s["by_application"]:
        print(f"  {a['name']:20s} {a['jobs']:4d} job(s)  {fmt_energy(a['energy_kwh']):>10s}  {fmt_carbon(a['carbon_g']):>9s}")
    for n in s["notes"]:
        print("note:", n)


@_guard
def cmd_fetch(args):
    from ..generic.history import GREEN_FORMAT
    from ..slurm import run_cmd
    r = run_cmd(["sacct", "-a", "-P", f"--starttime={args.since}", f"--format={GREEN_FORMAT}"], 120)
    if r.returncode != 0:
        print("sacct failed (is slurmdbd running? see docs/12_GREEN_COMPUTING.md): " + r.stderr.strip()[:200], file=sys.stderr)
        return 1
    Path(args.out).write_text(r.stdout)
    print(f"wrote {args.out} ({len(r.stdout.splitlines())} lines)")


@_guard
def cmd_report(args):
    from ..generic.history import parse_sacct
    cfg = load_config(args.config)
    jobs = parse_sacct(Path(args.file).read_text())
    if not jobs:
        raise ValidationError(["no job rows found: use `hpcadv green fetch` or `sacct -P` output"])
    rep = carbon_report(jobs, cfg)
    t = rep["totals"]
    print(f"{rep['n_jobs']} finished jobs: {fmt_energy(t['energy_kwh'])}, {fmt_carbon(t['carbon_g'])} CO2e "
          f"(= {rep['equivalents']['car_km']:.3g} km by car); failed/not completed: {t['failed_jobs']} job(s), "
          f"{fmt_carbon(t['failed_carbon_g'])} ({rep['failed_share_pct']:.0f}%)")
    for title, key in (("user", "by_user"), ("application", "by_application"), ("partition", "by_partition")):
        print(f"\nper {title}:")
        for r in rep[key][:args.top]:
            print(f"  {r['name']:20s} {r['jobs']:5d} job(s) {r['core_hours']:9.2f} core-h {fmt_energy(r['energy_kwh']):>10s} {fmt_carbon(r['carbon_g']):>9s}")
    for n in rep["notes"]:
        print("note:", n)
    if args.csv:
        Path(args.csv).write_text(report_csv(rep))
        print(f"wrote {args.csv} (one row per user per day)")
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))
        print(f"wrote {args.json}")


def add_green_subcommands(sub):
    g = sub.add_parser("green", help="carbon footprint (Green Algorithms method): info / estimate / jobs / fetch / report")
    s = g.add_subparsers(dest="green_cmd", required=True)
    s.add_parser("info", help="show the hardware / grid profile used for the estimates").set_defaults(fn=cmd_info)
    p = s.add_parser("estimate", help="energy and carbon of one hypothetical job")
    p.set_defaults(fn=cmd_estimate); p.add_argument("--runtime", type=float, required=True, help="seconds")
    p.add_argument("--cores", type=float, required=True); p.add_argument("--mem", type=float, default=0.0, help="GB requested")
    p.add_argument("--usage", type=float, default=1.0, help="core usage factor 0..1"); p.add_argument("--partition")
    s.add_parser("jobs", help="footprint of the jobs run through the advisor").set_defaults(fn=cmd_jobs)
    p = s.add_parser("fetch", help="export finished jobs from SLURM accounting (sacct, needs slurmdbd) incl. start date")
    p.set_defaults(fn=cmd_fetch); p.add_argument("--since", default="2025-01-01"); p.add_argument("--out", default="sacct.csv")
    p = s.add_parser("report", help="carbon report from a sacct export (per user / day / application)")
    p.set_defaults(fn=cmd_report); p.add_argument("file"); p.add_argument("--top", type=int, default=15)
    p.add_argument("--csv", help="write one row per user per day"); p.add_argument("--json")
