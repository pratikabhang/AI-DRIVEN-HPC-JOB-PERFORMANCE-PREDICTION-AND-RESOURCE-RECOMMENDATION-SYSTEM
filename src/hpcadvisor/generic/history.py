"""Analyse SLURM accounting history (sacct) of ANY applications: runtime / memory statistics per job name,
right-sizing recommendations and wasted core-hours. Works on the output of
    sacct -a -P --starttime=YYYY-MM-DD --format=JobID,JobName,User,Partition,AllocCPUS,ReqMem,NNodes,Elapsed,Timelimit,State,MaxRSS,TotalCPU
(needs slurmdbd on the cluster) or on any CSV with the same column names ('|' separated)."""
from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict

import numpy as np

FORMAT = "JobID,JobName,User,Partition,AllocCPUS,ReqMem,NNodes,Elapsed,Timelimit,State,MaxRSS,TotalCPU"
GREEN_FORMAT = FORMAT + ",Start"        # superset: `Start` enables the per-day carbon aggregation (green/accounting.py)
FINAL = {"COMPLETED", "TIMEOUT", "OUT_OF_MEMORY", "FAILED", "NODE_FAIL", "CANCELLED"}


def to_sec(s: str) -> float | None:
    """[D-]HH:MM:SS[.fff] | MM:SS.fff | seconds"""
    s = (s or "").strip()
    if not s or s in ("UNLIMITED", "Partition_Limit", "INVALID"):
        return None
    d = 0
    if "-" in s:
        ds, s = s.split("-", 1)
        d = int(ds)
    parts = s.split(":")
    try:
        v = [float(x) for x in parts]
    except ValueError:
        return None
    if len(v) == 3:
        return d * 86400 + v[0] * 3600 + v[1] * 60 + v[2]
    if len(v) == 2:
        return d * 86400 + v[0] * 60 + v[1]
    return d * 86400 + v[0]


def mem_gb(s: str, cpus: int = 1, nodes: int = 1) -> float | None:
    """'4000Mn' (per node) | '2Gc' (per core) | '123456K' | '1.5G' -> GB per node."""
    m = re.match(r"^\s*([0-9.]+)\s*([KMGT]?)([nc]?)\s*$", s or "")
    if not m:
        return None
    v = float(m.group(1)) * {"": 1 / 1024 ** 2, "K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1.0, "T": 1024.0}[m.group(2)]
    if m.group(3) == "c":
        v *= max(1, cpus) / max(1, nodes)
    return v


def parse_sacct(text: str) -> list[dict]:
    """Merge job rows with their steps (MaxRSS lives on the steps) -> one dict per job."""
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return []
    first = lines[0].split("|")
    header = first if "JobID" in first else FORMAT.split(",")
    if "JobID" not in first:
        pass
    else:
        lines = lines[1:]
    jobs: dict[str, dict] = {}
    rss: dict[str, float] = defaultdict(float)
    for row in csv.reader(io.StringIO("\n".join(lines)), delimiter="|"):
        if len(row) < len(header):
            continue
        d = dict(zip(header, row))
        jid = d["JobID"]
        base = jid.split(".")[0].split("_")[0] if "." in jid else jid
        if "." in jid:
            r = mem_gb(d.get("MaxRSS", ""))
            if r:
                rss[base] = max(rss[base], r)
            continue
        cpus = int(float(d.get("AllocCPUS") or 1) or 1)
        nodes = int(float(d.get("NNodes") or 1) or 1)
        el, tl, tc = to_sec(d.get("Elapsed")), to_sec(d.get("Timelimit")), to_sec(d.get("TotalCPU"))
        m_day = re.match(r"^(\d{4}-\d{2}-\d{2})", (d.get("Start", "") or "").strip())
        jobs[jid] = {"id": jid, "name": d.get("JobName", ""), "user": d.get("User", ""), "partition": d.get("Partition", ""),
                     "start_day": m_day.group(1) if m_day else None,
                     "cpus": cpus, "nodes": nodes, "req_mem_gb": mem_gb(d.get("ReqMem", ""), cpus, nodes),
                     "elapsed": el, "timelimit": tl, "state": (d.get("State", "") or "").split()[0],
                     "total_cpu": tc, "max_rss_gb": mem_gb(d.get("MaxRSS", "")) if d.get("MaxRSS") else None}
    for jid, j in jobs.items():
        if rss.get(jid):
            j["max_rss_gb"] = max(j["max_rss_gb"] or 0, rss[jid])
    return list(jobs.values())


def family(name: str) -> str:
    """Group job names that differ only by a trailing counter: sim_001, sim_002 -> sim"""
    return re.sub(r"[-_.]?[0-9]+$", "", name) or name


def _q(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def analyse(jobs: list[dict], min_jobs: int = 5) -> dict:
    fin = [j for j in jobs if j["state"] in FINAL and j["elapsed"] is not None]
    groups: dict[str, list[dict]] = defaultdict(list)
    for j in fin:
        groups[family(j["name"])].append(j)
    out, tot_core_h, waste_core_h = [], 0.0, 0.0
    for name, js in groups.items():
        ok = [j for j in js if j["state"] == "COMPLETED"]
        el = [j["elapsed"] for j in ok]
        ch = sum(j["cpus"] * j["elapsed"] for j in js) / 3600
        eff = [j["total_cpu"] / (j["elapsed"] * j["cpus"]) for j in ok if j["total_cpu"] and j["elapsed"] and j["cpus"]]
        rss = [j["max_rss_gb"] for j in ok if j["max_rss_gb"]]
        req = [j["req_mem_gb"] for j in ok if j["req_mem_gb"]]
        used_t = [j["elapsed"] / j["timelimit"] for j in ok if j["timelimit"]]
        rec = {"name": name, "jobs": len(js), "completed": len(ok), "timeouts": sum(j["state"] == "TIMEOUT" for j in js),
               "oom": sum(j["state"] == "OUT_OF_MEMORY" for j in js), "failed": sum(j["state"] in ("FAILED", "NODE_FAIL") for j in js),
               "cpus_median": float(np.median([j["cpus"] for j in js])), "elapsed_median": _q(el, 50), "elapsed_p95": _q(el, 95),
               "elapsed_max": max(el) if el else None, "core_hours": ch, "cpu_eff_median": float(np.median(eff)) if eff else None,
               "rss_p95_gb": _q(rss, 95), "req_mem_median_gb": float(np.median(req)) if req else None,
               "time_used_median": float(np.median(used_t)) if used_t else None, "suggestions": []}
        tot_core_h += ch
        if rec["cpu_eff_median"] is not None:
            waste_core_h += sum(j["cpus"] * j["elapsed"] * max(0.0, 1 - e) for j, e in zip(
                [j for j in ok if j["total_cpu"] and j["elapsed"] and j["cpus"]], eff)) / 3600
        if len(ok) >= min_jobs:
            s = rec["suggestions"]
            if rec["timeouts"]:
                s.append(f"{rec['timeouts']} job(s) hit the time limit: request at least {_fmt_dur(rec['elapsed_p95'] * 1.5)} "
                         f"(p95 runtime {_fmt_dur(rec['elapsed_p95'])}).")
            elif rec["time_used_median"] is not None and rec["time_used_median"] < 0.4:
                new = math.ceil(rec["elapsed_p95"] * 1.3 / 60) * 60
                s.append(f"Time limit is oversized: median job uses {rec['time_used_median']:.0%} of it. {_fmt_dur(new)} would cover "
                         f"the p95 runtime plus 30% (shorter limits backfill sooner).")
            if rec["oom"]:
                s.append(f"{rec['oom']} job(s) ran out of memory: raise the memory request (p95 peak RSS "
                         f"{rec['rss_p95_gb']:.2f} GB)." if rec["rss_p95_gb"] else f"{rec['oom']} job(s) ran out of memory.")
            elif rec["rss_p95_gb"] and rec["req_mem_median_gb"] and rec["rss_p95_gb"] < 0.4 * rec["req_mem_median_gb"]:
                s.append(f"Memory is oversized: p95 peak {rec['rss_p95_gb']:.2f} GB of {rec['req_mem_median_gb']:.1f} GB requested; "
                         f"{max(0.25, rec['rss_p95_gb'] * 1.3):.2f} GB per node would be enough.")
            if rec["cpu_eff_median"] is not None and rec["cpu_eff_median"] < 0.5 and rec["cpus_median"] > 1:
                s.append(f"Low CPU efficiency ({rec['cpu_eff_median']:.0%}) on {rec['cpus_median']:.0f} cores: check scaling; "
                         f"roughly {max(1, math.ceil(rec['cpus_median'] * rec['cpu_eff_median'] * 1.25))} cores may give similar speed.")
        elif len(js) > 0:
            rec["suggestions"].append(f"only {len(ok)} completed job(s): at least {min_jobs} are needed for suggestions.")
        out.append(rec)
    out.sort(key=lambda r: -r["core_hours"])
    states = defaultdict(int)
    for j in fin:
        states[j["state"]] += 1
    return {"n_jobs": len(fin), "states": dict(states), "core_hours": tot_core_h, "wasted_core_hours": waste_core_h,
            "waste_pct": 100 * waste_core_h / tot_core_h if tot_core_h else 0.0, "applications": out}


def _fmt_dur(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"
