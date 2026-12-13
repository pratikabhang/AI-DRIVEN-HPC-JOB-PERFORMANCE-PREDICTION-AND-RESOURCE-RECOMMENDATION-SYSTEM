"""Carbon accounting of SLURM job history (the 'backend' part of the Green Algorithms dashboard).

Input : the job dictionaries produced by generic.history.parse_sacct (one per job, steps already merged).
Output: energy / carbon per user, per day, per application, per partition and per final state. Failed, timed-out
        and cancelled jobs are INCLUDED (they consumed energy) and reported separately, as in the original dashboard.
"""
from __future__ import annotations

import csv
import io
from collections import defaultdict

from ..generic.history import FINAL, family
from .core import GreenProfile, equivalences, estimate

CSV_COLUMNS = ["date", "user", "jobs", "failed_jobs", "core_hours", "energy_kwh", "carbon_g", "failed_carbon_g"]


def job_usage(j: dict, profile: GreenProfile) -> float:
    """Core usage factor of one job: 1.0 (cores fully busy, default) or the measured TotalCPU/(Elapsed x cores)."""
    if profile.cpu_usage == "measured" and j.get("total_cpu") and j.get("elapsed") and j.get("cpus"):
        return min(1.0, max(0.0, j["total_cpu"] / (j["elapsed"] * j["cpus"])))
    return 1.0


def job_footprint(j: dict, profile: GreenProfile):
    """Footprint of one parsed sacct job. ReqMem is per node, so the memory is multiplied by the node count."""
    mem_total = (j.get("req_mem_gb") or 0.0) * max(1, int(j.get("nodes") or 1))
    return estimate(j.get("elapsed") or 0.0, j.get("cpus") or 0, mem_total, profile, job_usage(j, profile))


class _Acc:
    __slots__ = ("jobs", "failed", "core_h", "kwh", "g", "failed_g", "failed_kwh")

    def __init__(self):
        self.jobs = self.failed = 0
        self.core_h = self.kwh = self.g = self.failed_g = self.failed_kwh = 0.0

    def add(self, fp, cpus: int, failed: bool):
        self.jobs += 1
        self.core_h += (cpus or 0) * fp.runtime_sec / 3600.0
        self.kwh += fp.energy_kwh
        self.g += fp.carbon_g
        if failed:
            self.failed += 1
            self.failed_g += fp.carbon_g
            self.failed_kwh += fp.energy_kwh

    def row(self, key: str, **extra) -> dict:
        return {"name": key, "jobs": self.jobs, "failed_jobs": self.failed, "core_hours": self.core_h,
                "energy_kwh": self.kwh, "carbon_g": self.g, "failed_carbon_g": self.failed_g,
                "failed_energy_kwh": self.failed_kwh, **extra}


def carbon_report(jobs: list[dict], cfg, profile: GreenProfile | None = None) -> dict:
    """Aggregate the carbon footprint of finished jobs. A partition with its own [green.partitions.<name>] profile
    uses it; everything else uses the cluster-wide [green] profile (or `profile` when given explicitly)."""
    base = profile or GreenProfile.from_config(cfg)
    cache: dict[str, GreenProfile] = {}

    def prof(part: str) -> GreenProfile:
        if profile is not None:
            return profile
        if part not in cache:
            cache[part] = GreenProfile.from_config(cfg, part)
        return cache[part]

    fin = [j for j in jobs if j.get("state") in FINAL and j.get("elapsed") is not None]
    tot = _Acc()
    by_user, by_app, by_part, by_state = (defaultdict(_Acc) for _ in range(4))
    by_day: dict[str, _Acc] = defaultdict(_Acc)
    by_user_day: dict[tuple, _Acc] = defaultdict(_Acc)
    no_mem = no_day = 0
    for j in fin:
        fp = job_footprint(j, prof(j.get("partition", "")))
        failed = j["state"] != "COMPLETED"
        user = j.get("user") or "(unknown)"
        tot.add(fp, j.get("cpus") or 0, failed)
        by_user[user].add(fp, j.get("cpus") or 0, failed)
        by_app[family(j.get("name", "") or "(unnamed)")].add(fp, j.get("cpus") or 0, failed)
        by_part[j.get("partition") or "(none)"].add(fp, j.get("cpus") or 0, failed)
        by_state[j["state"]].add(fp, j.get("cpus") or 0, failed)
        if not j.get("req_mem_gb"):
            no_mem += 1
        day = j.get("start_day")
        if day:
            by_day[day].add(fp, j.get("cpus") or 0, failed)
            by_user_day[(day, user)].add(fp, j.get("cpus") or 0, failed)
        else:
            no_day += 1

    def rows(d: dict) -> list[dict]:
        return sorted((a.row(k) for k, a in d.items()), key=lambda r: -r["carbon_g"])

    notes = []
    if no_mem:
        notes.append(f"{no_mem} job(s) have no memory request in the data: their memory energy counts as 0.")
    if fin and no_day == len(fin):
        notes.append("no job has a start date (add `Start` to the sacct columns, see `hpcadv green fetch`): the per-day view is empty.")
    elif no_day:
        notes.append(f"{no_day} job(s) have no start date and are missing from the per-day view.")
    if base.cpu_usage == "full":
        notes.append("core usage assumed 100 % (set [green] cpu_usage = \"measured\" to use the measured CPU time).")
    return {
        "profile": base.as_dict(), "n_jobs": len(fin), "n_skipped": len(jobs) - len(fin),
        "totals": tot.row("total"), "equivalents": equivalences(tot.g, base),
        "failed_share_pct": (100.0 * tot.failed_g / tot.g) if tot.g else 0.0,
        "by_user": rows(by_user), "by_application": rows(by_app), "by_partition": rows(by_part),
        "by_state": rows(by_state),
        "by_day": [a.row(d) for d, a in sorted(by_day.items())],
        "by_user_day": [a.row(f"{d}|{u}", date=d, user=u) for (d, u), a in sorted(by_user_day.items())],
        "notes": notes,
    }


def _cell(v: str) -> str:
    """Neutralise spreadsheet formula injection in text cells (user names come from the scheduler)."""
    return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def report_csv(rep: dict) -> str:
    """One row per user per day (the aggregation level of the original dashboard database)."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for r in rep["by_user_day"]:
        w.writerow([r["date"], _cell(str(r["user"])), r["jobs"], r["failed_jobs"], f"{r['core_hours']:.6f}", f"{r['energy_kwh']:.9f}",
                    f"{r['carbon_g']:.6f}", f"{r['failed_carbon_g']:.6f}"])
    return out.getvalue()
