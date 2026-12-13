"""Carbon footprint of the jobs run through the advisor (generic store): per job, and aggregated."""
from __future__ import annotations

from collections import defaultdict

from .accounting import _Acc
from .core import GreenProfile, equivalences, estimate


def _alloc(job: dict) -> tuple[int, float]:
    cores = max(1, int(job.get("ranks") or 1)) * max(1, int(job.get("threads") or 1))
    mem_total = float(job.get("mem_gb") or 0.0) * max(1, int(job.get("nodes") or 1))
    return cores, mem_total


def actual_runtime(job: dict) -> float | None:
    """Runtime that was really consumed: the measured value, or the full time limit for a TIMEOUT job."""
    if job.get("actual_runtime"):
        return float(job["actual_runtime"])
    if job.get("finished") and (job.get("status") == "TIMEOUT" or job.get("state") == "TIMEOUT") and job.get("time_limit_sec"):
        return float(job["time_limit_sec"])
    return None


def job_green(job: dict, pred: dict | None, profile: GreenProfile) -> dict:
    """{'predicted': {...}|None, 'actual': {...}|None, 'error_pct': float|None} for one advisor job."""
    cores, mem = _alloc(job)
    out: dict = {"predicted": None, "actual": None, "error_pct": None, "cores": cores, "memory_gb": mem}
    if pred and pred.get("runtime_pred"):
        f = estimate(pred["runtime_pred"], cores, mem, profile)
        lo = estimate(pred.get("runtime_lower") or pred["runtime_pred"], cores, mem, profile)
        hi = estimate(pred.get("runtime_upper") or pred["runtime_pred"], cores, mem, profile)
        out["predicted"] = {"energy_kwh": f.energy_kwh, "carbon_g": f.carbon_g, "carbon_lower_g": lo.carbon_g,
                            "carbon_upper_g": hi.carbon_g}
    rt = actual_runtime(job) if job.get("finished") else None
    if rt:
        a = estimate(rt, cores, mem, profile)
        out["actual"] = {"energy_kwh": a.energy_kwh, "carbon_g": a.carbon_g, "equivalents": equivalences(a.carbon_g, profile)}
        if out["predicted"] and a.carbon_g > 0 and job.get("status") == "SUCCESS":
            out["error_pct"] = 100.0 * abs(out["predicted"]["carbon_g"] - a.carbon_g) / a.carbon_g
    return out


def summarize(jobs: list[dict], profile: GreenProfile) -> dict:
    """Totals per application and per submission day for finished advisor jobs (failed ones included)."""
    tot = _Acc()
    by_app: dict[str, _Acc] = defaultdict(_Acc)
    by_day: dict[str, _Acc] = defaultdict(_Acc)
    unknown = 0
    for j in jobs:
        if not j.get("finished"):
            continue
        rt = actual_runtime(j)
        if not rt:
            unknown += 1
            continue
        cores, mem = _alloc(j)
        fp = estimate(rt, cores, mem, profile)
        failed = j.get("status") != "SUCCESS"
        tot.add(fp, cores, failed)
        by_app[j.get("app", "?")].add(fp, cores, failed)
        by_day[str(j.get("ts", ""))[:10]].add(fp, cores, failed)
    notes = []
    if unknown:
        notes.append(f"{unknown} finished job(s) have no measured runtime (e.g. out-of-memory) and are not counted.")
    return {"profile": profile.as_dict(), "totals": tot.row("total"), "equivalents": equivalences(tot.g, profile),
            "failed_share_pct": (100.0 * tot.failed_g / tot.g) if tot.g else 0.0,
            "by_application": sorted((a.row(k) for k, a in by_app.items()), key=lambda r: -r["carbon_g"]),
            "by_day": [a.row(d) for d, a in sorted(by_day.items()) if d], "notes": notes}
