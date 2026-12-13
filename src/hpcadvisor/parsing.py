"""Parsers for benchmark output, `sacct -P` output and the /usr/bin/time wrapper."""
from __future__ import annotations

RESULT_FIELDS = ["tag", "application", "input_size", "workers", "runtime_sec", "status", "checksum",
                 "compute_sec"]


def parse_result_line(text: str) -> dict | None:
    """Return the dict for the LAST `RESULT,...` line in text, or None."""
    found = None
    for line in text.splitlines():
        if line.startswith("RESULT,"):
            parts = line.strip().split(",")
            if len(parts) >= 8:
                found = parts
    if not found:
        return None
    try:
        return {"application": found[1], "input_size": int(found[2]), "workers": int(found[3]),
                "runtime_sec": float(found[4]), "program_status": found[5],
                "checksum": float(found[6]), "compute_sec": float(found[7])}
    except ValueError:
        return None


def parse_time_wrapper(text: str) -> dict | None:
    """`/usr/bin/time -f TIMEV,%e,%M` -> wall seconds and peak RSS (KiB -> GiB)."""
    best = None                                  # MPI: one TIMEV line per rank -> maximum over ranks
    for line in text.splitlines():
        if line.startswith("TIMEV,"):
            p = line.strip().split(",")
            try:
                cur = {"elapsed_wall_sec": float(p[1]), "max_rss_gb": float(p[2]) / 1024 / 1024}
            except (IndexError, ValueError):
                continue
            if best is None:
                best = cur
            else:
                best = {"elapsed_wall_sec": max(best["elapsed_wall_sec"], cur["elapsed_wall_sec"]),
                        "max_rss_gb": max(best["max_rss_gb"], cur["max_rss_gb"])}
    return best


def to_seconds(t: str) -> float:
    """sacct time [D-]HH:MM:SS[.mmm] or MM:SS -> seconds."""
    t = (t or "").strip()
    if not t or t in ("INVALID", "UNLIMITED", "Partition_Limit"):
        return 0.0
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    parts = t.split(":")
    secs = 0.0
    for p in parts:
        secs = secs * 60 + float(p)
    if len(parts) == 2:  # MM:SS.mmm form
        pass
    return days * 86400 + secs


def to_gb(v: str) -> float:
    """sacct memory such as '8806400K', '512M', '2G', '1.5Gn' -> GiB."""
    v = (v or "").strip().rstrip("nc")
    if not v:
        return 0.0
    unit = v[-1].upper()
    if unit.isdigit():
        return float(v) / 1024**3
    num = float(v[:-1])
    return num * {"K": 1 / 1024**2, "M": 1 / 1024, "G": 1.0, "T": 1024.0}[unit]


SACCT_FORMAT = "JobID,State,ExitCode,AllocCPUS,Elapsed,CPUTime,TotalCPU,MaxRSS,ReqMem"


def parse_sacct(output: str) -> dict | None:
    """Parse `sacct -j ID -P -n --format=SACCT_FORMAT`. Returns None when there is no data yet."""
    rows = [ln.split("|") for ln in output.strip().splitlines() if ln.strip()]
    rows = [r for r in rows if len(r) >= 9]
    if not rows:
        return None
    job = rows[0]
    state = job[1].split()[0] if job[1] else "UNKNOWN"
    return {
        "state": state,
        "exit_code": job[2],
        "alloc_cpus": int(job[3] or 0),
        "elapsed_sec": to_seconds(job[4]),
        "cpu_time_sec": to_seconds(job[5]),
        "total_cpu_sec": to_seconds(job[6]),
        "max_rss_gb": max((to_gb(r[7]) for r in rows), default=0.0),
    }
