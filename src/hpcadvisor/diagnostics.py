"""Plain-language diagnosis of a job: why is it waiting / stuck / failed, and what to do. Pure functions (easy to test)."""
from __future__ import annotations

from datetime import datetime, timezone

REASONS = {
    "Resources": ("Waiting for free CPUs or memory", "Other jobs are using the nodes. The job starts automatically when resources are free - see the Cluster page to find out which nodes are busy."),
    "Priority": ("Waiting behind higher-priority jobs", "Normal on a busy cluster; nothing to fix. Smaller and shorter requests usually start sooner."),
    "Dependency": ("Waiting for another job to finish", "A job this one depends on has not finished yet."),
    "ReqNodeNotAvail": ("A requested node is not available", "A worker node is down, drained or reserved. Open the Cluster page, find the red node and resume it: sudo scontrol update nodename=<node> state=resume (or lower the node count)."),
    "PartitionDown": ("The partition is down", "Run: sudo scontrol update partitionname=<partition> state=up"),
    "PartitionNodeLimit": ("The job asks for more nodes than the partition allows", "Reduce the number of nodes in the request."),
    "PartitionTimeLimit": ("The time limit is above the partition maximum", "Reduce the time limit."),
    "BadConstraints": ("The request cannot be satisfied by this cluster", "Cores, memory or nodes per node are larger than any node offers. Use the advisor's recommendation (it respects per-node limits)."),
    "NodeDown": ("A node is down", "Open the Cluster page and check the red node (slurmd / munge / network)."),
    "JobHeldAdmin": ("The job is held by an administrator", "Release it with: scontrol release <jobid>"),
    "JobHeldUser": ("The job is held by the user", "Release it with: scontrol release <jobid>"),
    "launch failed requeued held": ("The launch failed on the node and the job was held", "Read /var/log/slurm/slurmd.log on the node named in the job, fix it and release the job."),
    "None": ("Scheduled", ""),
}


def explain_reason(reason: str | None) -> tuple[str, str]:
    r = (reason or "").strip().strip("()")
    if not r:
        return ("Waiting in the queue", "")
    for key, val in REASONS.items():
        if r.lower().startswith(key.lower()):
            return val
    return (f"Waiting ({r})", "See `scontrol show job <jobid>` for details.")


def _f(level: str, title: str, detail: str, action: str = "") -> dict:
    return {"level": level, "title": title, "detail": detail, "action": action}


def _age(ts: str | None, now: datetime | None = None) -> float | None:
    if not ts:
        return None
    try:
        t = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return ((now or datetime.now(timezone.utc)) - t).total_seconds()


def diagnose_job(job: dict, pred: dict | None, res: dict | None, cluster: dict | None, now: datetime | None = None) -> list[dict]:
    """Findings for the job page. `cluster` is live.cluster_status() (or None when SLURM is not queried)."""
    out: list[dict] = []
    st = job.get("state", "")
    nodes = (cluster or {}).get("nodes", [])
    up = [n for n in nodes if n.get("connected")]
    need = int(job.get("nodes") or 1)
    kind = (job.get("application") or "").rpartition("_")[2]
    per_node = int(job.get("cpu_cores") or 1) if kind != "mpi" else -(-int(job.get("mpi_processes") or job.get("cpu_cores") or 1) // need)
    if st in ("CREATED", "SUBMITTED", "PENDING"):
        title, advice = explain_reason(job.get("pending_reason"))
        out.append(_f("info" if job.get("pending_reason") in (None, "", "Resources", "Priority", "None") else "warn", title, f"The scheduler reports the job as {st}.", advice))
        if nodes:
            if len(up) < need:
                out.append(_f("bad", "Not enough connected nodes", f"The job needs {need} node(s) but only {len(up)} of {len(nodes)} are connected.", "Reconnect the missing worker nodes (Cluster page shows which) or reduce the node count."))
            biggest = max((n["cpus"] for n in nodes), default=0)
            if per_node > biggest:
                out.append(_f("bad", "The job can never start", f"It needs {per_node} cores per node but the largest node has {biggest}.", "Cancel it and use the advisor recommendation."))
            mem = max((n["memory_gb"] for n in nodes), default=0)
            if job.get("memory_gb") and mem and job["memory_gb"] > mem + 1e-9:
                out.append(_f("bad", "The job can never start", f"It asks {job['memory_gb']} GB per node but the largest node has {mem} GB.", "Cancel it and request less memory."))
            age = _age(job.get("submitted_at"), now)
            if st == "PENDING" and age is not None and age > 180 and all(n.get("state") == "idle" for n in nodes) and len(nodes) >= need:
                out.append(_f("warn", "Pending although every node is idle", f"Waiting {int(age)} s with all nodes idle.", "Check the partition name, the time limit and `scontrol show job <jobid>`; slurmctld log: /var/log/slurm/slurmctld.log."))
    elif st == "RUNNING":
        out.append(_f("info", "Running", f"Executing on: {job.get('node_list') or '(node list not reported yet)'}.", ""))
        upper, age = (pred or {}).get("runtime_upper_sec"), _age(job.get("submitted_at"), now)
        if upper and age is not None and age > max(3 * upper, 60):
            out.append(_f("warn", "Running longer than predicted", f"Predicted {pred['predicted_runtime_sec']:.3g} s (upper {upper:.3g} s) but about {int(age)} s have passed.", "A node may be overloaded or oversubscribed - check the Cluster page. The job stops at its time limit."))
    elif st == "RESULT_PENDING":
        out.append(_f("info", "Finished - waiting for accounting data", "The job left the queue but SLURM has not published its result yet.", "The page retries automatically."))
    elif st == "TIMEOUT":
        out.append(_f("bad", "Stopped: time limit reached", f"The job ran into its limit of {job.get('time_limit_sec')} s.", "Resubmit with the recommended time limit (1.5x the prediction plus a safety margin)."))
    elif st == "OUT_OF_MEMORY":
        out.append(_f("bad", "Stopped: out of memory", f"The job used more than the {job.get('memory_gb')} GB per node it requested.", "Resubmit with at least 1.5x the estimated per-node need (the advisor does this)."))
    elif st in ("FAILED", "SUBMIT_FAILED", "NODE_FAIL"):
        out.append(_f("bad", "The job failed", job.get("error_message") or "The program exited with an error.", "Read the job output; check the node(s) that ran it."))
    elif st == "CANCELLED":
        out.append(_f("info", "Cancelled", "The job was cancelled before it finished.", ""))
    elif st == "COMPLETED" and res:
        pe = res.get("pct_error")
        if pe is None:
            out.append(_f("info", "Completed", "No prediction error is available for this job.", ""))
        elif pe < 10:
            out.append(_f("ok", "Prediction was accurate", f"The runtime prediction was within {pe:.1f} % of the real runtime.", ""))
        elif pe < 30:
            out.append(_f("info", "Prediction was acceptable", f"Error {pe:.1f} %.", "More measured runs of this application and size will improve it (make retrain)."))
        else:
            out.append(_f("warn", "Large prediction error", f"Error {pe:.1f} %. Very short runs and sizes outside the training range are the usual causes.", "Check the prediction warnings; collect more data for this configuration and retrain."))
    if nodes and len(up) < len(nodes) and st not in ("COMPLETED", "CANCELLED"):
        out.append(_f("warn", "Some nodes are not connected", "Not connected: " + ", ".join(n["name"] for n in nodes if not n.get("connected")) + ".", "Open the Cluster page for the reason and the fix."))
    return out
