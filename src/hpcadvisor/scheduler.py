"""Scheduler back-ends.  Three clearly separated execution modes:
  * SlurmScheduler - REAL sbatch/squeue/sacct/scancel (needs a SLURM installation)
  * local mode     - direct execution through runner.py (handled in jobs.py)
  * MockScheduler  - simulated lifecycle used ONLY by automated tests (jobs flagged execution_mode='mock')
"""
from __future__ import annotations

import itertools
import re
import shutil
from pathlib import Path

from .config import Config
from .runner import OOM_MARKERS
from .parsing import SACCT_FORMAT, parse_result_line, parse_sacct, parse_time_wrapper, to_seconds
from .slurm import SlurmError, run_cmd, valid_job_id

STATE_TO_STATUS = {"COMPLETED": "SUCCESS", "TIMEOUT": "TIMEOUT", "OUT_OF_MEMORY": "OUT_OF_MEMORY",
                   "FAILED": "FAILED", "NODE_FAIL": "FAILED", "BOOT_FAIL": "FAILED", "DEADLINE": "TIMEOUT",
                   "CANCELLED": "CANCELLED", "PREEMPTED": "FAILED"}
TERMINAL = set(STATE_TO_STATUS)


class SlurmScheduler:
    name = "slurm"
    is_mock = False

    def __init__(self, cfg: Config):
        self.timeout = float(cfg["scheduler"]["command_timeout_sec"])

    @staticmethod
    def available() -> bool:
        return all(shutil.which(c) for c in ("sbatch", "squeue", "sinfo"))

    def submit(self, script_path: str | Path) -> str:
        r = run_cmd(["sbatch", "--parsable", str(script_path)], self.timeout)
        if r.returncode != 0:
            raise SlurmError(f"sbatch failed: {r.stderr.strip()[:300]}")
        return valid_job_id(r.stdout.strip().split(";")[0])

    def submit_and_wait(self, script_path: str | Path, max_wait_sec: float) -> str:
        """sbatch --wait: returns when the job has finished (used by the dataset collector)."""
        r = run_cmd(["sbatch", "--wait", "--parsable", str(script_path)], max_wait_sec)
        first = r.stdout.strip().split(";")[0]
        if not first:
            raise SlurmError(f"sbatch --wait failed: {r.stderr.strip()[:300]}")
        return valid_job_id(first)

    def nodes_of(self, job_id: str) -> str:
        """Node list the job ran on (scontrol keeps finished jobs for MinJobAge seconds); '' when unknown."""
        r = run_cmd(["scontrol", "show", "job", "-o", valid_job_id(job_id)], self.timeout)
        m = re.search(r"\sNodeList=(\S+)", r.stdout) if r.returncode == 0 else None
        return "" if not m or m.group(1) in ("(null)", "None") else m.group(1)

    def detail(self, job_id: str) -> dict | None:
        """Queue state, node list, pending reason and elapsed time while squeue still knows the job, else None."""
        r = run_cmd(["squeue", "-j", valid_job_id(job_id), "-h", "-o", "%T|%N|%r|%M"], self.timeout)
        line = r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
        if not line:
            return None
        p = (line.split("|") + ["", "", ""])[:4]
        return {"state": p[0], "nodes": p[1], "reason": p[2], "elapsed": p[3]}

    def state(self, job_id: str) -> str | None:
        """Queue state while the job is known to squeue, else None."""
        r = run_cmd(["squeue", "-j", valid_job_id(job_id), "-h", "-o", "%T"], self.timeout)
        s = r.stdout.strip()
        return s or None

    def accounting(self, job_id: str) -> dict | None:
        job_id = valid_job_id(job_id)
        r = run_cmd(["sacct", "-j", job_id, "-P", "-n", f"--format={SACCT_FORMAT}"], self.timeout)
        if r.returncode == 0 and r.stdout.strip():
            acc = parse_sacct(r.stdout)
            if acc:
                acc["source"] = "sacct"
                return acc
        # Fallback when slurmdbd/accounting is not configured: scontrol keeps finished jobs for MinJobAge.
        r = run_cmd(["scontrol", "show", "job", "-o", job_id], self.timeout)
        if r.returncode != 0 or "JobState=" not in r.stdout:
            return None
        kv = dict(re.findall(r"(\w+)=(\S+)", r.stdout))
        elapsed = to_seconds(kv.get("RunTime", "0"))
        ncpu = int(kv.get("NumCPUs", "1") or 1)
        return {"state": kv.get("JobState", "UNKNOWN"), "exit_code": kv.get("ExitCode", "?"),
                "alloc_cpus": ncpu, "elapsed_sec": elapsed, "cpu_time_sec": elapsed * ncpu,
                "total_cpu_sec": None, "max_rss_gb": None, "source": "scontrol",
                "nodelist": kv.get("NodeList"), "num_nodes": int(kv.get("NumNodes", "1").split("-")[0] or 1)}

    def cancel(self, job_id: str) -> None:
        r = run_cmd(["scancel", valid_job_id(job_id)], self.timeout)
        if r.returncode != 0:
            raise SlurmError(f"scancel failed: {r.stderr.strip()[:200]}")


class MockScheduler:
    """Deterministic fake scheduler for tests. NEVER used for real submissions."""
    name = "mock"
    is_mock = True

    def __init__(self, outcome: dict | None = None):
        self._ids = itertools.count(1000)
        self.jobs: dict[str, dict] = {}
        self.outcome = outcome or {"state": "COMPLETED", "exit_code": "0:0", "alloc_cpus": 1, "elapsed_sec": 5.0,
                                   "cpu_time_sec": 5.0, "max_rss_gb": 0.1, "runtime_sec": 4.2, "source": "mock"}

    def submit(self, script_path) -> str:
        jid = str(next(self._ids))
        self.jobs[jid] = {"polls": 0, "cancelled": False}
        return jid

    def state(self, job_id: str) -> str | None:
        j = self.jobs[valid_job_id(job_id)]
        j["polls"] += 1
        if j["cancelled"]:
            return None
        return {1: "PENDING", 2: "RUNNING"}.get(j["polls"])

    def accounting(self, job_id: str) -> dict | None:
        j = self.jobs[valid_job_id(job_id)]
        if j["cancelled"]:
            return {**self.outcome, "state": "CANCELLED", "runtime_sec": None}
        return dict(self.outcome)

    def cancel(self, job_id: str) -> None:
        self.jobs[valid_job_id(job_id)]["cancelled"] = True


def outcome_from_slurm(acc: dict | None, output_text: str) -> dict | None:
    """Merge accounting data with the program's own RESULT line / time wrapper. None = result pending."""
    res = parse_result_line(output_text or "")
    tw = parse_time_wrapper(output_text or "")
    if acc is None and res is None:
        return None
    state = (acc or {}).get("state") or ("COMPLETED" if res else "UNKNOWN")
    status = STATE_TO_STATUS.get(state, "FAILED")
    prog = res["program_status"] if res else None
    text = output_text or ""
    mock_runtime = (acc or {}).get("source") == "mock" and (acc or {}).get("runtime_sec") is not None
    if status == "SUCCESS" and not mock_runtime and (res is None or prog != "OK"):
        status = "WRONG_RESULT" if prog == "WRONG" else "FAILED"   # COMPLETED but no valid RESULT line
    # Emulated limits (see slurm.render_script): a soft wall limit below SLURM's 1-minute granularity writes a
    # SOFTLIMIT marker; an emulated memory limit (prlimit) makes the program print "allocation failed".
    if status in ("SUCCESS", "FAILED") and "SOFTLIMIT,TIMEOUT" in text:
        status, state = "TIMEOUT", "TIMEOUT"
    elif status == "FAILED" and res is None and any(m in text for m in OOM_MARKERS):
        status, state = "OUT_OF_MEMORY", "OUT_OF_MEMORY"
    rss = (acc or {}).get("max_rss_gb")
    if not rss and tw:
        rss = tw["max_rss_gb"]
    elapsed = (acc or {}).get("elapsed_sec") or (tw or {}).get("elapsed_wall_sec")
    runtime = (res or {}).get("runtime_sec") if status == "SUCCESS" else None
    if runtime is None and acc and acc.get("runtime_sec") is not None and status == "SUCCESS":
        runtime = acc["runtime_sec"]  # mock only
    source = "+".join(x for x in [(acc or {}).get("source"), "program_output" if res else None,
                                  "time_wrapper" if tw and not (acc or {}).get("max_rss_gb") else None] if x)
    return {"state": state, "status": status, "runtime_sec": runtime, "elapsed_sec": elapsed,
            "cpu_time_sec": (acc or {}).get("cpu_time_sec"), "max_rss_gb": rss,
            "exit_code": (acc or {}).get("exit_code"), "measurement_source": source or "none",
            "checksum": (res or {}).get("checksum")}
