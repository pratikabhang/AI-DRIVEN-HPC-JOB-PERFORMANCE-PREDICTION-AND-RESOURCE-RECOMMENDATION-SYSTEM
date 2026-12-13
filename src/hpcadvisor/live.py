"""Live cluster view: master + worker nodes as seen by SLURM, real TCP reachability of every slurmd, SLURM ON/OFF summary and a
connectivity test. Allow-listed commands only (no shell, bounded timeouts). Never raises: problems are reported as data."""
from __future__ import annotations

import re
import shutil
import socket
import time

from .config import Config
from .slurm import SlurmError, run_cmd

USABLE = {"idle", "mixed", "mix", "allocated", "alloc", "completing", "reserved", "planned"}
_CACHE: dict = {"t": 0.0, "v": None}


def _state(s: str) -> str:
    return s.strip().rstrip("*~#$@!%^-").lower()


def expand_nodelist(s: str) -> list[str]:
    """'worknode[1-3,5],login1' -> ['worknode1','worknode2','worknode3','worknode5','login1'] (pure Python)."""
    out: list[str] = []
    for part in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", s or ""):
        m = re.fullmatch(r"([^\[]*)\[([^\]]*)\](.*)", part)
        if not m:
            if part.strip():
                out.append(part.strip())
            continue
        pre, body, post = m.groups()
        for item in body.split(","):
            if "-" in item:
                a, b = item.split("-", 1)
                out += [f"{pre}{str(i).zfill(len(a))}{post}" for i in range(int(a), int(b) + 1)]
            elif item:
                out.append(f"{pre}{item}{post}")
    return out


def parse_scontrol_nodes(text: str) -> list[dict]:
    """Parse `scontrol show node -o` (one node per line, key=value pairs)."""
    nodes = []
    for line in text.splitlines():
        kv = dict(re.findall(r"(\w+)=(.*?)(?= \w+=|$)", line.strip()))
        if "NodeName" not in kv:
            continue

        def num(k, default=0.0, _kv=kv):
            try:
                return float(_kv.get(k, default))
            except ValueError:
                return default
        nodes.append({"name": kv["NodeName"], "address": kv.get("NodeAddr", ""), "port": int(num("Port", 6818)),
                      "state": _state(kv.get("State", "unknown").split("+")[0]), "state_raw": kv.get("State", ""),
                      "cpus": int(num("CPUTot")), "cpus_alloc": int(num("CPUAlloc")),
                      "cpu_load": None if kv.get("CPULoad") in (None, "N/A") else num("CPULoad"),
                      "memory_gb": round(num("RealMemory") / 1024, 3), "mem_alloc_gb": round(num("AllocMem") / 1024, 3),
                      "free_memory_gb": None if kv.get("FreeMem") in (None, "N/A") else round(num("FreeMem") / 1024, 3),
                      "partitions": kv.get("Partitions", ""), "reason": kv.get("Reason", "").strip()})
    return sorted(nodes, key=lambda n: n["name"])


def probe_tcp(host: str, port: int, timeout: float = 1.0) -> bool:
    """True when a TCP connection to the node's slurmd port succeeds (proves the master can really reach the node)."""
    if not host:
        return False
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def status_text(n: dict) -> str:
    if n["state"] in USABLE and n.get("reachable") is not False:
        return "Connected"
    if n["state"] in USABLE:
        return "SLURM sees the node but its slurmd port is not reachable"
    if n["state"] in ("down", "unknown", "fail", "future"):
        return "Not connected" + (f" - {n['reason']}" if n.get("reason") else " (slurmd not responding)")
    if n["state"].startswith("drain"):
        return "Drained" + (f" - {n['reason']}" if n.get("reason") else "")
    return n["state"]


def nodes_detailed(cfg: Config, timeout: float = 20.0) -> list[dict]:
    """Nodes with allocation, reachability and a `connected` flag (SLURM state usable AND slurmd port reachable)."""
    r = run_cmd(["scontrol", "show", "node", "-o"], timeout)
    nodes = parse_scontrol_nodes(r.stdout) if r.returncode == 0 else []
    part = str(cfg.data.get("cluster", {}).get("partition", "") or "")
    for n in nodes:
        n["reachable"] = probe_tcp(n.get("address") or n["name"], n.get("port", 6818))
        n["connected"] = n["state"] in USABLE and n["reachable"] is not False
        n["status_text"] = status_text(n)
        n["jobs"] = []
    return [n for n in nodes if (not part) or part in (n.get("partitions") or "").split(",")]


def cluster_status(cfg: Config, hw) -> dict:
    """Everything the Cluster page shows. Never raises."""
    cl = cfg.data.get("cluster", {})
    out = {"available": False, "reason": "", "cluster_name": cl.get("name", "") or cl.get("cluster_name", ""),
           "master": {"name": cl.get("master_node", "") or cl.get("master", ""), "up": False, "ping": ""},
           "nodes": [], "queue": {"running": 0, "pending": 0, "jobs": []}, "partition": cl.get("partition", "") or "(default)",
           "configured_workers": list(cl.get("worker_nodes", []) or cl.get("workers", []))}
    timeout = float(cfg["scheduler"].get("command_timeout_sec", 30))
    try:
        if cfg["scheduler"]["mode"] != "slurm":
            raise SlurmError(f"scheduler mode is '{cfg['scheduler']['mode']}': SLURM is not queried")
        ping = run_cmd(["scontrol", "ping"], timeout)
        txt = (ping.stdout or ping.stderr).strip()
        out["master"]["ping"] = txt.splitlines()[0] if txt else ""
        out["master"]["up"] = ping.returncode == 0 and "UP" in out["master"]["ping"]
        nodes = nodes_detailed(cfg, timeout)
        q = run_cmd(["squeue", "-h", "-o", "%i|%j|%u|%T|%M|%D|%R|%P"], timeout)
        jobs = []
        for line in q.stdout.splitlines():
            p = line.split("|")
            if len(p) >= 8:
                jobs.append({"id": p[0], "name": p[1], "user": p[2], "state": p[3], "elapsed": p[4], "nodes": p[5], "reason": p[6], "partition": p[7]})
                if p[3] == "RUNNING":
                    for nm in expand_nodelist(p[6]):
                        for nd in nodes:
                            if nd["name"] == nm:
                                nd["jobs"].append(p[0])
        out["nodes"], out["available"] = nodes, bool(out["master"]["up"])
        if not out["master"]["up"]:
            out["reason"] = out["master"]["ping"] or "SLURM controller (slurmctld) is not running"
        out["queue"] = {"running": sum(j["state"] == "RUNNING" for j in jobs), "pending": sum(j["state"] == "PENDING" for j in jobs), "jobs": jobs[:25]}
    except SlurmError as exc:
        out["reason"] = str(exc)
    if not out["nodes"]:                          # declared topology, clearly marked as not connected
        names = list(getattr(hw, "node_names", ()) or out["configured_workers"])
        out["nodes"] = [{"name": n, "address": "", "port": 6818, "state": "unknown", "state_raw": "unknown", "cpus": int(getattr(hw, "cores_per_node", 0) or 1),
                         "cpus_alloc": 0, "cpu_load": None, "memory_gb": float(getattr(hw, "max_memory_gb", 0) or 0), "mem_alloc_gb": 0.0, "free_memory_gb": None,
                         "partitions": "", "reason": "", "reachable": None, "connected": False, "status_text": "not queried (SLURM not reachable / not in use)", "jobs": []}
                        for n in names]
    up = [n for n in out["nodes"] if n["connected"]]
    out["totals"] = {"nodes": len(out["nodes"]), "nodes_up": len(up), "cpus": sum(n["cpus"] for n in out["nodes"]),
                     "cpus_up": sum(n["cpus"] for n in up), "memory_gb": round(sum(n["memory_gb"] for n in out["nodes"]), 1),
                     "cpus_alloc": sum(n["cpus_alloc"] for n in out["nodes"])}
    return out


def summary(cfg: Config, hw, ttl: float = 4.0) -> dict:
    """Small payload for the top bar (SLURM on/off, nodes connected). Queries SLURM only in 'slurm' mode; cached for a few seconds."""
    mode = cfg["scheduler"]["mode"]
    now = time.monotonic()
    if _CACHE["v"] is not None and now - _CACHE["t"] < ttl and _CACHE["v"]["mode"] == mode:
        return _CACHE["v"]
    out = {"mode": mode, "slurm_installed": bool(shutil.which("sbatch")), "controller_up": False,
           "nodes_total": int(getattr(hw, "nodes", 1) or 1), "nodes_connected": 0, "all_connected": False, "disconnected": [], "message": ""}
    if mode != "slurm":
        out["message"] = f"scheduler mode is '{mode}': SLURM is not used"
    elif not out["slurm_installed"]:
        out["message"] = "SLURM is not installed on this machine"
    else:
        try:
            ping = run_cmd(["scontrol", "ping"], 5)
            out["controller_up"] = ping.returncode == 0 and "UP" in ping.stdout
            if out["controller_up"]:
                nodes = nodes_detailed(cfg, 10)
                out["nodes_total"], out["nodes_connected"] = len(nodes), sum(n["connected"] for n in nodes)
                out["disconnected"] = [n["name"] for n in nodes if not n["connected"]]
                out["all_connected"] = bool(nodes) and not out["disconnected"]
                out["message"] = "All nodes connected" if out["all_connected"] else f"{len(out['disconnected'])} node(s) not connected: {', '.join(out['disconnected'])}"
            else:
                out["message"] = "SLURM controller (slurmctld) is not running or not reachable"
        except SlurmError as exc:
            out["message"] = str(exc)
    _CACHE.update(t=now, v=out)
    return out


def connectivity_test(cfg: Config, hw) -> dict:
    """Run one tiny task on every usable node with srun and report which node answered. Fixed command, no user input."""
    nodes = [n for n in nodes_detailed(cfg, 15) if n["state"] in USABLE]
    n = min(len(nodes), 64)
    if n < 1:
        return {"ok": False, "answered": [], "missing": [], "expected": [], "message": "no usable nodes"}
    r = run_cmd(["srun", f"-N{n}", f"--ntasks={n}", "--time=00:01:00", "--job-name=hpcadv_conncheck", "bash", "-c", "echo $SLURMD_NODENAME"], 90)
    answered = sorted({ln.strip() for ln in r.stdout.splitlines() if ln.strip()})
    missing = sorted({x["name"] for x in nodes} - set(answered))
    return {"ok": r.returncode == 0 and not missing, "answered": answered, "missing": missing, "expected": [x["name"] for x in nodes],
            "message": "every node answered" if not missing and r.returncode == 0 else (r.stderr.strip()[:200] or f"no answer from: {', '.join(missing)}")}
