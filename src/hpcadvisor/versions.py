"""Version inventory and consistency check: the SAME toolchain must run on every node (compiler, MPI, SLURM, Python, libraries).
`local_versions()` inspects this machine; `cluster_versions()` runs one fixed command per node through SLURM and `compare()` reports mismatches."""
from __future__ import annotations

import platform
import re
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

from .config import Config
from .slurm import SlurmError, run_cmd

PINNED = ("Flask", "pandas", "numpy", "scikit-learn", "matplotlib", "joblib")
TOOLS = {"gcc": ["gcc", "--version"], "mpirun": ["mpirun", "--version"], "slurm": ["slurmd", "-V"], "munge": ["munge", "--version"],
         "make": ["make", "--version"], "python3": ["python3", "--version"], "time": ["/usr/bin/time", "--version"]}
# one fixed shell snippet executed on every node (no user input): prints key|value lines
NODE_SCRIPT = ('echo "node|$(hostname -s)"; echo "os|$(. /etc/os-release; echo $PRETTY_NAME)"; echo "kernel|$(uname -r)"; '
               'echo "gcc|$(gcc --version 2>/dev/null | head -n1)"; echo "mpirun|$(mpirun --version 2>/dev/null | head -n1)"; '
               'echo "slurm|$(slurmd -V 2>/dev/null)"; echo "munge|$(munge --version 2>/dev/null | head -n1)"; echo "python3|$(python3 --version 2>&1)"; '
               'echo "libc|$(ldd --version 2>&1 | head -n1)"')


def _first_line(cmd: list[str]) -> str:
    if not shutil.which(cmd[0]):
        return "not installed"
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return ((r.stdout or r.stderr).strip().splitlines() or ["?"])[0]
    except (OSError, subprocess.SubprocessError):
        return "error"


def _clean(v: str) -> str:
    m = re.search(r"\d+(?:\.\d+)+", v)
    return m.group(0) if m else v.strip()


def local_versions() -> dict[str, str]:
    out = {"os": platform.platform(terse=True), "kernel": platform.release()}
    for name, cmd in TOOLS.items():
        out[name] = _first_line(cmd)
    return out


def _installed(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


def python_packages() -> dict[str, str]:
    return {p: _installed(p) for p in PINNED}


def pinned_requirements(path: Path) -> dict[str, str]:
    """name -> pinned version from requirements.txt (lines like Flask==3.1.3)."""
    pins: dict[str, str] = {}
    if path.exists():
        for ln in path.read_text().splitlines():
            m = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s#;]+)", ln)
            if m:
                pins[m.group(1)] = m.group(2)
    return pins


def requirement_mismatches(path: Path) -> list[dict]:
    """Installed Python packages that differ from the pinned versions."""
    return [{"package": n, "pinned": want, "installed": _installed(n)} for n, want in pinned_requirements(path).items() if _installed(n) != want]


def compare(per_node: dict[str, dict[str, str]]) -> dict[str, dict]:
    """per_node = {node: {tool: version_line}} -> {tool: {consistent, values}}; versions are compared by their numeric part."""
    keys = sorted({k for v in per_node.values() for k in v if k not in ("node", "kernel")})
    out = {}
    for k in keys:
        vals = {n: v.get(k, "missing") for n, v in per_node.items()}
        norm = {_clean(x) for x in vals.values()}
        out[k] = {"consistent": len(norm) == 1 and "not installed" not in vals.values() and "" not in vals.values(), "values": vals}
    return out


def cluster_versions(cfg: Config, nodes: int) -> dict[str, dict[str, str]]:
    """Run NODE_SCRIPT once per node through SLURM (one task per node) and parse the result."""
    n = max(1, min(int(nodes), 64))
    r = run_cmd(["srun", f"-N{n}", "--ntasks-per-node=1", "--time=00:01:00", "--job-name=hpcadv_versions", "bash", "-c", NODE_SCRIPT], 120)
    if r.returncode != 0 and not r.stdout.strip():
        raise SlurmError(r.stderr.strip()[:200] or "srun failed")
    per: dict[str, dict[str, str]] = {}
    cur: dict[str, str] | None = None
    for ln in r.stdout.splitlines():
        if "|" not in ln:
            continue
        k, _, v = ln.partition("|")
        if k == "node":
            cur = per.setdefault(v.strip(), {})
        elif cur is not None:
            cur[k] = v.strip()
    return per
