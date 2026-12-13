"""Cluster topology: discover the SLURM nodes (sinfo), decide node placement and per-node memory.

The advisor runs on the MASTER (login/controller) node. Compute work happens on the WORKER nodes that SLURM
manages. Rules used everywhere (recommendation, validation, script generation, dataset collection):

* matmul_seq / matmul_omp are single-node programs  -> at most `cores_per_node` workers, memory <= one node.
* matmul_mpi may span nodes                          -> up to all cluster cores; ranks are placed by `placement`.
* SLURM `--mem` is PER NODE, so the total memory of an MPI job is converted to a per-node request here.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .slurm import SlurmError, run_cmd

USABLE_STATES = {"idle", "mixed", "mix", "allocated", "alloc", "completing", "reserved"}
_STATE_SUFFIX = "*~#!%$@^-+"


@dataclass(frozen=True)
class NodeInfo:
    name: str
    cpus: int            # logical CPUs as SLURM sees them
    cores: int           # physical cores (sockets x cores per socket)
    memory_mb: int
    state: str

    @property
    def usable(self) -> bool:
        return self.state.rstrip(_STATE_SUFFIX).lower() in USABLE_STATES


@dataclass(frozen=True)
class ClusterInfo:
    partition: str
    nodes: tuple = field(default_factory=tuple)      # tuple[NodeInfo]
    warnings: tuple = field(default_factory=tuple)

    @property
    def usable(self) -> list:
        return [n for n in self.nodes if n.usable]


def parse_sinfo(text: str, partition: str = "") -> ClusterInfo:
    """Parse `sinfo -h -N -o '%N|%c|%m|%z|%T'` output (one line per node and partition)."""
    seen: dict[str, NodeInfo] = {}
    warnings: list[str] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5 or not parts[0]:
            continue
        name, cpus, mem, szt, state = parts[:5]
        try:
            cpus_i = int(cpus.rstrip("+"))
            mem_i = int(mem.rstrip("+"))
        except ValueError:
            warnings.append(f"cannot parse node line: {line[:80]!r}")
            continue
        m = re.match(r"^(\d+):(\d+):(\d+)$", szt)
        cores = int(m.group(1)) * int(m.group(2)) if m else cpus_i
        cores = max(1, min(cores, cpus_i))
        seen[name] = NodeInfo(name, cpus_i, cores, mem_i, state)
    return ClusterInfo(partition, tuple(seen.values()), tuple(warnings))


def query_sinfo(partition: str = "", timeout: float = 15) -> ClusterInfo:
    args = ["sinfo", "-h", "-N", "-o", "%N|%c|%m|%z|%T"]
    if partition:
        if not re.match(r"^[A-Za-z0-9_.-]{1,64}$", partition):
            raise SlurmError("unsafe partition name")
        args += ["-p", partition]
    r = run_cmd(args, timeout)
    if r.returncode != 0:
        raise SlurmError(f"sinfo failed: {r.stderr.strip()[:200]}")
    info = parse_sinfo(r.stdout, partition)
    if not info.nodes:
        raise SlurmError("sinfo returned no nodes")
    return info


def summarize(info: ClusterInfo) -> dict:
    """Conservative homogeneous summary: the SMALLEST usable node defines the per-node limits."""
    use = info.usable
    warnings = list(info.warnings)
    down = [n.name for n in info.nodes if not n.usable]
    if down:
        warnings.append(f"nodes not usable now (down/drained): {', '.join(down)}")
    if not use:
        raise SlurmError("no usable (idle/mixed/allocated) compute node found")
    if len({(n.cores, n.memory_mb) for n in use}) > 1:
        warnings.append("heterogeneous nodes: using the smallest node as the per-node limit")
    if min(n.memory_mb for n in use) < 256:
        raise SlurmError("SLURM reports almost no RAM per node (RealMemory is not set in slurm.conf): set "
                         "[cluster] node_memory_gb (and nodes / cores_per_node) in config/config.toml, or add "
                         "RealMemory=<MB> to the NodeName lines of slurm.conf")
    return {"nodes": len(use), "cores_per_node": min(n.cores for n in use),
            "node_memory_gb": round(min(n.memory_mb for n in use) / 1024.0, 3),
            "node_names": tuple(n.name for n in use), "warnings": warnings}


def nodes_for(app: str, workers: int, cores_per_node: int, total_nodes: int, placement: str = "pack") -> int:
    """Number of nodes a job occupies. Only MPI jobs can span nodes."""
    if app != "matmul_mpi" or workers <= 1:
        return 1
    cpn = max(1, cores_per_node)
    n = math.ceil(workers / cpn) if placement == "pack" else min(workers, max(1, total_nodes))
    return max(1, n)


def ranks_per_node(workers: int, nodes: int) -> int:
    return math.ceil(workers / max(1, nodes))


def per_node_memory_gb(app: str, total_gb: float, workers: int, nodes: int) -> float:
    """SLURM --mem is per node. Memory model: MPI total = (p+4) matrices; rank 0 holds the 4 extra ones, every
    rank holds one copy of B (+ its blocks). The node with rank 0 and k ranks therefore needs (k+4)/(p+4) of the
    total; all nodes get that same (largest) share because SLURM applies one --mem to every node."""
    if app != "matmul_mpi" or nodes <= 1:
        return float(total_gb)
    k = ranks_per_node(workers, nodes)
    return float(total_gb) * min(1.0, (k + 4) / (workers + 4))
