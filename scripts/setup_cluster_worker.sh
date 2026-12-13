#!/usr/bin/env bash
# WORKER node: install the runtime and mount the master's project directory at the SAME path.
# Because the project is not mounted yet, copy THIS script to the worker first, e.g.
#     scp scripts/setup_cluster_worker.sh worker1:/tmp/   &&   ssh worker1 'bash /tmp/setup_cluster_worker.sh <master-ip> <project-path>'
set -euo pipefail
MASTER="${1:-}"; PROJECT="${2:-}"
[ -n "$MASTER" ] && [ -n "$PROJECT" ] || { echo "usage: $0 <master-ip-or-hostname> <absolute-project-path-on-master>"; exit 1; }
case "$PROJECT" in /*) ;; *) echo "project path must be absolute"; exit 1;; esac
sudo apt-get update -y
sudo apt-get install -y openmpi-bin libopenmpi-dev libgomp1 time nfs-common
sudo mkdir -p "$PROJECT"
LINE="$MASTER:$PROJECT $PROJECT nfs defaults,_netdev,hard,intr 0 0"
grep -qsF "$MASTER:$PROJECT " /etc/fstab || echo "$LINE" | sudo tee -a /etc/fstab >/dev/null
mountpoint -q "$PROJECT" || sudo mount "$PROJECT"
for f in build/bin/matmul_seq build/bin/matmul_omp build/bin/matmul_mpi; do
  [ -x "$PROJECT/$f" ] && echo "ok  $PROJECT/$f" || echo "MISSING $PROJECT/$f (run 'make build' on the master)"
done
command -v mpirun >/dev/null && echo "ok  mpirun $(mpirun --version | head -n1)"
[ -x /usr/bin/time ] && echo "ok  /usr/bin/time"
echo "Worker ready. (Open MPI versions must be identical on all nodes: compare 'mpirun --version'.)"
