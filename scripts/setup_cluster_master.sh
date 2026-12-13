#!/usr/bin/env bash
# MASTER node: prepare the advisor for a SLURM cluster (1 master + N workers).   Run as your normal user with sudo rights:
#     bash scripts/setup_cluster_master.sh 192.168.1.0/24            # <- your cluster subnet (workers' addresses)
# Does: install packages, export THIS project directory over NFS to the workers (read-write, same path everywhere),
#       create the Python venv, compile the benchmarks, create the database.
# Idempotent. Nothing here changes slurm.conf - SLURM itself must already work (`sinfo` lists your workers).
set -euo pipefail
SUBNET="${1:-}"; [ -n "$SUBNET" ] || { echo "usage: $0 <worker-subnet, e.g. 192.168.1.0/24>"; exit 1; }
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
echo "project directory (must be identical on every node): $PROJECT"
sudo apt-get update -y
sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev python3-venv sqlite3 time nfs-kernel-server
EXPORT_LINE="$PROJECT $SUBNET(rw,sync,no_subtree_check,no_root_squash)"
grep -qsF "$PROJECT " /etc/exports || echo "$EXPORT_LINE" | sudo tee -a /etc/exports >/dev/null
sudo exportfs -ra && sudo systemctl enable --now nfs-kernel-server
echo "NFS export active:"; sudo exportfs -v | grep -F "$PROJECT" || true
cd "$PROJECT"
python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements-dev.txt
make build && make init-db
chmod -R go+rX build jobs data 2>/dev/null || true
mkdir -p jobs && chmod 1777 jobs 2>/dev/null || true   # jobs write their .out files here as the submitting user
if command -v sinfo >/dev/null && sinfo -h >/dev/null 2>&1; then echo "SLURM reachable:"; sinfo; else echo "WARNING: sinfo does not work - fix SLURM first"; fi
echo
echo "NEXT: on EVERY worker run:  bash scripts/setup_cluster_worker.sh $(hostname -I | awk '{print $1}') $PROJECT"
echo "      (the project directory is visible on the worker only after it has mounted the export)."
echo "THEN (on the master):  source .venv/bin/activate && make cluster-check"
