#!/usr/bin/env bash
# Print an environment inventory (used in the report) and run the advisor's own check.
set -u
cd "$(dirname "$0")/.."
echo "--- OS";      . /etc/os-release; echo "$PRETTY_NAME | kernel $(uname -r)"
echo "--- CPU/RAM"; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket'; free -h | head -n 2
echo "--- toolchain"; for c in gcc g++ mpicc mpirun sbatch squeue sacct sinfo python3 git sqlite3; do printf '%-8s ' $c; (command -v $c >/dev/null && $c --version 2>&1 | head -n 1) || echo "NOT FOUND"; done
echo "--- SLURM"; (sinfo 2>&1 | head -n 5) || true
echo "--- GPU"; (nvidia-smi -L 2>&1 | head -n 2) || echo "none"
echo "--- advisor"; PYTHONPATH=src .venv/bin/python -m hpcadvisor.cli check-env
