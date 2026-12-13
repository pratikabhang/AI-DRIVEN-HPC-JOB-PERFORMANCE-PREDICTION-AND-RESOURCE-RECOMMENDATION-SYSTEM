#!/usr/bin/env bash
# One-shot environment setup for a clean Ubuntu 22.04 / 24.04 LTS machine. Run as a NORMAL user with sudo rights.
#   bash scripts/setup_ubuntu.sh            # toolchain + MPI + SLURM packages + Python venv + build
#   SKIP_SLURM=1 bash scripts/setup_ubuntu.sh   # if you will use an institute cluster instead
set -euo pipefail
cd "$(dirname "$0")/.."

. /etc/os-release
case "${VERSION_ID:-}" in 22.04|24.04) echo "Ubuntu ${VERSION_ID} LTS: supported";;
  *) echo "WARNING: tested on Ubuntu 22.04/24.04 LTS only (found: ${PRETTY_NAME:-unknown})";; esac
[ "$(id -u)" -ne 0 ] || echo "NOTE: running as root; use a normal user in real deployments (least privilege)."
SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "== 1/5 system information"
uname -srm; lscpu | grep -E 'Model name|^CPU\(s\)|Core\(s\) per socket|Socket\(s\)'; free -h | head -n 2; df -h . | tail -n 1
command -v nvidia-smi >/dev/null && nvidia-smi -L || echo "no NVIDIA GPU detected (CUDA path stays optional)"

echo "== 2/5 packages (official Ubuntu repositories only)"
$SUDO apt-get update
PKGS="build-essential git make python3 python3-venv python3-pip sqlite3 time numactl util-linux openmpi-bin libopenmpi-dev"
[ "${SKIP_SLURM:-0}" = "1" ] || PKGS="$PKGS slurm-wlm munge"
$SUDO apt-get install -y $PKGS

echo "== 3/5 Python virtual environment (separate from system Python) + pinned dependencies"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-dev.txt

echo "== 4/5 build benchmarks + initialise database"
make build
PYTHONPATH=src .venv/bin/python -m hpcadvisor.cli init-db

echo "== 5/5 verification"
gcc --version | head -n 1; mpirun --version | head -n 1; .venv/bin/python --version
PYTHONPATH=src .venv/bin/python -m hpcadvisor.cli check-env
echo "Done. Next: make dataset-quick && make dataset && make train && make report && make run"
