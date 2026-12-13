#!/usr/bin/env bash
# Production install on the MASTER node (Ubuntu 22.04/24.04): installs the application into /opt/hpc-ai-advisor, creates a service user,
# a Python virtual environment with the PINNED requirements, builds the benchmarks, creates the database and installs the systemd service
# (dashboard bound to 127.0.0.1:5000, to be published through nginx + TLS: see deploy/nginx-hpc-advisor.conf).
#     sudo bash deploy/install.sh [--prefix /opt/hpc-ai-advisor] [--user hpcadv]
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
PREFIX=/opt/hpc-ai-advisor; SVC_USER=hpcadv
while [ $# -gt 0 ]; do case "$1" in --prefix) PREFIX="${2:?}"; shift 2;; --user) SVC_USER="${2:?}"; shift 2;; *) echo "unknown option $1"; exit 2;; esac; done
[[ "$SVC_USER" =~ ^[a-z][a-z0-9_-]{1,31}$ ]] || { echo "invalid user name"; exit 2; }
SRC="$(cd "$(dirname "$0")/.." && pwd)"
echo "== packages"; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq
apt-get install -y -qq build-essential make python3 python3-venv python3-pip sqlite3 time numactl openmpi-bin libopenmpi-dev rsync nginx
echo "== user and files"
id "$SVC_USER" >/dev/null 2>&1 || useradd --system --create-home --shell /usr/sbin/nologin "$SVC_USER"
mkdir -p "$PREFIX"; rsync -a --delete --exclude .venv --exclude '__pycache__' --exclude 'database/*.db*' --exclude jobs --exclude logs --exclude '.git' "$SRC/" "$PREFIX/"
mkdir -p "$PREFIX/jobs" "$PREFIX/logs" "$PREFIX/database" /etc/hpc-ai-advisor
[ -f /etc/hpc-ai-advisor/env ] || { printf 'HPCADV_SECRET_KEY=%s\nHPCADV_SCHEDULER=slurm\n' "$(python3 -c 'import secrets;print(secrets.token_hex(32))')" > /etc/hpc-ai-advisor/env; chmod 640 /etc/hpc-ai-advisor/env; chown root:"$SVC_USER" /etc/hpc-ai-advisor/env; }
echo "== virtual environment with pinned versions"
python3 -m venv "$PREFIX/.venv"; "$PREFIX/.venv/bin/pip" install -q --upgrade pip; "$PREFIX/.venv/bin/pip" install -q -r "$PREFIX/requirements.txt"
echo "== build and initialise"
chown -R "$SVC_USER":"$SVC_USER" "$PREFIX"
sudo -u "$SVC_USER" make -C "$PREFIX" build
sudo -u "$SVC_USER" env PYTHONPATH="$PREFIX/src" "$PREFIX/.venv/bin/python" -m hpcadvisor.cli init-db
echo "== service"
sed "s|@PREFIX@|$PREFIX|g; s|@USER@|$SVC_USER|g" "$PREFIX/deploy/hpc-advisor.service" > /etc/systemd/system/hpc-advisor.service
if command -v systemctl >/dev/null && [ -d /run/systemd/system ]; then systemctl daemon-reload; systemctl enable --now hpc-advisor; sleep 2; systemctl --no-pager status hpc-advisor | head -n 6; else echo "(systemd not running here: start manually with: sudo -u $SVC_USER env \$(cat /etc/hpc-ai-advisor/env | xargs) $PREFIX/.venv/bin/python -m hpcadvisor.cli serve)"; fi
echo "== done. Dashboard: http://127.0.0.1:5000  |  health check: sudo -u $SVC_USER env PYTHONPATH=$PREFIX/src $PREFIX/.venv/bin/python -m hpcadvisor.cli doctor"
