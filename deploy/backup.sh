#!/usr/bin/env bash
# Nightly backup of the database, models and job history:  0 2 * * *  /opt/hpc-ai-advisor/deploy/backup.sh /backup
set -euo pipefail
DEST="${1:?usage: backup.sh <backup-dir>}"; PREFIX="$(cd "$(dirname "$0")/.." && pwd)"; STAMP="$(date +%Y%m%d-%H%M%S)"
mkdir -p "$DEST"
PYTHONPATH="$PREFIX/src" "$PREFIX/.venv/bin/python" -m hpcadvisor.cli backup-db >/dev/null
tar -czf "$DEST/hpc-advisor-$STAMP.tar.gz" -C "$PREFIX" database artifacts data/processed config jobs
find "$DEST" -name 'hpc-advisor-*.tar.gz' -mtime +30 -delete
echo "backup written: $DEST/hpc-advisor-$STAMP.tar.gz"
