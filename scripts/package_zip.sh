#!/usr/bin/env bash
# Build the delivery ZIP (source, docs, data, models, reports; no virtualenv, caches or databases with secrets).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-../hpc-ai-advisor_final.zip}"
rm -f "$OUT"
zip -rq "$OUT" . -x '.venv/*' '*/__pycache__/*' '.pytest_cache/*' '.ruff_cache/*' 'build/bin/*' 'database/*.db' 'database/*.db-*' \
  'jobs/*.sh' 'jobs/*.out' 'logs/*.log' '.env' '*.pyc'
echo "created $OUT ($(du -h "$OUT" | cut -f1))"
