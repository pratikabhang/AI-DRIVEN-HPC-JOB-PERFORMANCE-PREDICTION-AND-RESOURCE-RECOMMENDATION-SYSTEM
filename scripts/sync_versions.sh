#!/usr/bin/env bash
# Make the SOFTWARE VERSIONS IDENTICAL on the master and every worker node (compiler, MPI, SLURM client, munge, Python runtime).
# Run on the MASTER as a user with sudo and passwordless ssh to the workers:
#     bash scripts/sync_versions.sh                      # workers from config/config.toml [cluster] worker_nodes
#     bash scripts/sync_versions.sh --workers "worknode1 worknode2 worknode3"
#     bash scripts/sync_versions.sh --check-only         # only report differences, change nothing
# It records the exact package versions installed on the master in deploy/versions.lock and installs exactly those versions on the workers.
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS_ARG=""; CHECK_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --workers) WORKERS_ARG="${2:?--workers needs a value}"; shift 2;;
    --check-only) CHECK_ONLY=1; shift;;
    -h|--help) sed -n 2,10p "$0"; exit 0;;
    *) echo "unknown option: $1"; exit 2;;
  esac
done
PKGS=(gcc g++ make libgomp1 openmpi-bin libopenmpi-dev slurm-wlm munge time numactl python3)
if [ -z "$WORKERS_ARG" ]; then
  WORKERS_ARG="$(PYTHONPATH=src python3 - <<'PY'
from hpcadvisor.config import load_config
c = load_config().data.get("cluster", {})
print(" ".join(c.get("worker_nodes", []) or c.get("workers", [])))
PY
)"
fi
read -r -a WORKER_ARR <<< "$WORKERS_ARG"
[ "${#WORKER_ARR[@]}" -gt 0 ] || { echo "no worker nodes given (use --workers or set [cluster] worker_nodes)"; exit 2; }
for w in "${WORKER_ARR[@]}"; do [[ "$w" =~ ^[A-Za-z][A-Za-z0-9._-]{0,62}$ ]] || { echo "invalid host name: $w"; exit 2; }; done
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new)
ver() { dpkg-query -W -f='${Version}' "$1" 2>/dev/null || true; }
echo "== master versions -> deploy/versions.lock"
: > deploy/versions.lock
for p in "${PKGS[@]}"; do v="$(ver "$p")"; if [ -n "$v" ]; then echo "$p=$v" | tee -a deploy/versions.lock; else echo "  (master has no $p - skipped)"; fi; done
FAILS=0
for w in "${WORKER_ARR[@]}"; do
  echo; echo "== $w"
  if ! ssh "${SSH_OPTS[@]}" "$w" true 2>/dev/null; then echo "  [FAIL] cannot ssh to $w"; FAILS=$((FAILS+1)); continue; fi
  TODO=()
  while IFS='=' read -r p v; do
    [ -n "$p" ] || continue
    have="$(ssh "${SSH_OPTS[@]}" "$w" "dpkg-query -W -f='\${Version}' $p 2>/dev/null" || true)"
    if [ "$have" = "$v" ]; then echo "  [SAME] $p $v"; else echo "  [DIFF] $p master=$v worker=${have:-not installed}"; TODO+=("$p=$v"); fi
  done < deploy/versions.lock
  if [ "${#TODO[@]}" -gt 0 ]; then
    if [ "$CHECK_ONLY" -eq 1 ]; then FAILS=$((FAILS+1)); continue; fi
    echo "  installing the master's exact versions on $w ..."
    # -t lets sudo ask for the password on the worker when it is not passwordless
    if ssh -t -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new "$w" "sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-downgrades ${TODO[*]}" 2>&1 | tee "/tmp/sync_versions_$w.log"; then echo "  [ OK ] synchronised"; else echo "  [FAIL] apt could not install those exact versions (see /tmp/sync_versions_$w.log); use the same Ubuntu release and mirrors on all nodes"; FAILS=$((FAILS+1)); fi
  fi
done
echo; if [ "$FAILS" -eq 0 ]; then echo "ALL NODES HAVE THE SAME VERSIONS."; else echo "$FAILS node(s) differ or failed."; fi
exit "$FAILS"
