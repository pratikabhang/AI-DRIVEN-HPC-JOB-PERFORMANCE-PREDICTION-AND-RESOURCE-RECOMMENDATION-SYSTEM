#!/usr/bin/env bash
# =====================================================================================================================
# run_all.sh - run the ENTIRE HPC AI Advisor project (incl. green computing) with ONE command.
#
#  CLUSTER (1 master + 3 workers, run on the MASTER):
#     ./run_all.sh --subnet 192.168.1.0/24 --workers "worknode1 worknode2 worknode3"
#  SINGLE MACHINE (no SLURM):
#     ./run_all.sh --local
#
#  Steps (each is skipped when already done; re-run the same command to resume after an interruption):
#   preflight -> setup_master -> setup_workers -> versions (identical software on all nodes) -> tests -> cluster_check -> examples -> dataset -> train_report
#   -> apps -> green -> dashboard
#
#  Options:
#   --subnet CIDR        cluster network (cluster mode, needed for the NFS export), e.g. 192.168.1.0/24
#   --workers "a b c"    worker host names / IPs (reachable by ssh from the master; passwordless ssh recommended)
#   --master-ip IP       address the workers use to mount the project (default: first address of this machine)
#   --local              single machine, scheduler mode "local" (no SLURM, no workers)
#   --full               long cluster dataset (profile cluster_full, n up to 10000) instead of "cluster"
#   --time-budget SEC    stop dataset collection after SEC seconds (re-run the script to continue)
#   --skip-tests         do not run the automated test suite
#   --skip-apps          do not profile the example applications (any-application subsystem)
#   --manual-workers     do not ssh into workers: print the commands to run on each worker, then continue
#   --port N             dashboard port (default 5000)
#   --only STEP          run only one step        --force   ignore the saved progress     --dry-run   print, do not execute
#   -h, --help
# Logs: logs/run_all_<timestamp>.log      Progress: .run_all.state
# =====================================================================================================================
set -Eeuo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT"
MODE=cluster; SUBNET=""; WORKERS=""; MASTER_IP=""; FULL=0; BUDGET=""; SKIP_TESTS=0; SKIP_APPS=0; MANUAL=0
PORT=5000; ONLY=""; FORCE=0; DRY=0
STEPS=(preflight setup_master setup_workers versions tests cluster_check examples dataset train_report apps green dashboard)
STATE="$PROJECT/.run_all.state"
mkdir -p logs
LOG="$PROJECT/logs/run_all_$(date +%Y%m%dT%H%M%S).log"

usage() { sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --subnet) SUBNET="${2:?}"; shift 2;;      --workers) WORKERS="${2:?}"; shift 2;;
    --master-ip) MASTER_IP="${2:?}"; shift 2;; --local) MODE=local; shift;;
    --full) FULL=1; shift;;                   --time-budget) BUDGET="${2:?}"; shift 2;;
    --skip-tests) SKIP_TESTS=1; shift;;       --skip-apps) SKIP_APPS=1; shift;;
    --manual-workers) MANUAL=1; shift;;       --port) PORT="${2:?}"; shift 2;;
    --only) ONLY="${2:?}"; shift 2;;          --force) FORCE=1; shift;;
    --dry-run) DRY=1; shift;;                 -h|--help) usage 0;;
    *) echo "unknown option: $1" >&2; usage 2;;
  esac
done

# ------------------------------------------------------------------------------------------------ helpers
c_ok=$'\e[32m'; c_bad=$'\e[31m'; c_inf=$'\e[36m'; c_off=$'\e[0m'
say()  { printf '%s\n' "$*" | tee -a "$LOG"; }
info() { say "${c_inf}==> $*${c_off}"; }
ok()   { say "${c_ok}OK  $*${c_off}"; }
warn() { say "${c_inf}!!  $*${c_off}"; }
die()  { say "${c_bad}ERROR: $*${c_off}"; say "Log: $LOG"; exit 1; }
trap 'say "${c_bad}failed at line $LINENO (see $LOG). Fix the cause and re-run the same command: finished steps are skipped.${c_off}"' ERR
run()  { say "+ $*"; [ "$DRY" = 1 ] && return 0; "$@" 2>&1 | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }
done_step()   { grep -qx "$1" "$STATE" 2>/dev/null; }
mark_step()   { [ "$DRY" = 1 ] || echo "$1" >> "$STATE"; }
PY=".venv/bin/python"
hpcadv() { run env PYTHONPATH=src "$PY" -m hpcadvisor.cli "$@"; }

# ------------------------------------------------------------------------------------------------ steps
step_preflight() {
  [ "$(id -u)" -ne 0 ] || die "run as your normal user (not root); sudo is used where needed"
  grep -qi ubuntu /etc/os-release 2>/dev/null || die "Ubuntu 22.04/24.04 is required"
  command -v sudo >/dev/null || die "sudo is required"
  command -v python3 >/dev/null || die "python3 is missing"
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)' || die "Python >= 3.11 is required (tomllib)"
  if [ "$MODE" = cluster ]; then
    [ -n "$SUBNET" ]  || die "cluster mode needs --subnet (e.g. 192.168.1.0/24); or use --local"
    if [ -z "$WORKERS" ]; then   # default: the worker names declared in config/config.toml ([cluster] worker_nodes)
      WORKERS="$(sed -n 's/^worker_nodes *= *\[\(.*\)\].*/\1/p' config/config.toml | head -n 1 | tr -d '"' | tr ',' ' ' | xargs)"
      [ -z "$WORKERS" ] || say "no --workers given: using worker_nodes from config/config.toml: $WORKERS"
    fi
    [ -n "$WORKERS" ] || die "cluster mode needs --workers \"worknode1 worknode2 worknode3\"; or use --local"
    command -v sinfo >/dev/null && sinfo -h >/dev/null 2>&1 || \
      die "SLURM is not reachable (sinfo failed). Fix SLURM first (docs/05_SLURM_GUIDE.md, slurm/slurm.conf.template) or use --local"
    say "SLURM nodes:"; sinfo | tee -a "$LOG"
    sinfo -h -o '%T' | grep -qE 'idle|mix|alloc' || die "no usable SLURM node (all down/drained?): see 'sinfo -R'"
    [ -n "$MASTER_IP" ] || MASTER_IP="$(hostname -I | awk '{print $1}')"
    say "master address for the workers: $MASTER_IP ; project: $PROJECT"
    case "$PROJECT" in /home/*|/opt/*|/srv/*|/data/*|/mnt/*) ;; *) say "note: project path $PROJECT must be identical on all nodes";; esac
  fi
  ok "preflight"
}

step_setup_master() {
  if [ "$MODE" = local ]; then run bash scripts/setup_ubuntu.sh; else run bash scripts/setup_cluster_master.sh "$SUBNET"; fi
  [ "$DRY" = 1 ] || [ -x "$PY" ] || die "virtualenv was not created"
  # one persistent secret for the dashboard sessions
  [ -f .secret_key ] || { [ "$DRY" = 1 ] || (umask 077; python3 -c 'import secrets;print(secrets.token_hex(32))' > .secret_key); }
  ok "master ready"
}

step_setup_workers() {
  [ "$MODE" = cluster ] || { say "local mode: no workers"; return 0; }
  local w
  for w in $WORKERS; do
    if [ "$MANUAL" = 1 ]; then
      say "Run on $w:  scp $PROJECT/scripts/setup_cluster_worker.sh $w:/tmp/ && ssh -t $w 'bash /tmp/setup_cluster_worker.sh $MASTER_IP $PROJECT'"
      continue
    fi
    info "worker $w"
    run scp -o StrictHostKeyChecking=accept-new scripts/setup_cluster_worker.sh "$w:/tmp/" \
      || die "cannot reach $w by ssh. Set up ssh keys (ssh-copy-id $w) or use --manual-workers"
    run ssh -t "$w" "bash /tmp/setup_cluster_worker.sh '$MASTER_IP' '$PROJECT'" \
      || die "worker setup failed on $w (see output above)"
  done
  if [ "$MANUAL" = 1 ] && [ "$DRY" = 0 ] && [ -t 0 ]; then read -r -p "Press Enter when all workers have been set up... " _; fi
  ok "workers ready"
}

step_versions() {
  # the SAME compiler / MPI / SLURM / Python versions must run on the master and every worker
  info "Software versions identical on all nodes"
  if [ -z "${WORKERS:-}" ]; then warn "no workers given - nothing to compare"; return 0; fi
  bash scripts/sync_versions.sh --workers "$WORKERS" || warn "versions differ on some node (see above) - run: bash scripts/sync_versions.sh"
}

step_tests() {
  [ "$SKIP_TESTS" = 0 ] || { say "tests skipped"; return 0; }
  run env PYTHONPATH=src HPCADV_SCHEDULER=local "$PY" -m pytest -q -x || die "automated tests failed: do not continue with a broken installation"
  ok "tests passed"
}

step_cluster_check() {
  [ "$MODE" = cluster ] || { say "local mode: no cluster check"; return 0; }
  hpcadv cluster-info
  hpcadv check-cluster || die "cluster check failed: read the message above (shared directory, MPI launcher, firewall); docs/10_CLUSTER_GUIDE.md section 3/8"
  ok "cluster verified (shared filesystem + real 1-node and 2-node MPI jobs)"
}

step_examples() {
  run make examples
  ok "example applications built"
}

latest_raw() { ls -1t data/raw/runs_"$1"_*.csv 2>/dev/null | head -n1 || true; }

step_dataset() {
  local prof args=() prev
  if [ "$MODE" = local ]; then
    prof=quick; args=(--profile quick --allow-oversubscribe)
  else
    prof=cluster; [ "$FULL" = 1 ] && prof=cluster_full
    args=(--profile "$prof" --mode slurm)
  fi
  [ -z "$BUDGET" ] || args+=(--time-budget "$BUDGET")
  prev="$(latest_raw "$prof")"
  [ -z "$prev" ] || [ "$FORCE" = 1 ] || { say "resuming unfinished collection: $prev"; args+=(--resume "$prev"); }
  info "measuring the benchmark matrix (profile $prof): this takes hours on a cluster; Ctrl-C is safe, re-run to resume"
  hpcadv collect "${args[@]}"
  # with a time budget the collection stops early: do not mark the step done so a re-run continues
  if [ -n "$BUDGET" ]; then say "time budget used: re-run the script to continue/finish the dataset (step stays open until a run completes without a budget)"; ONLY_PARTIAL=1; fi
  ok "dataset collected"
}

step_train_report() {
  hpcadv build-dataset
  hpcadv train
  hpcadv evaluate
  hpcadv report
  ok "models trained; accuracy printed above (also: reports/figures, dashboard > Models)"
}

step_apps() {
  [ "$SKIP_APPS" = 0 ] || { say "application profiling skipped"; return 0; }
  hpcadv app add examples/specs/*.json
  local a
  for a in stencil2d nbody montecarlo_pi fft_bench; do
    info "profiling $a (real runs, stops at the target accuracy)"
    hpcadv app profile "$a" || say "WARNING: profiling of $a did not finish cleanly (continuing; see 'hpcadv app list')"
  done
  hpcadv app list
  ok "any-application models"
}

step_green() {
  hpcadv green info
  hpcadv green jobs || true
  if [ "$MODE" = cluster ] && sacct -n -X -S now-1days >/dev/null 2>&1; then
    hpcadv green fetch --since "$(date -d '30 days ago' +%F)" --out sacct.csv \
      && hpcadv green report sacct.csv --csv carbon_per_user_day.csv || say "note: carbon report from sacct skipped"
  else
    say "note: SLURM accounting (slurmdbd) is not active: the carbon report covers only jobs run through the advisor (docs/12_GREEN_COMPUTING.md)"
  fi
  if grep -Eq '^carbon_intensity_g_per_kwh *= *700(\.0)? ' config/config.toml; then
    say "${c_bad}REMINDER: [green] carbon_intensity_g_per_kwh is still the 700 placeholder: set your grid value in config/config.toml${c_off}"
  fi
  ok "green computing"
}

step_dashboard() {
  if [ "$DRY" = 0 ] && [ -x ./hpcadv ]; then
    sudo ln -sf "$PWD/hpcadv" /usr/local/bin/hpcadv 2>/dev/null && ok "command 'hpcadv' installed (/usr/local/bin/hpcadv)" || say "could not link /usr/local/bin/hpcadv - use $PWD/hpcadv"
  fi
  local pidf=".dashboard.pid" url="http://127.0.0.1:$PORT"
  if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then say "dashboard already running (pid $(cat "$pidf"))"; else
    [ "$DRY" = 1 ] && { say "+ nohup $PY -m hpcadvisor.cli serve --port $PORT"; return 0; }
    HPCADV_SECRET_KEY="$(cat .secret_key)" PYTHONPATH=src nohup "$PY" -m hpcadvisor.cli serve --port "$PORT" >> logs/dashboard.log 2>&1 &
    echo $! > "$pidf"
    local i; for i in $(seq 1 30); do curl -fs -o /dev/null "$url/" && break; sleep 1; done
    curl -fs -o /dev/null "$url/" || die "dashboard did not start: see logs/dashboard.log"
  fi
  ok "dashboard running on the master at $url"
  say "From your laptop:  ssh -L $PORT:127.0.0.1:$PORT $(id -un)@$(hostname -f 2>/dev/null || hostname)   then open $url"
  say "Pages: Applications, Jobs, SLURM history, Green (carbon), Models, Performance.   Stop: kill \$(cat $PROJECT/$pidf)"
  say "The dashboard has no login: do not expose it on a network."
}

# ------------------------------------------------------------------------------------------------ main
say "HPC AI Advisor run_all  mode=$MODE  $(date)  log=$LOG"
ONLY_PARTIAL=0
for s in "${STEPS[@]}"; do
  [ -z "$ONLY" ] || [ "$ONLY" = "$s" ] || continue
  if [ "$s" != preflight ] && [ "$s" != dashboard ] && [ "$FORCE" = 0 ] && [ -z "$ONLY" ] && done_step "$s"; then
    say "-- skip $s (already done; --force to repeat)"; continue
  fi
  info "STEP $s"
  "step_$s"
  if [ "$s" != preflight ] && [ "$s" != dashboard ] && ! { [ "$s" = dataset ] && [ "$ONLY_PARTIAL" = 1 ]; }; then mark_step "$s"; fi
  [ "$ONLY_PARTIAL" = 1 ] && [ "$s" = dataset ] && { say "stopping after the partial dataset (time budget). Re-run to continue."; exit 0; }
done
ok "ALL DONE"
