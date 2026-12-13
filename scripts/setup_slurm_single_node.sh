#!/usr/bin/env bash
# Configure and start a SINGLE-NODE SLURM (controller + compute on this machine) for development.
# Ubuntu 22.04/24.04. Needs sudo for /etc and service start. Safe to re-run.
#   sudo apt install -y slurm-wlm munge      (done by scripts/setup_ubuntu.sh)
#   sudo bash scripts/setup_slurm_single_node.sh
# Accounting: by default NO slurmdbd/MariaDB is configured (sacct is unavailable); the advisor then reads results
# from `scontrol show job`, the program's RESULT line and /usr/bin/time. For full sacct/MaxRSS see
# docs/SLURM_GUIDE.md (slurmdbd + MariaDB section) and re-run with ACCOUNTING=slurmdbd.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
command -v slurmd >/dev/null || { echo "slurm-wlm not installed: sudo apt install -y slurm-wlm munge"; exit 1; }

HOST="$(hostname -s)"
CPUS="$(slurmd -C | head -n1 | grep -o 'CPUs=[0-9]*' | cut -d= -f2)"
MEM="$(slurmd -C | head -n1 | grep -o 'RealMemory=[0-9]*' | cut -d= -f2)"
MEM=$(( MEM * 95 / 100 ))                                  # leave headroom for the OS
echo "Detected: host=$HOST CPUs=$CPUS RealMemory=${MEM}MB"

# --- munge authentication ---------------------------------------------------------------
[ -f /etc/munge/munge.key ] || { /usr/sbin/mungekey --create 2>/dev/null || create-munge-key; }
chown munge:munge /etc/munge/munge.key; chmod 400 /etc/munge/munge.key
mkdir -p /run/munge /var/lib/munge /var/log/munge && chown -R munge:munge /run/munge /var/lib/munge /var/log/munge
pgrep -x munged >/dev/null || { if command -v systemctl >/dev/null && systemctl is-system-running >/dev/null 2>&1; then systemctl enable --now munge; else runuser -u munge -- /usr/sbin/munged; fi; }
munge -n | unmunge >/dev/null && echo "munge OK"

# --- slurm.conf ---------------------------------------------------------------------------
mkdir -p /etc/slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm
if command -v systemctl >/dev/null && systemctl is-system-running >/dev/null 2>&1; then
  PROCTRACK="proctrack/cgroup"; TASK="task/cgroup,task/affinity"    # real memory enforcement (cgroup v2, see cgroup.conf)
else
  PROCTRACK="proctrack/linuxproc"; TASK="task/none"                   # containers without systemd/cgroup delegation
fi
cat > /etc/slurm/slurm.conf <<CONF
ClusterName=hpcdemo
SlurmctldHost=${HOST}
SlurmUser=root
SlurmdUser=root
AuthType=auth/munge
MpiDefault=none
ProctrackType=${PROCTRACK}
TaskPlugin=${TASK}
SchedulerType=sched/backfill
SelectType=select/cons_tres
SelectTypeParameters=CR_Core_Memory
JobAcctGatherType=jobacct_gather/linux
JobAcctGatherFrequency=1
AccountingStorageType=accounting_storage/none
JobCompType=jobcomp/none
MinJobAge=600
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldPidFile=/var/run/slurmctld.pid
SlurmdPidFile=/var/run/slurmd.pid
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
ReturnToService=2
NodeName=${HOST} NodeAddr=127.0.0.1 CPUs=${CPUS} RealMemory=${MEM} State=UNKNOWN
PartitionName=debug Nodes=${HOST} Default=YES MaxTime=INFINITE State=UP
CONF
cat > /etc/slurm/cgroup.conf <<'CONF'
CgroupPlugin=autodetect
ConstrainCores=yes
ConstrainRAMSpace=yes
ConstrainSwapSpace=yes
CONF
chmod 644 /etc/slurm/slurm.conf

# --- start daemons ------------------------------------------------------------------------
if command -v systemctl >/dev/null && systemctl is-system-running >/dev/null 2>&1; then
  systemctl enable --now slurmctld slurmd
  systemctl restart slurmctld slurmd
else
  pkill -x slurmctld 2>/dev/null || true; pkill -x slurmd 2>/dev/null || true; sleep 1
  slurmctld; sleep 2; slurmd
fi
sleep 3
scontrol update nodename="${HOST}" state=resume 2>/dev/null || true
sinfo
srun -N1 hostname && echo "SLURM single-node setup OK"
