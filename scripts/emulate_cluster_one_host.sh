#!/usr/bin/env bash
# TESTING / DEMO ONLY: emulate "masternode + worknode1..N" on ONE Ubuntu machine (one slurmctld + N slurmd on different ports), so the cluster
# features (node connection status, multi-node jobs, version check) can be tried before the real machines exist.  Needs root and the packages
# slurm-wlm, munge, openmpi-bin.      sudo bash scripts/emulate_cluster_one_host.sh [CPUS_PER_NODE] [MEM_MB] [NUM_WORKERS]
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
CPUS="${1:-1}"; MEM="${2:-1000}"; NW="${3:-3}"; MASTER="$(hostname -s)"
[[ "$CPUS" =~ ^[0-9]+$ && "$MEM" =~ ^[0-9]+$ && "$NW" =~ ^[0-9]+$ ]] || { echo "numbers expected"; exit 1; }
NAMES=""; for i in $(seq 1 "$NW"); do NAMES="${NAMES}worknode$i,"; done; NAMES="${NAMES%,}"
grep -q "worknode1" /etc/hosts || echo "127.0.0.1 $(echo "$NAMES" | tr ',' ' ')" >> /etc/hosts
pkill -x slurmd 2>/dev/null || true; pkill -x slurmctld 2>/dev/null || true; sleep 1
[ -f /etc/munge/munge.key ] || /usr/sbin/mungekey --create
mkdir -p /run/munge /var/lib/munge /var/log/munge /var/spool/slurmctld /var/log/slurm /etc/slurm
chown munge:munge /etc/munge/munge.key; chmod 400 /etc/munge/munge.key; chown -R munge:munge /run/munge /var/lib/munge /var/log/munge
for i in $(seq 1 "$NW"); do mkdir -p "/var/spool/slurmd/worknode$i"; done
pgrep -x munged >/dev/null || runuser -u munge -- /usr/sbin/munged
rm -rf /var/spool/slurmctld/*
{
  cat <<CONF
ClusterName=hpccluster
SlurmctldHost=$MASTER
SlurmUser=root
SlurmdUser=root
AuthType=auth/munge
MpiDefault=none
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SchedulerType=sched/backfill
SelectType=select/cons_tres
SelectTypeParameters=CR_Core_Memory
JobAcctGatherType=jobacct_gather/linux
AccountingStorageType=accounting_storage/none
JobCompType=jobcomp/none
MinJobAge=600
ReturnToService=2
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd/%n
SlurmctldPidFile=/var/run/slurmctld.pid
SlurmdPidFile=/var/run/slurmd-%n.pid
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd-%n.log
CONF
  for i in $(seq 1 "$NW"); do echo "NodeName=worknode$i NodeAddr=127.0.0.1 Port=$((6817 + i)) CPUs=$CPUS RealMemory=$MEM State=UNKNOWN"; done
  echo "PartitionName=compute Nodes=$NAMES Default=YES MaxTime=INFINITE State=UP"
} > /etc/slurm/slurm.conf
slurmctld; sleep 3
for i in $(seq 1 "$NW"); do slurmd -N "worknode$i"; done
sleep 4; scontrol update nodename="$NAMES" state=resume 2>/dev/null || true; sleep 1
sinfo; timeout 60 srun -N"$NW" --ntasks="$NW" bash -c 'echo "task on $SLURMD_NODENAME"' | sort
echo "Emulated cluster ready: controller '$MASTER', nodes $NAMES (all on this machine)."
