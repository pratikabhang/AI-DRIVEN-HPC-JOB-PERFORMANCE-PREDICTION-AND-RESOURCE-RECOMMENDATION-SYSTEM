# HOW TO RUN (release 1.2)

Project guide: **Dr. Siddhivinayak Kulkarni** | Team: Akanksha Jadhao, Harshal Wasekar, Kaveri Jarhad, Pratik Abhang, Shubhangi Khavle

**Machines:** `masternode` (controller + dashboard) and `worknode1`, `worknode2`, `worknode3` (compute nodes).
**Complete step-by-step (prepare machines, ssh, SLURM, run, verify, troubleshooting): `docs/00_STEP_BY_STEP_SETUP.md`.**

## Short version (SLURM already works: `sinfo` shows worknode1-3)
Type on **masternode** as a normal user with sudo and passwordless ssh to the workers:
```bash
unzip hpc-ai-advisor-cluster-green_v1.2_FINAL.zip && cd hpc-ai-advisor-cluster
./run_all.sh --subnet 192.168.1.0/24 --workers "worknode1 worknode2 worknode3"
```
Use your own subnet. It installs the requirements, sets up the master and every worker the same way, makes all software versions identical, runs the tests, checks SLURM and MPI across the nodes,
collects data, trains the models and starts the dashboard. If it stops, run the same command again. One machine without SLURM: `./run_all.sh --local`.

| Where | What runs | You do |
|---|---|---|
| masternode | slurmctld, munge, NFS server, dashboard, code, database, models | everything |
| worknode1, worknode2, worknode3 | slurmd, munge, NFS client, Open MPI | nothing - SLURM starts the jobs there |
| your PC | browser | `ssh -L 5000:127.0.0.1:5000 <user>@masternode`, then open http://127.0.0.1:5000 |

## Every day (on masternode)
```bash
cd ~/hpc-ai-advisor-cluster && source .venv/bin/activate
hpcadv status               # SLURM ON/OFF, nodes connected
hpcadv doctor --cluster     # checks everything, incl. identical versions; prints the fix for each problem
hpcadv wizard               # predict first -> recommend -> run on SLURM -> actual vs predicted
make run                    # dashboard (port 5000, listens on 127.0.0.1)
```
(`hpcadv` is linked by `run_all.sh`; otherwise use `./hpcadv`.)

## If something is red
* Worker NOT CONNECTED: on it `sudo systemctl restart munge slurmd`; on masternode `sudo scontrol update nodename=<node> state=resume`.
* Versions differ: `bash scripts/sync_versions.sh`. Anything else: `hpcadv doctor --cluster` prints the fix for every failed check.
* Job stuck: open its job page - the diagnosis explains why.

More: `docs/13_HOW_TO_RUN.md`, `docs/10_CLUSTER_GUIDE.md`, `docs/14_DEPLOYMENT_AND_PRODUCTION.md`, `docs/15_COMMERCIAL_GUIDE.md`, `docs/16_SIX_WEEK_MILESTONES.md`, `documents/`, `latex/`.
