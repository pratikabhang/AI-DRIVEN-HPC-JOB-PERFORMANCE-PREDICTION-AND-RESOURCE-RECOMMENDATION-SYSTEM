# 13 - How to run, and on which node

> The complete step-by-step setup (machines, ssh, SLURM, first run, verification, troubleshooting) is in **`00_STEP_BY_STEP_SETUP.md`**. Machines: `masternode`, `worknode1`, `worknode2`, `worknode3`.

**Project guide:** Dr. Siddhivinayak Kulkarni | **Team:** Akanksha Jadhao, Harshal Wasekar, Kaveri Jarhad, Pratik Abhang, Shubhangi Khavle

## 1. Which node does what

| Node | What runs there | What YOU do there |
|---|---|---|
| **masternode** (SLURM controller) | `slurmctld`, `munge`, NFS server for the shared project folder, **this dashboard** (`make run`), the project code, Python venv, compiler, SQLite database | **Everything**: run `./run_all.sh`, open the dashboard (through the ssh tunnel), use `hpcadv ...` commands, submit and watch jobs |
| **worknode1, worknode2, worknode3** (compute) | `slurmd`, `munge`, NFS client (the shared folder is mounted at the **same path**), Open MPI runtime, `time`, the compiled benchmark programs (through NFS) | **Nothing during normal use.** SLURM starts the jobs there. Only the one-time setup (done for you by `run_all.sh`) touches them |
| **your laptop / PC** | a web browser | `ssh -L 5000:127.0.0.1:5000 <user>@masternode`, then open `http://127.0.0.1:5000` (the dashboard listens on 127.0.0.1 and has no login) |

The Python application, the database and the machine-learning models exist **only on the master**. The workers only need the system packages and the shared folder.

## 2. One-time setup (fully automatic)

On the **masternode**, as a normal user with `sudo` and passwordless `ssh` to the workers:

```bash
unzip hpc-ai-advisor-cluster-green.zip && cd hpc-ai-advisor-cluster
./run_all.sh --subnet 192.168.1.0/24 --workers "worknode1 worknode2 worknode3"
```
`run_all.sh` does, in order: preflight -> set up the master -> set up every worker -> **make all software versions identical** -> run the tests -> check the cluster
(`srun` on all nodes, MPI across nodes) -> demo applications -> collect data and train -> report -> green computing -> start the dashboard. It can be re-run at any time; finished steps are skipped.
Single machine instead: `./run_all.sh --local`.

Details of every step: `docs/10_CLUSTER_GUIDE.md`. Add more worker nodes later: append the name to `--workers` (and to `[cluster] worker_nodes` in `config/config.toml`) and run `./run_all.sh` again.

## 3. Everyday use (on the masternode)

```bash
cd hpc-ai-advisor-cluster && source .venv/bin/activate
hpcadv status                 # SLURM ON/OFF, which nodes are connected, jobs, models
hpcadv doctor --cluster       # checks everything, including identical versions on all nodes; prints the fix for each problem
hpcadv wizard                 # guided: predict -> recommend -> run -> actual vs predicted   (add --yes for the defaults)
make run                      # dashboard on port 5000   (HPCADV_SCHEDULER=slurm for the real cluster)
```

### In the browser (after `ssh -L 5000:127.0.0.1:5000 <user>@masternode`: `http://127.0.0.1:5000`)
1. **Dashboard** - SLURM ON/OFF, nodes connected, jobs, prediction error.
2. **Job advisor** - enter application, size, cores -> **prediction first** (runtime, risk) -> recommendation + scaling chart -> **Run**.
3. **Job page** - live state, **which node(s) ran it**, automatic *"What is happening?"* diagnosis, then **actual vs predicted**. Buttons: script, output, report.
4. **Cluster nodes** - master + workers, connection state, CPU/memory, queue, *Run connectivity test*.
5. **My applications** - add your own program (JSON spec) -> experiments -> model -> advice. **Green computing** - energy and carbon per job.
6. **Downloads**, **Versions**, **Diagnostics**, **How to run**.

## 4. "My job is stuck" - what to check
1. Open the job page: the **diagnosis card** states the reason (e.g. *Waiting for free CPUs*, *a requested node is not available*, *needs 8 cores per node but the largest node has 4*).
2. Open **Cluster nodes**: a red node is not connected. On that node: `sudo systemctl restart munge slurmd` then (on the master) `sudo scontrol update nodename=<node> state=resume`.
3. Terminal: `hpcadv doctor --cluster` lists every failing check with the command that fixes it; `squeue`, `scontrol show job <id>`, `/var/log/slurm/*.log` for details.

## 5. "Why is the prediction / recommendation like this?"
Every prediction shows its **source** (trained model, baseline, or labelled fallback formula) and warnings (size outside the training range, node count not in the training data, synthetic model).
The recommendation page lists **all candidates, why each was kept or excluded** (cores per node, memory per node, nodes available) and the generated SLURM script.
