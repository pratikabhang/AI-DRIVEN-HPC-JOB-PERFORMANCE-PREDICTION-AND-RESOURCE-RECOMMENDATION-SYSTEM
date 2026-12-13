# 10 - Running the advisor on a cluster (1 master + 3 workers)

This is the guide for a **SLURM cluster with one master (controller / login) node and three worker (compute) nodes**
(any number of workers works). The advisor itself runs on the **master**; the benchmark jobs run on the **workers**.

```
 laptop ──SSH tunnel──► MASTER: Flask dashboard + advisor + slurmctld + NFS server (project dir)
                          │ sbatch / squeue / scontrol / sacct
        ┌─────────────────┼─────────────────┐
     worker1           worker2           worker3      slurmd + the SAME project path mounted over NFS
   (seq / OpenMP: 1 node)   (MPI: 1..3 nodes)
```

## 0. What changed compared with the single-machine version
| Topic | Single machine | Cluster version |
|---|---|---|
| Hardware | `lscpu` of the machine | `sinfo` → nodes, cores/node, RAM/node (`config.toml [cluster]`, auto) |
| `matmul_seq`, `matmul_omp` | up to all cores | **one node only**: ≤ `cores_per_node` threads, memory ≤ one node |
| `matmul_mpi` | ranks on one host | ranks spread over **1…N nodes** (`--nodes`, `--ntasks-per-node`), up to all cluster cores |
| Memory | `--mem` = job total | SLURM `--mem` is **per node**: the total is converted (`cluster.per_node_memory_gb`) so the node holding rank 0 fits |
| Oversubscription | workers > host cores | OpenMP: threads > cores of one node; MPI: ranks > all cores (never recommended) |
| Features / models | `log_workers`, `oversub_ratio` | + `log_nodes` (inter-node cost); `nodes` column in the dataset |
| Peak memory of MPI | launcher only | `/usr/bin/time` wraps **every rank**, maximum is stored |
| Short limits (OOM / TIMEOUT sweeps) | prlimit / kill locally | emulated *inside the SLURM job* (`prlimit`, `timeout` + `SOFTLIMIT` marker) because SLURM walls are whole minutes |
| Launch of MPI | `mpirun -np` | `mpi_launcher` = `mpirun` \| `srun` \| `mpirun_hostfile` (tested by `make cluster-check`) |
| Dataset | `quick` profile, oversubscribed | `cluster` profile: sizes 256–4096, workers derived from the topology, `--exclusive` nodes |
| Models shipped | trained on 1 vCPU | **none** – you train on your own cluster (`legacy_1vcpu_results/` keeps the old files for reference) |

## 1. Prerequisites (check before starting)
1. `sinfo` on the master lists the three workers as `idle`; `srun -N3 hostname` prints three host names.
2. `slurm.conf` has **`RealMemory=<MB>`** for every node (the advisor reads it). `SelectTypeParameters=CR_Core_Memory`
   is recommended so that `--mem` is honoured (`slurm/slurm.conf.template`, `slurm/cgroup.conf.template`).
3. Ubuntu 22.04/24.04 on all machines, the same user name on all of them, sudo rights for the setup scripts.
4. Same Open MPI version everywhere (`mpirun --version`).

## 2. Setup (about 15 minutes)
**Master** (as your normal user; the argument is the subnet of the cluster network):
```bash
unzip hpc-ai-advisor_cluster.zip && cd hpc-ai-advisor        # put it somewhere identical on all nodes, e.g. /home/<user>/hpc-ai-advisor or /opt/hpc-ai-advisor
bash scripts/setup_cluster_master.sh 192.168.1.0/24        # packages, NFS export of THIS directory, venv, build, database
source .venv/bin/activate
```
**Every worker** (the project is not mounted yet, so copy the script first):
```bash
scp scripts/setup_cluster_worker.sh worker1:/tmp/
ssh worker1 'bash /tmp/setup_cluster_worker.sh <master-ip> /home/<user>/hpc-ai-advisor'   # same absolute path as on the master
```
This installs `openmpi-bin libgomp1 time nfs-common` and mounts `master:<project>` at the same path. The benchmark
binaries are compiled **once on the master without `-march=native`**, so every node can run them.

If your nodes already share a directory (e.g. `/home` over NFS), skip the NFS parts and just clone/unzip the project there.

## 3. Verify everything – `make cluster-check`
```bash
make cluster-info        # detected topology as JSON: nodes, cores_per_node, node_memory_gb ...
make cluster-check       # real tests; stops at the first infrastructure problem and says what to fix
```
`cluster-check` verifies on **every** node: the three binaries, the `jobs/` directory, `/usr/bin/time`, `mpirun`; then
runs real `sbatch --wait` jobs (sequential, OpenMP, 2-rank MPI) and a **2-node MPI job with each launcher**
(`mpirun`, `srun`, `mpirun_hostfile`). If the configured launcher does not work it tells you which one to set:
```toml
[execution]
mpi_launcher = "srun"        # or "mpirun" / "mpirun_hostfile"
srun_mpi_flag = "pmix"       # srun only; see `srun --mpi=list`
mpi_extra_args = ["--mca", "btl_tcp_if_include", "eth0"]   # optional: choose the cluster NIC for Open MPI
```
Typical fixes: `mpirun_hostfile` needs passwordless SSH between all nodes (`ssh-keygen`, `ssh-copy-id` to every node);
`srun --mpi=pmix` needs a Slurm built with PMIx; plain `mpirun` needs Open MPI built with Slurm support
(`ompi_info | grep -i slurm`).

## 4. Build your dataset, models and reports – `make cluster-pipeline`
```bash
make cluster-pipeline    # build → cluster-check → cluster-dataset → dataset → train → evaluate → report
# or step by step:
make cluster-dataset     # measures the matrix through sbatch (resume-able: python -m hpcadvisor.cli collect --profile cluster --resume data/raw/runs_cluster_<stamp>.csv)
make dataset && make train && make evaluate && make report
```
* The matrix is derived from the topology. For 3 × 4 cores, e.g.: OpenMP 1/2/4 threads, MPI 1/2/4/8/12 ranks (1, 1, 1, 2, 3 nodes),
  8 sizes (256 … 4096), 3 repetitions + 1 warm-up each, plus memory-limit and time-limit failure sweeps. Configurations that
  do not fit a node's memory are skipped, never submitted.
* Duration: plan **a few hours** for the `cluster` profile on 3 small nodes (jobs run one after another on exclusive nodes to
  keep timings clean). Use `--time-budget 3600` to collect in 1-hour chunks and `--resume` to continue.
* Scaling plots (`make report`) are now **real**: runs are no longer oversubscribed (`oversubscribed = 0` unless you force it).
* `cluster_full` (`make cluster-dataset-full`) adds n up to 10 000.
* The risk model needs ≥ 15 failures: the memory/time sweeps provide them (check `validation_report.json`).

## 5. Use the advisor
```bash
make run                      # http://127.0.0.1:5000 on the master
ssh -L 5000:127.0.0.1:5000 <user>@<master>      # from your laptop, then open http://127.0.0.1:5000
```
The dashboard is unauthenticated: **do not expose it on a network** (`make run-cluster` binds `0.0.0.0` for trusted private
networks only). Advisor → *Predict & recommend* → candidates now show `cores`, **`nodes`** and per-node memory; *Submit* sends a real
`sbatch` job; *Actual vs predicted* shows the error. CLI: `python -m hpcadvisor.cli recommend --app matmul_mpi --size 4096 --auto-impl`.

## 6. Configuration reference (`config/config.toml`)
| Key | Meaning |
|---|---|
| `[scheduler] mode` | `slurm` for the cluster (default now) |
| `[scheduler] partition / account / qos` | passed to every `sbatch` |
| `[cluster] enabled` | `auto` (cluster when mode = slurm), `true`, `false` |
| `[cluster] nodes / cores_per_node / node_memory_gb` | `0` = from `sinfo`; set all three to run without a reachable `sinfo` |
| `[cluster] node_memory_fraction` | share of a node's RAM the advisor may request (0.85) |
| `[cluster] placement` | `pack` (fill nodes) or `spread` (one rank per node first) |
| `[cluster] exclusive_benchmarks` | whole nodes for dataset runs (clean timings) |
| `[hardware] max_cores / max_memory_gb` | cap the advisor below the real cluster size (0 = all) |
| `[execution] mpi_launcher, srun_mpi_flag, mpi_extra_args, module_loads` | MPI launch details; `module_loads = ["openmpi/4.1.6"]` for module systems |
| `[recommendation] worker_candidates` | `"auto"` = 1,2,4,…,64 + whole nodes (4, 8, 12) + all cores |

## 7. Accounting (`sacct`, MaxRSS) – optional
Without `slurmdbd` the advisor uses `scontrol` (kept for `MinJobAge` = 600 s), the program's `RESULT` line and
`/usr/bin/time` (peak RSS **per rank**, maximum stored). For `sacct`, configure `slurmdbd` + MariaDB
(`05_SLURM_GUIDE.md`, section B) and set `AccountingStorageType=accounting_storage/slurmdbd`; no advisor change is needed.

## 8. Troubleshooting (cluster specific)
| Symptom | Cause → fix |
|---|---|
| `check-env`: "no cluster was detected … RealMemory is not set" | add `RealMemory=<MB>` to the `NodeName` lines (or set `[cluster] nodes/cores_per_node/node_memory_gb`) |
| `check-env`: "sinfo not found" / unreachable | run on the master, `scontrol ping`, munge running; `scheduler.mode = "slurm"` |
| `binary matmul_* not visible on every node` | the project directory is not mounted at the same path on that worker (`df -h <path>` on the worker; `sudo mount -a`) |
| job `FAILED`, output file missing | the `jobs/` directory is not writable/visible on the node (NFS `no_root_squash`, permissions `1777`) |
| MPI hangs or `ORTE … unable to reach` | firewall between nodes (`sudo ufw allow from <subnet>`), wrong NIC (`mpi_extra_args`), hostname resolution (`/etc/hosts` on all nodes) |
| `mpirun was unable to launch the specified application … ssh` | use `mpi_launcher = "srun"` or set up passwordless ssh and use `mpirun_hostfile` |
| `srun: error: Couldn't find the specified plugin name for mpi/pmix` | Slurm without PMIx: use `mpirun`, or `srun_mpi_flag = "pmi2"` / `"none"` |
| `Requested node configuration is not available` | job asks more cores/RAM per node than `slurm.conf` provides; check `slurmd -C` against `slurm.conf` |
| runs always `OUT_OF_MEMORY` with `memory_gb` just above need | `ConstrainRAMSpace=yes` counts page cache; raise `memory_safety_margin` or test with `make cluster-check` |
| one node `drain`/`down` | `sinfo -R`; `sudo scontrol update nodename=<n> state=resume`; restart the dashboard to re-detect the topology |
| timings noisy (spread > 5 %) | other jobs on the cluster; keep `exclusive_benchmarks = true`, use medians, add repetitions |
| heterogeneous workers | the smallest node defines `cores_per_node` / memory (warning in `check-env`); partition the cluster if nodes differ much |

## 9. What this guide does *not* claim
The code was validated by 172 automated tests and by executing the generated job scripts (including the emulated
TIMEOUT / OUT_OF_MEMORY paths) on a single machine **without SLURM or MPI**. The multi-node submission itself can only be
proven on your cluster: that is exactly what `make cluster-check` does. All accuracy numbers in the old report/paper belong to
the 1-vCPU VM; replace them with the numbers that `make evaluate` and `make report` produce on your cluster.


## Any application on the cluster
The cluster layer (topology, per-node memory, MPI launchers, exclusive nodes, emulated limits) is shared by the any-application subsystem:
profiling campaigns of your own programs run as real `sbatch --wait` jobs on the worker nodes. See `docs/11_ANY_APPLICATION_GUIDE.md`.


## Added in 1.2: live view, same versions, terminal check
* The dashboard page **Cluster nodes** shows every worker as *connected* or *NOT connected* (SLURM state **and** a real TCP check of `slurmd`), the jobs running on it and a **Run connectivity test** button.
* `hpcadv status` and `hpcadv doctor --cluster` give the same information in the terminal and exit with code 1 when something is wrong.
* `bash scripts/sync_versions.sh` makes the compiler / MPI / SLURM / munge / Python package versions identical on all nodes (it is also a step of `./run_all.sh`).
* `sudo bash scripts/emulate_cluster_one_host.sh` starts a controller and three emulated workers on ONE machine to try all of this before the real nodes exist.
