> **Cluster (master + workers):** the multi-node setup, MPI launchers and verification are in `10_CLUSTER_GUIDE.md`; this file covers the single-node setup and `slurmdbd` accounting.

# 05 - SLURM integration guide

## A. Single-node SLURM on one Ubuntu machine (development)
```bash
sudo apt install -y slurm-wlm munge
sudo bash scripts/setup_slurm_single_node.sh      # reads `slurmd -C`, writes /etc/slurm/slurm.conf, starts munge, slurmctld, slurmd
sinfo                                              # node state must be idle
srun hostname                                      # prints the host name
sbatch --wrap "hostname"; squeue; scontrol show job 1
```
What the script configures: `ClusterName=hpcdemo`, `SlurmctldHost=<host>`, `SelectType=select/cons_tres`, `SelectTypeParameters=CR_Core_Memory`,
`JobAcctGatherType=jobacct_gather/linux`, node line from `slurmd -C`, partition `debug`. With systemd it uses `proctrack/cgroup` and `task/cgroup` (real memory limits, see `cgroup.conf`
with `ConstrainRAMSpace=yes`); in containers without systemd it falls back to `proctrack/linuxproc` + `task/none` (what was used for verification here - memory is **not** enforced).

## B. Accounting for `sacct` (MaxRSS, CPUTime) - optional, needs MariaDB
```bash
sudo apt install -y mariadb-server slurmdbd
sudo mysql -e "CREATE DATABASE slurm_acct_db; CREATE USER 'slurm'@'localhost' IDENTIFIED BY '<strong-password>'; GRANT ALL ON slurm_acct_db.* TO 'slurm'@'localhost';"
# /etc/slurm/slurmdbd.conf (chmod 600, owner slurm): DbdHost, SlurmUser=slurm, StorageType=accounting_storage/mysql, StorageUser=slurm, StoragePass=<same password>
# /etc/slurm/slurm.conf: AccountingStorageType=accounting_storage/slurmdbd, AccountingStorageHost=localhost
sudo systemctl enable --now slurmdbd && sudo systemctl restart slurmctld
sudo sacctmgr -i add cluster hpcdemo && sudo sacctmgr -i add account default Description=d Organization=o && sudo sacctmgr -i add user $USER account=default
sacct -j <ID> --format=JobID,State,ExitCode,AllocCPUS,Elapsed,CPUTime,MaxRSS,ReqMem
```
Never commit the database password. **Not enabled in the build sandbox**: the advisor therefore reads results from `sacct` when available, otherwise from `scontrol show job`
(finished jobs stay visible for `MinJobAge` = 600 s), the program's own `RESULT,...` line and the `/usr/bin/time` line in the job output (`measurement_source` records which).

## C. How the advisor uses SLURM
| Step | Command (always list arguments, never a shell) | Code |
|---|---|---|
| generate script from validated numbers | template in `slurm.py` | `render_script` |
| submit | `sbatch --parsable job.sh` (dataset collection: `sbatch --wait --parsable`) | `SlurmScheduler.submit` |
| monitor | `squeue -j ID -h -o %T` | `SlurmScheduler.state` |
| accounting | `sacct -j ID -P -n --format=...`, fallback `scontrol show job -o ID` | `SlurmScheduler.accounting` |
| cancel | `scancel ID` | `SlurmScheduler.cancel` |
| outputs | `jobs/hpcadv_<app>_<ID>.out` (RESULT line, TIMEV line) | `outcome_from_slurm` |
Generated OpenMP script: `--ntasks=1 --cpus-per-task=T --mem=<MiB>M --time=HH:MM:SS`, `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`.
MPI script: `--ntasks=P --cpus-per-task=1`, `mpirun -np "$SLURM_NTASKS" ./matmul_mpi N`. Wall time is rounded **up** to whole minutes.

## D. Switching modes
`config/config.toml` -> `[scheduler] mode = "slurm" | "local" | "mock" | "disabled"` (or `HPCADV_SCHEDULER=slurm`). In `slurm` mode the app refuses to submit when `sbatch` is missing.
Poll unfinished jobs without the browser: `python -m hpcadvisor.cli monitor`.

## E. Connecting to an authorised institutional cluster later (no access assumed now)
1. Obtain an account and read the site rules (some clusters forbid web services on login nodes - ask for an Open OnDemand / compute-node allocation).
2. Clone the project in your home directory; use `module load gcc openmpi` (names vary) then `make build`.
3. Edit `config.toml`: `[scheduler] partition = "<partition>"`, `account = "<account>"`, `[hardware] max_cores`/`max_memory_gb` = the limits of one node or your quota.
4. Run `make dataset-slurm`-style collection with `--profile full --mode slurm` **inside your allowed allocation** (use a small profile first; respect fair-share).
5. Memory limits are enforced by the site's cgroups: OOM rows then come from real `OUT_OF_MEMORY` states and `sacct MaxRSS` is available.
6. Retrain; models are valid only for that cluster's hardware. Never run as root; keep the Flask app bound to localhost (use SSH port forwarding: `ssh -L 5000:127.0.0.1:5000 login-node`).
