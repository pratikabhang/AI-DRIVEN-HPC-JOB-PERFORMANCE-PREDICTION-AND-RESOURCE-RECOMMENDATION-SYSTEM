# 08 - Troubleshooting (symptom -> cause -> fix)

| Symptom | Likely cause | Fix |
|---|---|---|
| `E: Unable to locate package openmpi-bin` | package index old | `sudo apt update`; enable `universe` (`sudo add-apt-repository universe`) |
| `gcc: error: unrecognized option -fopenmp` / `omp.h: No such file` | GCC/libgomp missing | `sudo apt install build-essential libgomp1` |
| `mpicc: command not found` (make prints "MPI benchmark skipped") | MPI dev files missing | `sudo apt install openmpi-bin libopenmpi-dev`, then `make build` |
| `There are not enough slots available in the system` | more MPI ranks than cores | advisor adds `--oversubscribe` only for flagged experiments; manually: `mpirun --oversubscribe -np 4 ...` |
| `mpirun has detected an attempt to run as root` | running in a root container | use a normal user; containers only: export `OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` (the advisor does this automatically for root) |
| Only one thread used / no speedup | `OMP_NUM_THREADS` unset or cores < threads | `export OMP_NUM_THREADS=4`; check `nproc`; the result line prints the real thread count; flagged `oversubscribed` rows show no scaling by design |
| Timings fluctuate > 5 % | shared/virtual machine, turbo, other load | close other programs, run `--exclusive` in SLURM, use medians, raise repetitions |
| `sinfo`: `Unable to contact slurm controller` | slurmctld not running | `sudo systemctl status slurmctld`; look in `/var/log/slurm/slurmctld.log`; re-run `scripts/setup_slurm_single_node.sh` |
| `Invalid user for SlurmUser slurm` | config says `slurm` user that does not exist | script uses `SlurmUser=root`, or `sudo adduser --system slurm` |
| munge errors / `Protocol authentication error` | munge not running or key permissions | `sudo chown munge:munge /etc/munge/munge.key; sudo chmod 400 /etc/munge/munge.key; sudo systemctl restart munge; munge -n \| unmunge` |
| node `down` / `drain` / `unknown` | slurm.conf CPUs/RealMemory too high | compare with `slurmd -C`; `sudo scontrol update nodename=$(hostname -s) state=resume` |
| job stays `PENDING (Resources)` | requested more cores/memory than the node has | request <= `slurmd -C` values; the advisor refuses configurations above `max_cores/max_memory_gb` |
| `sacct: Slurm accounting storage is disabled` | no slurmdbd | expected in the basic setup; advisor falls back to `scontrol` + output file; enable accounting via `05_SLURM_GUIDE.md` section B |
| `sbatch: error: Invalid account/partition` | wrong values in config | set `[scheduler] partition/account` (letters, digits, `_ . -` only) |
| `Address already in use` (port 5000) | another service | `python -m hpcadvisor.cli serve --port 5050` or `ss -ltnp \| grep 5000` |
| `PermissionError` writing `jobs/` or `database/` | project dir owned by root | `sudo chown -R $USER:$USER .` (never run the web app with sudo) |
| `ModuleNotFoundError` | venv not active / wrong Python | `source .venv/bin/activate`; `pip install -r requirements.txt`; do not use `sudo pip` |
| pip conflict | mixed environments | `rm -rf .venv && make setup` |
| `DatasetError: missing columns [...]` | CSV edited or old format | regenerate with `hpcadv collect`; schema = `RAW_COLUMNS` in `dataset.py` |
| Anything about nodes, NFS, multi-node MPI, `RealMemory` | see the cluster section of `10_CLUSTER_GUIDE.md` (section 8) |
| `no raw CSV files` | collection not run | `make dataset-quick` (or `make dataset-smoke`) |
| `FileNotFoundError: model artifact missing` / "No trained runtime model" banner | models not trained or deleted | `make dataset && make train`; the advisor still answers with a labelled FALLBACK |
| scikit-learn `InconsistentVersionWarning` | model pickled with another version | `make train` again in this environment |
| `NOT TRAINED: class imbalance/insufficient failures` | fewer than 15 failed (or successful) runs | collect the risk sweeps (`make dataset-quick`); until then risk is a labelled HEURISTIC |
| `database is locked` | long writer holding the file | retry; WAL mode is on; avoid opening the DB in another tool while running |
| Out-of-memory kill of `matmul_*` | n too big for RAM | the advisor computes the need `3 n^2 8 B` (OpenMP) / `(p+4) n^2 8 B` (MPI); reduce n or processes |
| Every multi-worker run is slower than sequential | host has fewer physical cores than workers | check `make check` (physical cores); use `--allow-oversubscribe` only for pipeline tests |
| Graphs missing on `/performance` | report not generated | `make report` |
