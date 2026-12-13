> **Cluster with master + worker nodes?** Use `scripts/setup_cluster_master.sh` / `setup_cluster_worker.sh` and follow `10_CLUSTER_GUIDE.md`; this file describes a single machine.

# 02 - Ubuntu setup from zero (very basic steps)

Supported: **Ubuntu 24.04 LTS (preferred)** or 22.04 LTS. Everything below is run in a terminal (`Ctrl+Alt+T`).
Do **not** use Windows/macOS instructions - use a real Ubuntu machine or an Ubuntu VM (VirtualBox/VMware, 4 cores + 8 GB RAM recommended).

## Step 0 - look at your machine
```bash
cat /etc/os-release | head -n 4        # Ubuntu version (want 22.04 or 24.04)
uname -r                               # kernel
lscpu | grep -E 'Model name|^CPU\(s\)|Core|Socket'   # cores
free -h; df -h .                       # RAM and disk
nvidia-smi -L || echo "no GPU (fine)"  # optional GPU
sudo -n true && echo "sudo OK"         # do you have sudo?
```
## Step 1 - one command for everything
```bash
unzip hpc-ai-advisor_final.zip -d hpc-ai-advisor && cd hpc-ai-advisor
bash scripts/setup_ubuntu.sh           # asks for your sudo password once
```
It installs system packages, creates `.venv`, installs pinned Python packages, builds the C programs and creates the database.
## Step 2 - the same thing by hand (to understand it)
```bash
sudo apt update
sudo apt install -y build-essential git python3 python3-venv python3-pip sqlite3 time numactl openmpi-bin libopenmpi-dev slurm-wlm munge
python3 -m venv .venv && source .venv/bin/activate      # your own Python, separate from the system one
pip install -r requirements-dev.txt
make build           # gcc/mpicc -> build/bin/matmul_seq, matmul_omp, matmul_mpi
make init-db         # SQLite schema v1
make check           # expected last line: "environment OK"
```
## Step 3 - first run in 5 commands
```bash
make dataset-smoke   # ~1 min: first measurements
make dataset-quick   # ~8 min: full quick matrix (318 rows)   [on a 1-core VM use --allow-oversubscribe, already set]
make dataset && make train && make report
make run             # open http://127.0.0.1:5000
```
## Dependency table
| Dependency | Purpose | Version used / constraint | Install | Verify | Success looks like | Typical failure -> fix |
|---|---|---|---|---|---|---|
| build-essential (gcc, make) | compile C benchmarks | GCC 13.3 (>= 11 needed) | `sudo apt install build-essential` | `gcc --version` | prints a version | `gcc: command not found` -> install package; run `sudo apt update` first |
| OpenMP | shared-memory threads | built into gcc (`-fopenmp`, libgomp) | included | `echo '#include <omp.h>' \| gcc -fopenmp -x c -E - >/dev/null` | no error | `omp.h not found` -> `sudo apt install libgomp1 gcc` |
| Open MPI | MPI benchmark | 4.1.6 (4.x or MPICH 4.x) | `sudo apt install openmpi-bin libopenmpi-dev` | `mpicc --version; mpirun --version` | version printed | `mpicc: not found` -> install `libopenmpi-dev`; `not enough slots` -> add `--oversubscribe` (advisor does this only when needed) |
| SLURM + munge | scheduler | slurm-wlm 23.11.4 (>= 21.08) | `sudo apt install slurm-wlm munge` then `sudo bash scripts/setup_slurm_single_node.sh` | `sinfo`, `srun hostname` | node `idle`, hostname printed | node `down`/`unknown` -> `sudo scontrol update nodename=$(hostname -s) state=resume`; see `05_SLURM_GUIDE.md` |
| Python 3 + venv + pip | runtime | 3.12 (>= 3.10) | `sudo apt install python3 python3-venv python3-pip` | `python3 -m venv .venv` | `.venv/` created | `ensurepip is not available` -> install `python3-venv` |
| Flask | web dashboard/API | 3.1.3 | `pip install -r requirements.txt` | `python -c "import flask"` | no error | `ModuleNotFoundError` -> activate the venv |
| pandas / NumPy | data handling | 3.0.2 / 2.4.4 | same | `python -c "import pandas"` | no error | version conflicts -> use a fresh venv, never `sudo pip` |
| scikit-learn | ML models | 1.8.0 | same | `python -c "import sklearn"` | no error | loading a model saved with another version warns -> retrain (`make train`) |
| joblib | model persistence | 1.5.3 | same | import | no error | - |
| matplotlib | graphs (Agg backend, headless) | 3.10.8 | same | import | PNGs in `reports/figures` | `Matplotlib backend` errors -> already forced to `Agg` |
| SQLite 3 | job history database | system 3.45 (Python `sqlite3`) | `sudo apt install sqlite3` | `sqlite3 --version` | version printed | `database is locked` -> close other writers; WAL mode is on |
| pytest, ruff | tests, lint | latest | `pip install -r requirements-dev.txt` | `make test`, `make lint` | `144 passed`, `All checks passed!` | - |
| /usr/bin/time, util-linux `prlimit` | peak memory, memory-limit emulation | system | `sudo apt install time` | `/usr/bin/time -V` | version | peak RSS falls back to `wait4` (less exact) |
| numactl (optional) | NUMA layout record | system | `sudo apt install numactl` | `numactl --hardware` | node list | - |
| CUDA toolkit (optional) | CUDA benchmark | NVIDIA driver + CUDA 12.x | NVIDIA instructions | `nvidia-smi`, `nvcc --version` | GPU listed | no GPU -> skip; the advisor never claims GPU runs |

Security practices used: official Ubuntu repositories only, pinned Python versions, venv (never `sudo pip`), no secrets in Git (`.env.example`),
web app binds to `127.0.0.1`, runs as a normal user, SLURM commands are allow-listed and called without a shell.
