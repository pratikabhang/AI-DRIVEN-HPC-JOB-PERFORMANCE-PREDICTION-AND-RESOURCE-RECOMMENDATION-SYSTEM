# HPC AI Advisor - AI-driven HPC job performance prediction and resource recommendation

Predict -> Recommend -> Submit (SLURM) -> Run -> Measure -> Compare -> Improve. A complete, tested academic project (C-DAC HPC + AI):
C benchmarks (sequential, OpenMP, MPI), controlled dataset, runtime regression + job-risk classification (scikit-learn), constrained resource
recommendation, SLURM script generation/submission/monitoring, SQLite history, Flask dashboard + REST API, performance graphs, feedback loop with a safe retraining gate.

**Ubuntu only** (22.04 / 24.04 LTS). Runs on one machine **or on a SLURM cluster with a master and several worker nodes**
(multi-node MPI, per-node memory, topology read from `sinfo`) - see **`docs/10_CLUSTER_GUIDE.md`**.

## NEW in v1.2: modern animated dashboard, live cluster view, terminal tools, identical versions on all nodes
* **Modern dashboard** (sidebar, light/dark theme, smooth page and chart animations, live status chips): **SLURM ON/OFF** and **"3/3 nodes connected"** are shown on every page and refreshed every 8 s.
* **Cluster nodes page**: master + every worker with state, CPU/memory use, the jobs running on it, a real TCP check of each `slurmd`, a topology diagram and a *Run connectivity test* button (`srun` on every node).
* **Predict first, then run, then see the actual**: advisor -> prediction + risk + recommendation + scaling chart -> *Run* -> live job page (which node(s) ran it) -> actual vs predicted + error.
* **"Why is my job stuck?"**: every job page has an automatic diagnosis (pending reason in plain words, missing/disconnected nodes, impossible requests, long runtime, failure causes) with the action to take.
* **Downloads**: CSV/JSON/ZIP exports (history, jobs, actual-vs-predicted, models, dataset, cluster state) and per-job script / output / report.
* **Terminal**: `hpcadv status`, `hpcadv doctor [--cluster]`, `hpcadv versions [--cluster]`, `hpcadv wizard`, `hpcadv watch JOB`.
* **Same versions everywhere**: `bash scripts/sync_versions.sh` installs the master's exact compiler/MPI/SLURM/munge/Python package versions on every worker (also a `run_all.sh` step); `hpcadv doctor --cluster` verifies it.
* **Production**: `deploy/install.sh` (systemd service, pinned venv), nginx TLS config, nightly backup, Dockerfile - see `docs/14_DEPLOYMENT_AND_PRODUCTION.md`; commercial notes in `docs/15_COMMERCIAL_GUIDE.md`.
* **Step-by-step setup and first run (masternode, worknode1-3): `docs/00_STEP_BY_STEP_SETUP.md`**; short guide `HOW_TO_RUN.md`; which node does what: `docs/13_HOW_TO_RUN.md`.

## One-command run
`./run_all.sh --subnet 192.168.1.0/24 --workers "worker1 worker2 worker3"` (cluster, run on the master) or `./run_all.sh --local` (single machine): setup, tests, cluster check, dataset, training, apps, green report, dashboard. `./run_all.sh --help`.

## NEW: green computing (energy & carbon per job)
Integrates the Green Algorithms method (see `NOTICE`): every recommendation shows energy and CO2e, goal `greenest` minimises the footprint,
finished jobs show predicted vs actual carbon, and `hpcadv green report` aggregates SLURM history per user / day / application
(failed jobs included). Dashboard: **Green** tab. Set `[green]` in `config/config.toml` first (esp. `carbon_intensity_g_per_kwh`). See `docs/12_GREEN_COMPUTING.md`.

## NEW: works for ANY application (not only matrix multiplication)
Register any command-line program with a small JSON spec; the advisor **profiles** it with real runs (cost-aware, stops at the target accuracy),
learns runtime and memory, predicts with calibrated 90 % intervals and a confidence level, recommends cores / nodes / memory / wall time, generates and submits the
SLURM script, tracks prediction vs actual and retrains behind a promotion gate. It can also analyse your **SLURM accounting history** and tell you where
time, memory and cores are over- or under-requested. See **`docs/11_ANY_APPLICATION_GUIDE.md`**.
```bash
make examples && make apps-register          # example programs: stencil, Monte-Carlo, N-body (C/OpenMP), FFT (Python)
make apps-profile APP=nbody                  # real runs -> trained model
hpcadv app recommend nbody bodies=6000 steps=40 --all
make run                                     # dashboard -> Applications / SLURM history
```

## Quick start on a cluster (1 master + 3 workers)
```bash
bash scripts/setup_cluster_master.sh <cluster-subnet>            # on the master: packages, NFS export, venv, build, DB
bash /tmp/setup_cluster_worker.sh <master-ip> <project-path>     # on every worker (copy the script first)
source .venv/bin/activate && make cluster-check                  # shared FS + real 1-node / 2-node MPI test jobs
make cluster-pipeline                                            # measure on YOUR cluster -> train -> evaluate -> report
make run                                                         # dashboard (use an SSH tunnel from your laptop)
```

## Quick start on a single machine

## Quick start (very basic steps)
```bash
unzip hpc-ai-advisor_final.zip -d hpc-ai-advisor && cd hpc-ai-advisor
bash scripts/setup_ubuntu.sh        # packages + venv + build + database   (docs/02_INSTALL_UBUNTU.md)
source .venv/bin/activate
make dataset-quick                  # real benchmark runs (~8 min)        -> data/raw/runs_quick_*.csv
make dataset && make train          # clean + label + train + register
make report                         # graphs                              -> reports/figures
make run                            # dashboard: http://127.0.0.1:5000
make test                           # 249 automated tests (incl. 35 green-computing tests; real-SLURM/MPI ones skip automatically without a cluster) (3 real-SLURM tests skip automatically if no SLURM controller runs)
```
Optional single-node scheduler: `make slurm-setup`; `config.toml` now defaults to `[scheduler] mode = "slurm"` - use `HPCADV_SCHEDULER=local` for a machine without SLURM.

## What is in the box
| Path | Purpose |
|---|---|
| `benchmarks/` | C sources: `sequential/`, `openmp/`, `mpi/`, `cuda_optional/` (unverified), shared `common/matgen.h`, Makefile |
| `src/hpcadvisor/` | Python package: `collect`, `runner`, `dataset`, `features`, `models`, `predict`, `recommend`, `slurm`, `scheduler`, `jobs`, `feedback`, `database`, `analysis`, `web/`, `cli` |
| `templates/`, `static/` | Flask pages, CSS, JS, generated plots |
| `config/config.toml` | every limit, path and policy (one file) |
| `database/migrations/` | SQLite schema (versioned) |
| `data/raw`, `data/processed`, `data/sample`, `data/slurm_demo` | measured CSVs (append-only), cleaned dataset + validation report, SYNTHETIC sample, real SLURM-mode sample |
| `artifacts/models/` | versioned model files + metadata JSON + out-of-fold predictions |
| `scripts/` | `setup_cluster_master.sh`, `setup_cluster_worker.sh`, `setup_ubuntu.sh`, `setup_slurm_single_node.sh`, `check_env.sh`, `acceptance_check.py`, `measure_overhead.py`, `package_zip.sh` |
| `tests/` | 172 pytest tests (`test_cluster.py` = cluster topology, placement, scripts, matrix) |
| `slurm/` | `slurm.conf` / `cgroup.conf` templates for 1 master + 3 workers |
| `legacy_1vcpu_results/` | archived data, models, figures of the original 1-vCPU VM (reference only - never mix into cluster data) |
| `docs/` | requirements/plan, install, architecture, dataset+models, SLURM, API, testing+traceability, troubleshooting, demo+viva |
| `reports/` | figures, tables, acceptance report, test results, overhead; the DOCX/PDF reports are delivered next to this ZIP and copied to `reports/` |
| `presentation/` | editable PPTX + PDF |
| `paper/` | 5-page IEEE-style research paper (DOCX + PDF) with the measured results and threats to validity |

## Honest status of the ARCHIVED results (`legacy_1vcpu_results/`; measured on the original build machine: Ubuntu 24.04, **1 vCPU**, 3.9 GB RAM, no GPU, SLURM 23.11 single node without slurmdbd). Your own cluster numbers come from `make cluster-pipeline`.)
* 318 measured runs (241 success / 41 timeout / 36 out-of-memory); 30 further runs (18 measured + 12 warm-up, each with its own job id) through real `sbatch --wait` (`data/slurm_demo`).
* Runtime model: log-linear regression, grouped-CV MAPE 12.8 %, extrapolation MAPE 14.7 %, **fixed-validation MAPE 20.9 %** (target 15 % not met there; MAE 3 ms).
* Risk model: Random Forest, CV recall 0.93, precision 0.96, F1 0.95 - failures come from deliberate sweeps, so real-world generalisation is untested; scores are not calibrated.
* Multi-worker rows are **oversubscribed** on 1 vCPU: no scaling conclusions. Re-run `make dataset-full` on >= 8 cores for real scaling.
* CUDA source provided but **never compiled/run** (no GPU); OpenVINO not implemented.
* `sacct` accounting needs slurmdbd (documented, not enabled in the sandbox); the advisor falls back to `scontrol` + program output + `/usr/bin/time`.
Details: `reports/acceptance_report.md`, `docs/07_TESTING_AND_TRACEABILITY.md`.

## Project guide and team
**Project guide: Dr. Siddhivinayak Kulkarni**

| Sr | Member | PRN | E-mail | Role |
|---|---|---|---|---|
| 1 | Akanksha Jadhao | 260740150004 | akankshajadhao98@gmail.com | Team Member |
| 2 | Harshal Wasekar | 260740150011 | harshalwasekar98849@gmail.com | Team Member |
| 3 | Kaveri Jarhad | 260740150012 | kaverijarhad2004@gmail.com | Team Member |
| 4 | Pratik Abhang | 260740150018 | pratiksunilabhang@gmail.com | Team Member |
| 5 | Shubhangi Khavle | 260740150025 | shubhangikhavle13@gmail.com | Team Member |

Repository: https://github.com/pratikabhang/CDAC-ACC-HPC-AI-PROJECT

License: MIT (see `LICENSE`).

## Documents (guide: Dr. Siddhivinayak Kulkarni)
`documents/` - final report (DOCX + PDF), research paper, presentation, viva and presentation preparation guide, **six-week milestone plan** (`docs/16_SIX_WEEK_MILESTONES.md`). `latex/` - the same documents as LaTeX sources with compiled PDFs
(`make` in that folder). `docs/build_scripts/` regenerates them (`make_facts.py`, then the `build_*.js` scripts). `screenshots/` - real screenshots of the dashboard taken from real SLURM jobs on an emulated
master + 3 workers (`python scripts/take_screenshots.py`).
