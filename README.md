<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:1D4ED8,100:06B6D4&height=190&section=header&text=AI%20%2B%20HPC&fontSize=48&fontColor=FFFFFF&fontAlignY=38&desc=Intelligent%20Job%20Analysis%20%7C%20Performance%20Prediction%20%7C%20Resource%20Optimization&descAlignY=62&descSize=14" alt="AI-Driven HPC Project Banner" width="100%">
</p>

# AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System

<p align="center">
  <strong>Artificial Intelligence | Machine Learning | High-Performance Computing | Slurm | Linux</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-High%20Performance%20Computing-2563EB?style=for-the-badge" alt="HPC">
  <img src="https://img.shields.io/badge/AI-Machine%20Learning-7C3AED?style=for-the-badge" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Workload%20Manager-Slurm-0891B2?style=for-the-badge" alt="Slurm">
  <img src="https://img.shields.io/badge/OS-Ubuntu-E95420?style=for-the-badge&logo=ubuntu&logoColor=white" alt="Ubuntu">
</p>

<p align="center">
  <a href="https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM">
    <img src="https://img.shields.io/badge/GitHub-Project%20Repository-181717?style=flat&logo=github" alt="GitHub Repository">
  </a>
  <a href="https://www.gnu.org/software/bash/">
    <img src="https://img.shields.io/badge/Shell-Bash-4EAA25?style=flat&logo=gnubash&logoColor=white" alt="Bash">
  </a>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Language-Python-3776AB?style=flat&logo=python&logoColor=white" alt="Python">
  </a>
</p>

---

---


> **Consolidated project document** — merges the technical/project-design document and the HPC AI Advisor implementation README. The technical chapters below describe the system design; the implementation notes distinguish what the supplied project README reports as implemented, what is optional, and what remains unverified.

## Executive Summary

> **Rendering note:** The header artwork and badges are remotely generated image assets. They remain in the Markdown as supplied and require an internet connection to render. The technical design chapters are retained alongside the implementation evidence and limitations so that proposed components are not mistaken for verified implementation.


The project combines High-Performance Computing (HPC), Slurm workload management, benchmark execution, and machine learning to help users estimate job runtime and memory requirements before submission. It follows the operational loop:

**Predict → Recommend → Submit → Run → Measure → Compare → Improve**

The system collects workload measurements and Slurm job telemetry, preprocesses and engineers features, trains runtime and job-risk models, recommends resource configurations subject to cluster limits, generates Slurm job scripts, monitors execution, and compares predicted results with actual outcomes. The implementation README additionally describes a Flask dashboard and REST API, SQLite history, feedback-controlled retraining, cluster monitoring, application profiling, and energy/carbon reporting.

### Key project facts from the implementation README

- **Supported OS:** Ubuntu 22.04 / 24.04 LTS.
- **Execution modes:** single machine or a Slurm cluster with one master and multiple workers.
- **Implemented core stack reported:** Python, scikit-learn, C benchmark programs, Slurm integration, Flask, SQLite, and a dashboard.
- **Parallel workloads:** sequential C, OpenMP, and MPI benchmarks; optional CUDA source is supplied but is explicitly reported as uncompiled and untested.
- **Additional capabilities reported:** cluster topology and node checks, job diagnosis, CSV/JSON/ZIP exports, CLI utilities, green-computing estimates, application registration/profiling, and gated model promotion.
- **Primary workflow:** collect data → clean and label → train → predict → recommend → submit → monitor → compare → improve.

### Important accuracy and reconciliation notes

1. The implementation README reports **249 automated tests** in its quick-start instructions, but its repository inventory separately lists **172 pytest tests**. These are not the same count as currently documented; retain both claims only with this qualification until the latest test output or CI report confirms the definitive total.
2. The implementation README reports archived measurements from a **single 1-vCPU machine**. Its multi-worker rows are described as oversubscribed and must not be used to claim genuine multi-node scaling.
3. The archived runtime model reports grouped-CV MAPE **12.8%**, extrapolation MAPE **14.7%**, and fixed-validation MAPE **20.9%**. The stated 15% fixed-validation target was therefore **not met**.
4. The risk model's reported CV scores are based on deliberate failure sweeps; the README explicitly says real-world generalisation is untested and the scores are not calibrated.
5. CUDA is supplied as optional source but was not compiled or run; OpenVINO is stated to be unimplemented.
6. The technical design document lists a broad candidate technology stack (including Streamlit, FastAPI, PostgreSQL, MLflow, XGBoost, TensorFlow, and PyTorch). The implementation README identifies Flask, SQLite, and scikit-learn as the concrete core. The broader list should be read as proposed/optional technology, not proof that every component is present in the delivered implementation.
7. Two repository URLs appear in the source documents. Both are preserved in the repository section below; confirm which repository is canonical before publication.

---

## Implementation and Operations (from the HPC AI Advisor README)

Predict -> Recommend -> Submit (SLURM) -> Run -> Measure -> Compare -> Improve. A complete, tested academic project (C-DAC HPC + AI):
C benchmarks (sequential, OpenMP, MPI), controlled dataset, runtime regression + job-risk classification (scikit-learn), constrained resource
recommendation, SLURM script generation/submission/monitoring, SQLite history, Flask dashboard + REST API, performance graphs, feedback loop with a safe retraining gate.

**Ubuntu only** (22.04 / 24.04 LTS). Runs on one machine **or on a SLURM cluster with a master and several worker nodes**
(multi-node MPI, per-node memory, topology read from `sinfo`) - see **`docs/10_CLUSTER_GUIDE.md`**.

### NEW in v1.2: modern animated dashboard, live cluster view, terminal tools, identical versions on all nodes
* **Modern dashboard** (sidebar, light/dark theme, smooth page and chart animations, live status chips): **SLURM ON/OFF** and **"3/3 nodes connected"** are shown on every page and refreshed every 8 s.
* **Cluster nodes page**: master + every worker with state, CPU/memory use, the jobs running on it, a real TCP check of each `slurmd`, a topology diagram and a *Run connectivity test* button (`srun` on every node).
* **Predict first, then run, then see the actual**: advisor -> prediction + risk + recommendation + scaling chart -> *Run* -> live job page (which node(s) ran it) -> actual vs predicted + error.
* **"Why is my job stuck?"**: every job page has an automatic diagnosis (pending reason in plain words, missing/disconnected nodes, impossible requests, long runtime, failure causes) with the action to take.
* **Downloads**: CSV/JSON/ZIP exports (history, jobs, actual-vs-predicted, models, dataset, cluster state) and per-job script / output / report.
* **Terminal**: `hpcadv status`, `hpcadv doctor [--cluster]`, `hpcadv versions [--cluster]`, `hpcadv wizard`, `hpcadv watch JOB`.
* **Same versions everywhere**: `bash scripts/sync_versions.sh` installs the master's exact compiler/MPI/SLURM/munge/Python package versions on every worker (also a `run_all.sh` step); `hpcadv doctor --cluster` verifies it.
* **Production**: `deploy/install.sh` (systemd service, pinned venv), nginx TLS config, nightly backup, Dockerfile - see `docs/14_DEPLOYMENT_AND_PRODUCTION.md`; commercial notes in `docs/15_COMMERCIAL_GUIDE.md`.
* **Step-by-step setup and first run (masternode, worknode1-3): `docs/00_STEP_BY_STEP_SETUP.md`**; short guide `HOW_TO_RUN.md`; which node does what: `docs/13_HOW_TO_RUN.md`.

### One-command run
`./run_all.sh --subnet 192.168.1.0/24 --workers "worker1 worker2 worker3"` (cluster, run on the master) or `./run_all.sh --local` (single machine): setup, tests, cluster check, dataset, training, apps, green report, dashboard. `./run_all.sh --help`.

### NEW: green computing (energy & carbon per job)
Integrates the Green Algorithms method (see `NOTICE`): every recommendation shows energy and CO2e, goal `greenest` minimises the footprint,
finished jobs show predicted vs actual carbon, and `hpcadv green report` aggregates SLURM history per user / day / application
(failed jobs included). Dashboard: **Green** tab. Set `[green]` in `config/config.toml` first (esp. `carbon_intensity_g_per_kwh`). See `docs/12_GREEN_COMPUTING.md`.

### NEW: works for ANY application (not only matrix multiplication)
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

### Quick start on a cluster (1 master + 3 workers)
```bash
bash scripts/setup_cluster_master.sh <cluster-subnet>            # on the master: packages, NFS export, venv, build, DB
bash /tmp/setup_cluster_worker.sh <master-ip> <project-path>     # on every worker (copy the script first)
source .venv/bin/activate && make cluster-check                  # shared FS + real 1-node / 2-node MPI test jobs
make cluster-pipeline                                            # measure on YOUR cluster -> train -> evaluate -> report
make run                                                         # dashboard (use an SSH tunnel from your laptop)
```

### Quick start (very basic steps)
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

### What is in the box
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

### Honest status of the ARCHIVED results (`legacy_1vcpu_results/`; measured on the original build machine: Ubuntu 24.04, **1 vCPU**, 3.9 GB RAM, no GPU, SLURM 23.11 single node without slurmdbd). Your own cluster numbers come from `make cluster-pipeline`.)
* 318 measured runs (241 success / 41 timeout / 36 out-of-memory); 30 further runs (18 measured + 12 warm-up, each with its own job id) through real `sbatch --wait` (`data/slurm_demo`).
* Runtime model: log-linear regression, grouped-CV MAPE 12.8 %, extrapolation MAPE 14.7 %, **fixed-validation MAPE 20.9 %** (target 15 % not met there; MAE 3 ms).
* Risk model: Random Forest, CV recall 0.93, precision 0.96, F1 0.95 - failures come from deliberate sweeps, so real-world generalisation is untested; scores are not calibrated.
* Multi-worker rows are **oversubscribed** on 1 vCPU: no scaling conclusions. Re-run `make dataset-full` on >= 8 cores for real scaling.
* CUDA source provided but **never compiled/run** (no GPU); OpenVINO not implemented.
* `sacct` accounting needs slurmdbd (documented, not enabled in the sandbox); the advisor falls back to `scontrol` + program output + `/usr/bin/time`.
Details: `reports/acceptance_report.md`, `docs/07_TESTING_AND_TRACEABILITY.md`.

### Project guide and team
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

### Documents (guide: Dr. Siddhivinayak Kulkarni)
`documents/` - final report (DOCX + PDF), research paper, presentation, viva and presentation preparation guide, **six-week milestone plan** (`docs/16_SIX_WEEK_MILESTONES.md`). `latex/` - the same documents as LaTeX sources with compiled PDFs
(`make` in that folder). `docs/build_scripts/` regenerates them (`make_facts.py`, then the `build_*.js` scripts). `screenshots/` - real screenshots of the dashboard taken from real SLURM jobs on an emulated
master + 3 workers (`python scripts/take_screenshots.py`).

### Repository references appearing in the source documents

- Implementation README: https://github.com/pratikabhang/CDAC-ACC-HPC-AI-PROJECT
- Technical design document: https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM

These are both retained because the supplied documents name different repositories. Verify the intended canonical repository before submitting or publishing the final report.

---

## Detailed Technical Design and Methodology
## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Introduction](#2-introduction)
3. [Detailed Problem Statement](#3-detailed-problem-statement)
4. [Motivation](#4-motivation)
5. [Project Objectives](#5-project-objectives)
6. [Project Scope](#6-project-scope)
7. [HPC Fundamentals](#7-hpc-fundamentals)
8. [Slurm Workload Management](#8-slurm-workload-management)
9. [Proposed System](#9-proposed-system)
10. [System Architecture](#10-system-architecture)
11. [End-to-End System Workflow](#11-end-to-end-system-workflow)
12. [HPC Job Data Collection](#12-hpc-job-data-collection)
13. [Data Preprocessing](#13-data-preprocessing)
14. [Feature Engineering and Data Analysis](#14-feature-engineering-and-data-analysis)
15. [Machine Learning Methodology](#15-machine-learning-methodology)
16. [Job Performance Prediction](#16-job-performance-prediction)
17. [Intelligent Resource Recommendation](#17-intelligent-resource-recommendation)
18. [Model Evaluation](#18-model-evaluation)
19. [Detailed Technology Stack](#19-detailed-technology-stack)
20. [Slurm and Linux Integration](#20-slurm-and-linux-integration)
21. [Parallel and Distributed Computing](#21-parallel-and-distributed-computing)
22. [Application Development and Deployment](#22-application-development-and-deployment)
23. [Security, Reliability, and Data Management](#23-security-reliability-and-data-management)
24. [Expected Outcomes](#24-expected-outcomes)
25. [Challenges and Considerations](#25-challenges-and-considerations)
26. [Future Enhancements](#26-future-enhancements)
27. [Installation and Environment Setup](#27-installation-and-environment-setup)
28. [Suggested Project Structure](#28-suggested-project-structure)
29. [References and Documentation](#29-references-and-documentation)
30. [Author](#30-author)

---

## 1. Project Overview

The **AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System** is an interdisciplinary research and engineering initiative bridging Artificial Intelligence (AI) and High-Performance Computing (HPC). The system focuses on analyzing computational workloads, predicting job execution metrics, and generating data-driven resource allocation recommendations prior to job submission.

Modern HPC clusters execute complex, computationally intensive workloads across distributed architectures comprising multi-core CPUs, hardware accelerators (GPUs), high-capacity memory subsystems, parallel file systems, and low-latency interconnects. Within these environments, users submit computational tasks to workload managers such as **Slurm**, which orchestrates scheduling and resource provisioning based on user-defined parameters and cluster-wide policies.

Accurately specifying resource requirements before execution remains a persistent operational bottleneck:
* **Under-allocation** of CPU cores, memory, or wall-clock time leads to severe performance degradation, thrashing, Out-Of-Memory (OOM) terminations, or premature job cancellation.
* **Over-allocation** results in idle reserved capacity, artificial resource starvation for concurrent users, elongated queue wait times, and degraded overall cluster throughput.

This project investigates how historical Slurm accounting telemetry, exploratory workload analysis, and supervised machine learning algorithms can transform manual, heuristic-based job configuration into an empirical, predictive decision-support workflow.

### 1.1 Core Concept

The foundational architecture integrates low-level HPC cluster telemetry with an end-to-end machine learning pipeline:

```text
HPC Computational Workloads
            │
            ▼
Slurm Job Scheduling & Execution
            │
            ▼
Historical Job Accounting Telemetry
            │
            ▼
Automated Data Collection & Sanitization
            │
            ▼
Domain-Specific Feature Engineering
            │
            ▼
Supervised Machine Learning Models
            │
            ▼
Job Execution & Resource Prediction
            │
            ▼
Constraint-Aware Resource Recommendation
            │
            ▼
Evaluation, Visualization & Decision Support
```

### 1.2 Project Metadata

| Attribute               | Specification                                                                           |
| ----------------------- | --------------------------------------------------------------------------------------- |
| **Project Name**        | AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System |
| **Primary Domain**      | Artificial Intelligence & High-Performance Computing                                  |
| **Core Subdomains**     | Machine Learning, Parallel & Distributed Computing, Cluster Resource Optimization       |
| **Operating System**    | Ubuntu Linux                                                                            |
| **Shell Environment**   | GNU Bash                                                                                |
| **Workload Manager**    | Slurm (Simple Linux Utility for Resource Management)                                    |
| **Core Languages**      | Python, C, C++                                                                          |
| **Parallel Frameworks** | OpenMP, MPI, POSIX Threads (Pthreads)                                                   |
| **GPU Acceleration**    | NVIDIA CUDA                                                                             |
| **ML / DL Frameworks**  | Scikit-learn, XGBoost, TensorFlow, PyTorch                                              |
| **Data Engineering**    | NumPy, Pandas, SciPy, Joblib                                                            |
| **Visualization**       | Matplotlib, Seaborn                                                                     |
| **Application Layer**   | Streamlit, FastAPI, Flask                                                               |
| **Persistence & MLOps** | PostgreSQL, MLflow                                                                      |
| **Containerization**    | Docker, Apptainer (formerly Singularity)                                                |
| **Version Control**     | Git, GitHub                                                                             |
| **Development Tools**   | Visual Studio Code, Jupyter Notebook                                                    |

---

## 2. Introduction

High-Performance Computing (HPC) enables scientists, engineers, and researchers to solve grand-challenge problems that exceed the computational or memory limits of single-node workstations. By aggregating hundreds or thousands of interconnected compute nodes, HPC clusters deliver massive parallel throughput essential for climate modeling, computational fluid dynamics (CFD), molecular dynamics, genomic sequencing, and large-scale deep learning.

A standard HPC cluster architecture consists of distinct functional tiers:
* **Login Nodes:** User-facing entry points for code compilation, environment setup, and job submission.
* **Compute Nodes:** Dedicated worker nodes housing multi-socket CPUs, high-bandwidth RAM, and GPUs for heavy computation.
* **Storage Subsystems:** High-throughput parallel file systems (e.g., Lustre, GPFS) designed for concurrent I/O operations.
* **Interconnect Fabric:** Ultra-low-latency, high-bandwidth networks (e.g., InfiniBand, Omni-Path) facilitating inter-node communication.
* **Workload Manager:** Centralized scheduling software (such as Slurm) that mediates access to shared hardware.

While Slurm efficiently enforces resource boundaries once a job is queued, **the responsibility for estimating resource requests rests entirely on the user**. Because application runtime and memory footprints scale non-linearly with input dimensions, algorithmic complexity, and parallel efficiency, manual estimation frequently relies on guesswork or static boilerplate scripts. Machine learning offers a systematic mechanism to uncover latent patterns in historical execution logs, enabling predictive modeling of job behavior before compute cycles are committed.

---

## 3. Detailed Problem Statement

### 3.1 Context and Operational Background

Shared HPC clusters represent substantial capital and operational investments. Maximizing return on investment requires maintaining high compute utilization while minimizing job turnaround times. When submitting batch jobs via Slurm (`sbatch`), users must explicitly declare resource envelopes, including:
* Logical CPU cores (`--cpus-per-task`, `--ntasks`)
* Compute node count (`--nodes`)
* Physical memory allocation (`--mem`, `--mem-per-cpu`)
* Wall-clock execution limit (`--time`)
* Accelerator hardware (`--gres=gpu:...`)
* Target scheduling partition (`--partition`)

Because these directives are static commitments made *a priori*, discrepancies between requested resources and actual runtime consumption directly undermine scheduling efficiency.

### 3.2 Granular Problem Breakdown

#### Problem 1: Inaccurate Pre-Execution Resource Estimation
Different computational paradigms stress distinct hardware subsystems. A dense linear algebra solver may be compute-bound, a graph traversal algorithm memory-latency-bound, and a checkpoint-heavy simulation I/O-bound. Without empirical baselines derived from historical runs, users lack the analytical visibility needed to tailor resource requests to specific workload profiles.
* **Core Research Question:** *How can historical workload telemetry and submission metadata be systematically analyzed to predict accurate pre-execution resource requirements?*

#### Problem 2: CPU Resource Under-Allocation and Parallel Bottlenecks
Requesting fewer CPU cores than an application can effectively utilize prolongs execution wall-time and delays downstream pipeline dependencies. Conversely, blindly scaling core counts without accounting for Amdahl's Law, thread synchronization overhead, or MPI communication bottlenecks yields diminishing returns and wastes parallel efficiency.
* **Core Research Question:** *How can historical CPU utilization metrics (`CPUTime` vs. `Elapsed` $\times$ `AllocCPUS`) inform optimal core count recommendations?*

#### Problem 3: Memory Under-Allocation and Premature Job Termination
Applications processing high-resolution meshes, large matrices, or unbatched datasets exhibit sharp memory spikes. When peak memory consumption exceeds `ReqMem`, the Linux kernel's Out-Of-Memory (OOM) killer or Slurm's cgroup enforcement abruptly terminates the job—wasting all compute hours consumed prior to failure.
* **Core Research Question:** *How can historical Peak Resident Set Size (`MaxRSS`) observations be modeled to forecast memory ceilings and prevent OOM failures?*

#### Problem 4: Resource Over-Allocation and Cluster Fragmentation
To avoid OOM kills or wall-time timeouts, users routinely pad their requests by $2\times$ to $5\times$. In Slurm environments configured with exclusive node allocation or strict memory/CPU partitioning, over-requested resources remain locked and idle for the entire duration of the job, starving smaller jobs in the queue and inflating average wait times.
* **Core Research Question:** *How can systematic comparisons between requested and observed resource footprints quantify over-allocation and guide right-sized recommendations?*

#### Problem 5: Uncertain Wall-Clock Execution Time
Slurm schedulers rely heavily on user-supplied `--time` limits to perform backfill scheduling—fitting short jobs into resource gaps without delaying higher-priority jobs. Overestimated runtimes prevent jobs from qualifying for backfill slots, while underestimated runtimes result in forced job termination at the time boundary.
* **Core Research Question:** *How can regression models leverage pre-submission features to produce reliable execution-time estimates?*

#### Problem 6: Underutilization of Historical Accounting Telemetry
Slurm's accounting daemon (`slurmdbd`) continuously logs rich execution metadata via `sacct`. In most deployments, this data remains siloed in flat logs used solely for administrative auditing or billing rather than being transformed into actionable intelligence for end users.
* **Core Research Question:** *How can raw Slurm accounting logs be extracted, sanitized, and structured into machine-learning-ready datasets?*

#### Problem 7: Limitations of Manual, Heuristic-Based Tuning
Manual benchmarking across varying input sizes, compiler optimizations, and node topologies is labor-intensive and brittle. Whenever software dependencies update or dataset scales shift, static rules of thumb break down.
* **Core Research Question:** *How can automated ML pipelines replace ad-hoc manual estimation with repeatable, data-driven inference?*

#### Problem 8: Heterogeneity Across Workload Archetypes
A monolithic predictive model trained indiscriminately across single-threaded scripts, OpenMP shared-memory binaries, multi-node MPI simulations, and CUDA GPU kernels will suffer from severe variance and poor generalization.
* **Core Research Question:** *How can workload characterization and feature engineering capture structural differences across distinct parallel computing paradigms?*

#### Problem 9: Fragmented Analysis and Recommendation Workflows
Even when telemetry scripts and ML notebooks exist independently, forcing researchers to manually query `sacct`, run preprocessing scripts, invoke models, and translate outputs into `#SBATCH` directives creates friction that prevents adoption.
* **Core Research Question:** *How can data ingestion, inference, constraint validation, and explanation be unified into a cohesive decision-support architecture?*

### 3.3 Consolidated Problem Statement

> **Core Problem Definition:** In shared High-Performance Computing environments, static and inaccurate pre-execution resource estimation causes widespread CPU/memory under-allocation, resource over-reservation, premature job terminations, and degraded cluster scheduling efficiency. Existing Slurm accounting telemetry captures comprehensive historical execution behavior but remains underutilized for proactive decision support. This project addresses this gap by designing and evaluating an integrated, AI-driven pipeline that ingests historical HPC job records, models workload-specific performance dynamics, and recommends safe, cluster-compliant resource configurations prior to job submission.

### 3.4 Problem-to-Solution Mapping

| Identified Operational Problem | Proposed Technical Solution                            | Target Operational Benefit                          |
| ------------------------------ | ------------------------------------------------------ | --------------------------------------------------- |
| Inaccurate resource estimation | Empirical modeling of historical Slurm telemetry       | Data-backed pre-submission resource baselines       |
| CPU under-allocation           | Parallel efficiency and CPU-time ratio analysis        | Balanced core allocation aligned with scalability   |
| Memory under-allocation        | Peak `MaxRSS` regression with configurable buffers     | Significant reduction in OOM job failures           |
| Resource over-allocation       | Requested-vs.-consumed efficiency auditing             | Reduced idle reservations and faster queue backfill |
| Uncertain execution time       | Supervised runtime regression modeling                 | Accurate `--time` limits for optimal scheduling     |
| Siloed accounting logs         | Automated `sacct` extraction and ETL pipeline          | Continuous conversion of logs into training data    |
| Manual trial-and-error tuning  | Standardized preprocessing and ML inference workflow     | Repeatable, low-friction workload analysis          |
| Diverse workload behaviors     | Workload categorization and domain feature engineering | Context-aware predictions across job archetypes     |
| Disconnected tooling           | Unified API, dashboard, and recommendation engine      | Actionable `#SBATCH` guidance for end users         |

---

## 4. Motivation

The primary motivation behind this initiative is to bridge the operational gap between raw HPC systems engineering and modern predictive analytics. Specific drivers include:

1. **Empirical Workload Visibility:** Moving beyond intuition to understand how real-world scientific and engineering codes consume CPU, memory, and I/O resources.
2. **Cluster Throughput Optimization:** Enabling higher aggregate cluster utilization by minimizing wasted reservations and improving backfill scheduling opportunities.
3. **Improved Researcher Productivity:** Reducing failed runs caused by OOM errors or wall-time expirations, saving both human debugging time and compute allocations.
4. **Full-Stack HPC + AI Synthesis:** Demonstrating practical integration across Linux systems administration, Slurm workload management, C/C++ parallel programming (OpenMP, MPI, Pthreads, CUDA), and production Python ML engineering.

---

## 5. Project Objectives

The project is structured around the following technical and analytical objectives:

* **HPC & Slurm Mastery:** Analyze cluster architecture, partition policies, and Slurm scheduling/accounting mechanisms (`sbatch`, `squeue`, `sinfo`, `sacct`, `sstat`).
* **Automated Telemetry Engineering:** Build Bash and Python ETL pipelines to extract, sanitize, normalize, and store historical Slurm accounting records.
* **Exploratory Workload Analysis:** Quantify distributions of job runtimes, CPU efficiency, memory footprints, and failure modes across diverse workloads.
* **Leakage-Free Feature Engineering:** Engineer predictive features strictly available prior to job execution while preventing target leakage.
* **Predictive Modeling & Benchmarking:** Train, tune, and compare baseline linear models, tree-based ensembles (Random Forest, Gradient Boosting, XGBoost), and neural architectures for runtime and memory prediction.
* **Constraint-Aware Recommendation Engine:** Translate point predictions into safe CPU, memory, and wall-time recommendations bounded by cluster hardware limits and configurable safety margins.
* **Parallel Benchmarking Workloads:** Develop and profile representative C/C++ workloads utilizing OpenMP, Pthreads, MPI, and CUDA to generate controlled validation data.
* **Reproducible Deployment & Interfaces:** Prototype interactive dashboards (Streamlit), REST inference endpoints (FastAPI/Flask), experiment tracking (MLflow), and containerized execution environments (Docker/Apptainer).

---

## 6. Project Scope

### 6.1 In-Scope Technical Domains

* Slurm job accounting extraction and workload characterization.
* Linux shell scripting and automated data pipelines.
* Data cleaning, unit standardization, and chronological dataset partitioning.
* Supervised regression and classification modeling for HPC telemetry.
* Heuristic + ML hybrid resource recommendation logic with safety margins.
* Parallel benchmark development in C/C++ (OpenMP, Pthreads, MPI, CUDA).
* Model evaluation, error analysis, and interactive visualization.

### 6.2 Core Prediction & Analysis Targets

| Target Variable            | Modeling Task       | Operational Purpose                                                   |
| -------------------------- | ------------------- | --------------------------------------------------------------------- |
| **Job Execution Time**     | Regression          | Forecast wall-clock duration (`Elapsed`) to inform `--time` limits    |
| **Peak Memory Footprint**  | Regression          | Forecast `MaxRSS` to determine safe `--mem` allocations               |
| **Optimal CPU Allocation** | Regression / Search | Evaluate runtime scaling across core counts to minimize wasted cores  |
| **Resource Efficiency**    | Metric / Scoring    | Quantify ratios of utilized vs. allocated CPU and memory              |
| **Workload Archetype**     | Classification      | Categorize jobs (CPU-bound, Memory-bound, I/O-bound, MPI, GPU)        |

### 6.3 Scope Boundaries and Operational Constraints

* **Decision-Support Posture:** The system operates strictly as an advisory tool for users and administrators. It does not autonomously alter Slurm scheduling configurations or submit production jobs without explicit user review.
* **Data Dependency:** Model fidelity is bounded by the volume, cleanliness, and representativeness of historical job logs available on the target cluster.
* **Hardware & Policy Adherence:** All recommendations must be validated against real-time partition limits (maximum cores per node, total RAM per node, maximum wall-time) retrieved via `sinfo` or `scontrol`.

---

## 7. HPC Fundamentals

### 7.1 Cluster Architectural Components

| Component        | Functional Role in HPC Execution                                            |
| ---------------- | --------------------------------------------------------------------------- |
| **Login Node**   | Gateway for SSH access, source compilation, data staging, and job submission |
| **Compute Node** | Dedicated execution host providing multi-core CPUs, local RAM, and GPUs     |
| **CPU & Cores**  | General-purpose processing units executing serial and multi-threaded logic  |
| **System RAM**   | High-speed volatile memory holding active working sets and runtime state    |
| **GPU**          | Massively parallel accelerators optimized for SIMD/SIMT tensor and math ops |
| **Storage**      | Shared parallel file systems and local scratch NVMe for high-throughput I/O |
| **Interconnect** | High-speed network fabric enabling low-latency MPI message passing          |
| **Scheduler**    | Resource manager arbitrating queue priority, node allocation, and accounting|

### 7.2 Core HPC Performance Metrics

| Metric                     | Definition and Analytical Relevance                                                |
| -------------------------- | ---------------------------------------------------------------------------------- |
| **Wall-Clock Time**        | Total real-world elapsed time from job start to completion                         |
| **CPU Utilization**        | Ratio of active CPU execution time to total allocated CPU-wall time                |
| **Memory Footprint**       | Peak physical RAM (`MaxRSS`) resident during execution                             |
| **Speedup ($S_p$)**        | Ratio of baseline serial execution time ($T_1$) to parallel runtime ($T_p$): $S_p = T_1 / T_p$ |
| **Parallel Efficiency ($E_p$)** | Speedup normalized by processor count: $E_p = S_p / p = T_1 / (p \cdot T_p)$   |
| **Strong / Weak Scaling**  | Runtime behavior as core count increases for fixed vs. proportional problem sizes  |
| **Communication Overhead** | Time spent synchronizing threads or passing messages across interconnect links     |
| **I/O Bottleneck Ratio**   | Proportion of elapsed runtime stalled on disk read/write operations                |

---

## 8. Slurm Workload Management

**Slurm** (Simple Linux Utility for Resource Management) is an open-source, fault-tolerant, and highly scalable cluster management and job scheduling system deployed across a majority of the world's top supercomputers.

### 8.1 Essential Slurm CLI Utilities

| Command    | Operational Function                                                |
| ---------- | ------------------------------------------------------------------- |
| `sbatch`   | Submit a batch job script to the Slurm queue for deferred execution |
| `squeue`   | Inspect the state and priority of pending and running jobs          |
| `sinfo`    | Query availability, hardware specs, and states of cluster partitions|
| `sacct`    | Extract historical accounting telemetry for completed/failed jobs   |
| `sstat`    | Monitor real-time resource consumption metrics for active job steps |
| `srun`     | Initiate parallel job steps and bind MPI/OpenMP tasks to cores      |
| `scancel`  | Terminate queued or actively executing jobs                         |
| `scontrol` | Inspect or modify detailed Slurm configuration and job attributes   |
| `salloc`   | Provision an interactive node allocation for real-time debugging    |

### 8.2 Key Accounting Telemetry Attributes (`sacct`)

| Field       | Description                                                                 |
| ----------- | --------------------------------------------------------------------------- |
| `JobID`     | Unique numerical identifier (including `.batch` and `.extern` step IDs)   |
| `JobName`   | User-assigned name of the submitted job                                     |
| `State`     | Final termination status (`COMPLETED`, `FAILED`, `TIMEOUT`, `OUT_OF_MEMORY`)|
| `ReqCPUS`   | Total CPU cores requested at submission                                     |
| `AllocCPUS` | Actual CPU cores provisioned by the scheduler                               |
| `ReqMem`    | Requested memory allocation (per-node `Mn` or per-core `Mc`)                 |
| `MaxRSS`    | Peak Resident Set Size (maximum physical RAM used by the job step)          |
| `Elapsed`   | Actual wall-clock execution duration (`[DD-]HH:MM:SS`)                      |
| `CPUTime`   | Aggregate CPU time consumed across all allocated cores (`Elapsed * AllocCPUS`) |
| `NNodes`    | Number of distinct compute nodes allocated                                  |
| `Partition` | Target cluster queue/partition                                              |
| `ExitCode`  | Return status code (`exit_status:signal`)                                   |

### 8.3 Slurm Job Lifecycle

```text
User Prepares Batch Script (#SBATCH directives)
                     │
                     ▼
         Job Submitted via `sbatch`
                     │
                     ▼
      Slurm Controller (`slurmctld`)
                     │
                     ▼
       Pending Queue (Priority / Backfill)
                     │
                     ▼
     Compute Node Resource Provisioning
                     │
                     ▼
   Job Execution (`slurmd` + cgroups)
                     │
                     ▼
       Job Completion or Termination
                     │
                     ▼
   Telemetry Logged to `slurmdbd` (`sacct`)
                     │
                     ▼
     Historical Dataset & ML Pipeline
```

---

## 9. Proposed System

The proposed **AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System** wraps Slurm telemetry in a modular, seven-stage analytical pipeline:

1. **Job Data Collection Module:** Interfaces with `sacct` and `sinfo` via Bash/Python scripts to extract historical job records and current cluster partition constraints.
2. **Data Preprocessing & Sanitization Module:** Consolidates multi-step `sacct` records (merging parent job metadata with `.batch` step `MaxRSS` metrics), standardizes memory units (KB/MB/GB/TB) and duration formats into seconds, and filters anomalous records.
3. **Feature Engineering & Profiling Module:** Derives domain-specific pre-submission features (e.g., memory-per-core ratios, parsed job name tokens, historical user/application aggregates) and calculates post-hoc efficiency labels for training.
4. **Machine Learning Modeling Module:** Trains and cross-validates multiple regression and classification architectures using chronological train/validation/test splits to prevent temporal data leakage.
5. **Performance Prediction Module:** Generates point estimates (and prediction intervals where supported) for wall-clock execution time and peak memory consumption for prospective job configurations.
6. **Intelligent Resource Recommendation Module:** Evaluates candidate resource configurations against predicted performance, applies configurable safety buffers, enforces Slurm partition limits, and formats ready-to-use `#SBATCH` directives.
7. **Evaluation & Visualization Module:** Tracks model accuracy metrics ($MAE$, $RMSE$, $R^2$), measures simulated resource savings, and presents interactive insights through Streamlit dashboards and REST APIs.

---

## 10. System Architecture

```text
                    ┌───────────────────────────┐
                    │   USER / HPC APPLICATION  │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  UBUNTU LINUX ENVIRONMENT │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  SLURM WORKLOAD MANAGER   │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │     HPC JOB EXECUTION     │
                    └─────────────┬─────────────┘
                       ┌──────────┼──────────┐
                       ▼          ▼          ▼
                     [CPU]      [RAM]      [GPU]
                       └──────────┼──────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  JOB ACCOUNTING RECORDS   │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │   DATA COLLECTION LAYER   │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │ DATA PREPROCESSING LAYER  │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │    FEATURE ENGINEERING    │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  MACHINE LEARNING LAYER   │
                    └─────────────┬─────────────┘
                       ┌──────────┼──────────┐
                       ▼          ▼          ▼
                  [TIME MODEL] [MEM MODEL] [CPU ANALYSIS]
                       └──────────┼──────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  RESOURCE RECOMMENDATION  │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │     MODEL EVALUATION      │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  DASHBOARD / API / REPORT │
                    └───────────────────────────┘
```

### 10.1 Architectural Layer Responsibilities

| Architectural Layer  | Primary Responsibilities                                                        |
| -------------------- | ------------------------------------------------------------------------------- |
| **Infrastructure**   | Physical compute nodes, multi-core CPUs, GPUs, RAM, storage, and network fabric |
| **Operating System** | Ubuntu Linux kernel, cgroup resource enforcement, and system libraries          |
| **Scheduling Layer** | Slurm job queuing, resource allocation, execution monitoring, and accounting    |
| **Data Collection**  | Automated extraction of `sacct` telemetry and `sinfo` hardware topologies       |
| **Data Engineering** | Deduplication, step aggregation, unit normalization, and chronological splitting|
| **Machine Learning** | Feature transformation, model training, hyperparameter tuning, and inference    |
| **Recommendation**   | Safety-margin application, partition constraint checks, and `#SBATCH` synthesis |
| **Application Layer**| Interactive Streamlit UI, FastAPI/Flask REST endpoints, and MLflow tracking     |

---

## 11. End-to-End System Workflow

| Stage | Workflow Phase                  | Core Activities                                              | Deliverable / Output             |
| ----- | ------------------------------- | ------------------------------------------------------------ | -------------------------------- |
| **1** | Workload Preparation            | Compile C/C++ parallel benchmarks and Python ML workloads    | Executable binaries & scripts    |
| **2** | Slurm Job Submission            | Submit jobs across varying CPU, memory, and input configs    | Queued Slurm job IDs             |
| **3** | Cluster Execution               | Execute workloads under Slurm cgroup resource tracking       | Hardware telemetry & logs        |
| **4** | Accounting Extraction           | Query `sacct` for historical job attributes and metrics      | Raw delimited telemetry files    |
| **5** | Data Preprocessing              | Parse units, merge job steps, and handle missing entries     | Cleaned relational dataset       |
| **6** | Exploratory Data Analysis (EDA) | Analyze distributions, correlations, and waste patterns      | Statistical plots & insights     |
| **7** | Feature Engineering             | Construct leakage-free pre-submission feature vectors        | ML-ready feature matrices        |
| **8** | Model Training & Tuning         | Train regression/classification models with cross-validation | Serialized model artifacts       |
| **9** | Performance Prediction          | Predict execution duration and peak memory requirements      | Quantitative performance estimates|
| **10**| Resource Recommendation         | Apply safety buffers and validate against partition limits   | Actionable `#SBATCH` suggestions |
| **11**| Evaluation & Validation         | Compute $MAE$, $RMSE$, $R^2$, and simulated resource savings | Validation benchmark reports     |
| **12**| Visualization & Serving         | Expose predictions via Streamlit dashboard and FastAPI       | Interactive user decision support|

---

## 12. HPC Job Data Collection

### 12.1 Authorized Data Sources

* **Slurm Accounting Database (`sacct`):** Primary source for historical job submissions, allocated resources, elapsed runtimes, and peak memory (`MaxRSS`).
* **Cluster Topology Metadata (`sinfo` / `scontrol`):** Provides partition hardware boundaries (cores per node, RAM per node, max time limits) needed to constrain recommendations.
* **Controlled Benchmark Runs:** Custom OpenMP, MPI, Pthreads, and CUDA test suites executed to establish ground-truth scaling curves.

### 12.2 Slurm Accounting Extraction Command

```bash
sacct --starttime=2026-01-01 \
      --format=JobID,JobName,Partition,State,Elapsed,CPUTime,NNodes,ReqCPUS,AllocCPUS,ReqMem,MaxRSS,ExitCode \
      --parsable2 \
      > data/raw/hpc_job_history.psv
```

*(Note: The `--starttime` parameter should be calibrated to the retention window of the target cluster's Slurm accounting database.)*

### 12.3 Data Quality and Integrity Checks

Raw `sacct` outputs require systematic auditing prior to modeling:
* **Sub-Step Aggregation:** Slurm records separate rows for parent jobs (`12345`), batch steps (`12345.batch`), and external steps (`12345.extern`). Peak memory (`MaxRSS`) typically resides on the `.batch` or `.0` step and must be accurately mapped back to the parent job's `ReqMem` and `ReqCPUS`.
* **Unit Heterogeneity:** `ReqMem` may be suffixed with `Mc` (MB per core) or `Mn` (MB per node), while `MaxRSS` reports in `K`, `M`, `G`, or `T`.
* **Termination State Filtering:** Jobs ending in `CANCELLED`, `NODE_FAIL`, or `OUT_OF_MEMORY` represent truncated executions. While valuable for failure classification, they must be segregated when training regression models to predict normal completion runtimes.

---

## 13. Data Preprocessing

### 13.1 Data Sanitization

* Deduplicate multi-row job entries after consolidating step-level metrics.
* Impute or drop records with corrupted timestamps (`Unknown`, `INVALID`) or zero elapsed duration.
* Standardize all wall-clock durations (`Elapsed`, `CPUTime`) into continuous floating-point seconds.
* Normalize all memory fields (`ReqMem`, `MaxRSS`) into Megabytes (MB) or Gigabytes (GB), explicitly resolving per-core (`c`) vs. per-node (`n`) multipliers.

### 13.2 Feature Transformation

* Encode categorical metadata (`Partition`, inferred `WorkloadType`) using one-hot or target encoding within cross-validation folds.
* Apply log transformations ($\log(1 + x)$) to heavily right-skewed targets such as execution time and memory consumption to stabilize variance during regression training.
* Scale continuous numerical features (`StandardScaler` / `RobustScaler`) for distance- and gradient-based algorithms (SVR, Neural Networks).

### 13.3 Chronological Dataset Splitting

Unlike i.i.d. tabular datasets, HPC workloads exhibit temporal drift (e.g., evolving user codebases, seasonal project deadlines). Rather than purely random shuffling, datasets should be partitioned **chronologically** (e.g., training on months $1\text{--}4$, validating on month $5$, and testing on month $6$) to realistically evaluate out-of-time generalization.

---

## 14. Feature Engineering and Data Analysis

### 14.1 Candidate Feature Taxonomy

| Feature Name          | Availability   | Description                                                       |
| --------------------- | -------------- | ----------------------------------------------------------------- |
| `ReqCPUS`             | Pre-Execution  | Number of CPU cores requested by the user                         |
| `ReqMem_MB`           | Pre-Execution  | Total memory requested in Megabytes                               |
| `NNodes`              | Pre-Execution  | Number of compute nodes requested                                 |
| `ReqMem_Per_CPU`      | Pre-Execution  | Derived ratio: `ReqMem_MB / ReqCPUS`                              |
| `Partition`           | Pre-Execution  | Target Slurm queue (captures hardware tier and policy limits)     |
| `Workload_Category`   | Pre-Execution  | Inferred application type parsed from `JobName` or script metadata|
| `Submission_Hour/Day` | Pre-Execution  | Temporal indicators capturing diurnal cluster contention patterns  |
| `AllocCPUS`           | Post-Execution | Actual cores provisioned (target/audit variable)                  |
| `MaxRSS_MB`           | Post-Execution | Peak observed RAM footprint (target variable for memory model)    |
| `Elapsed_Sec`         | Post-Execution | Actual wall-clock runtime (target variable for runtime model)     |
| `CPU_Efficiency`      | Post-Execution | Derived efficiency metric: `CPUTime / (Elapsed * AllocCPUS)`      |

### 14.2 Exploratory Data Analysis (EDA) Objectives

* Quantify heavy-tailed distributions of job durations and memory footprints.
* Generate joint scatter and hexbin plots comparing `ReqMem` vs. `MaxRSS` to expose systematic memory over-allocation.
* Analyze `CPU_Efficiency` across varying core counts (`ReqCPUS`) to identify parallel scaling bottlenecks.
* Compute Spearman and Pearson correlation matrices across numerical submission features and execution targets.

### 14.3 Strict Data Leakage Prevention

> **Critical Methodological Rule:** Any model intended for pre-submission inference must rely **exclusively** on features known at job submission time (`sbatch`). Post-execution telemetry—such as `CPUTime`, `MaxRSS`, `ExitCode`, or `Elapsed`—must never be included in the input feature matrix $\mathbf{X}$, as doing so introduces severe data leakage and invalidates real-world predictive utility.

---

## 15. Machine Learning Methodology

### 15.1 Supervised Learning Formulation

Let $\mathbf{x}_i \in \mathbb{R}^d$ represent the pre-execution feature vector for job $i$. We formulate two primary supervised regression tasks and one auxiliary classification task:

1. **Runtime Prediction:** Learn a mapping $f_{\text{time}}(\mathbf{x}_i) \rightarrow \hat{y}_{\text{time}, i}$ approximating actual elapsed execution time.
2. **Memory Prediction:** Learn a mapping $f_{\text{mem}}(\mathbf{x}_i) \rightarrow \hat{y}_{\text{mem}, i}$ approximating peak resident memory (`MaxRSS`).
3. **Workload Classification:** Learn a classifier $g_{\text{type}}(\mathbf{x}_i) \rightarrow \hat{c}_i$ categorizing computational profiles (e.g., CPU-bound, Memory-bound, GPU-accelerated).

### 15.2 Candidate Algorithms

| Algorithm                     | Analytical Role & Strengths                                               |
| ----------------------------- | ------------------------------------------------------------------------- |
| **Linear / Ridge Regression** | Interpretable linear baseline to benchmark non-linear model gains         |
| **Decision Tree Regressor**   | Captures non-linear feature thresholds and rule-based interactions        |
| **Random Forest**             | Bagged ensemble resistant to outliers and high-variance telemetry noise   |
| **Gradient Boosting (GBM)**   | Sequential residual minimization for structured tabular features          |
| **XGBoost**                   | Regularized, high-performance gradient boosted trees with native sparse handling |
| **Support Vector Regression** | Kernel-based non-linear regression effective on medium-sized datasets     |
| **Multi-Layer Perceptron (MLP)** | Deep neural architecture capable of learning complex continuous embeddings |

### 15.3 Iterative Model Development Workflow

```text
Sanitized Historical Dataset
             │
             ▼
Leakage-Free Feature Engineering
             │
             ▼
Chronological Train / Val / Test Split
             │
             ▼
Baseline & Ensemble Model Training
             │
             ▼
Bayesian / Grid Hyperparameter Tuning
             │
             ▼
Out-of-Time Test Set Inference
             │
             ▼
Multi-Metric Evaluation & Error Analysis
             │
             ▼
Model Serialization (Joblib / MLflow)
```

---

## 16. Job Performance Prediction

### 16.1 Wall-Clock Execution-Time Prediction
Using submission parameters (`ReqCPUS`, `ReqMem_MB`, `NNodes`, `Partition`, `Workload_Category`), the runtime model estimates expected job completion time. Predicting $\log(\text{Elapsed})$ ensures positive runtime predictions and balances relative percentage errors across both short interactive runs and multi-hour batch simulations.

### 16.2 Peak Memory Requirement Prediction
The memory model predicts expected `MaxRSS` independently of `ReqMem`. By decoupling predicted memory demand from historical user over-requests, the system identifies jobs that can safely execute with significantly smaller memory reservations—as well as memory-heavy jobs at risk of OOM termination.

### 16.3 CPU Utilization & Scaling Analysis
By evaluating predicted execution times across simulated core counts ($c \in \{1, 2, 4, 8, 16, 32, \dots\}$) alongside historical `CPU_Efficiency` distributions for the workload class, the system identifies the "knee" of the scaling curve where adding additional cores yields negligible speedup.

---

## 17. Intelligent Resource Recommendation

### 17.1 Recommendation Logic and Safety Margins

Raw point predictions from regression models carry inherent variance; deploying them directly without buffers risks premature termination if a job slightly exceeds its expected footprint. The recommendation engine applies configurable, risk-calibrated safety margins:

* **Memory Recommendation ($\text{Mem}_{\text{rec}}$):**
  $$\text{Mem}_{\text{rec}} = \min\left(\text{Mem}_{\text{partition\_max}}, \; \lceil \hat{y}_{\text{mem}} \times (1 + \alpha_{\text{mem}}) \rceil\right)$$
  where $\alpha_{\text{mem}}$ (e.g., $0.15\text{--}0.25$) provides a protective headroom buffer against OOM termination.

* **Wall-Time Recommendation ($\text{Time}_{\text{rec}}$):**
  $$\text{Time}_{\text{rec}} = \min\left(\text{Time}_{\text{partition\_max}}, \; \lceil \hat{y}_{\text{time}} \times (1 + \alpha_{\text{time}}) \rceil\right)$$
  where $\alpha_{\text{time}}$ (e.g., $0.20\text{--}0.30$) prevents Slurm wall-time kills while trimming excessive multi-day padding.

* **CPU Core Recommendation ($\text{CPU}_{\text{rec}}$):**
  Selected by balancing predicted runtime reduction against marginal parallel efficiency thresholds, bounded by available cores per node in the target partition.

### 17.2 Step-by-Step Recommendation Workflow

1. Ingest prospective job parameters and workload metadata from the user.
2. Validate input schema and query active Slurm partition limits (`sinfo`).
3. Execute trained runtime and memory models to obtain baseline predictions.
4. Simulate scaling efficiency across candidate CPU core counts.
5. Apply configurable safety buffers ($\alpha_{\text{mem}}, \alpha_{\text{time}}$).
6. Enforce hard cluster hardware and partition ceiling constraints.
7. Generate side-by-side comparison and formatted `#SBATCH` directives for user review.

### 17.3 Illustrative Recommendation Output

| Resource Parameter | User Initial Estimate | AI-Recommended Configuration | Analytical Rationale                                      |
| ------------------ | --------------------- | ---------------------------- | --------------------------------------------------------- |
| **CPU Cores**      | `16 cores`            | `8 cores`                    | Historical parallel efficiency drops below 45% past 8 cores |
| **Memory (`--mem`)**| `64 GB`              | `18 GB`                      | Predicted `MaxRSS` is 14.8 GB + 20% safety buffer         |
| **Time Limit**     | `12:00:00`            | `02:30:00`                   | Predicted runtime is 1h 55m + 30% buffer; enables backfill |
| **Est. Savings**   | Baseline              | `-50% CPUs / -72% RAM`       | Eliminates idle resource lockup without risking job failure|

*(Note: Values above are illustrative examples demonstrating the system's decision-support output format.)*

---

## 18. Model Evaluation

Predictive models are rigorously evaluated on held-out chronological test sets using standard statistical regression metrics alongside domain-specific operational criteria.

### 18.1 Mean Absolute Error (MAE)

$$MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

Quantifies the average magnitude of prediction errors in native physical units (seconds for runtime, Megabytes/Gigabytes for memory).

### 18.2 Root Mean Squared Error (RMSE)

$$RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

Penalizes large outlier prediction errors more heavily than $MAE$, critical for identifying severe runtime or memory underestimations.

### 18.3 Coefficient of Determination ($R^2$)

$$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$

Measures the proportion of variance in observed job performance explained by the predictive model relative to a naive mean baseline.

### 18.4 Domain-Specific Operational Metrics

* **Under-Prediction Rate (Safety Violation Rate):** Percentage of test jobs where $\text{Mem}_{\text{rec}} < \text{MaxRSS}_{\text{actual}}$ or $\text{Time}_{\text{rec}} < \text{Elapsed}_{\text{actual}}$ (which would induce OOM or timeout failures).
* **Resource Over-Allocation Reduction:** Net reduction in reserved CPU-hours and GB-hours compared to original user requests.
* **Cross-Workload Generalization:** Stratified error analysis across distinct application categories (e.g., serial vs. OpenMP vs. MPI).

---

## 19. Detailed Technology Stack

The project integrates tools spanning systems administration, parallel computing, machine learning, and web application deployment. *(Note: Not all tools reside in a single monolithic runtime; rather, they serve specialized roles across benchmarking, training, and deployment workflows.)*

### 19.1 Operating System & Shell Environment

| Technology | Role in Project Ecosystem                                                                 |
| ---------- | ----------------------------------------------------------------------------------------- |
| **Ubuntu** | Primary Linux host OS providing kernel cgroups, compilers, and HPC client tooling         |
| **Bash**   | Automates `sacct` telemetry extraction, batch job submission, and pipeline orchestration  |
| **SSH**    | Secures remote authentication and data transfer with authorized HPC login nodes           |

### 19.2 Programming Languages & Build Toolchains

| Technology   | Role in Project Ecosystem                                                               |
| ------------ | --------------------------------------------------------------------------------------- |
| **Python**   | Core language for ETL pipelines, feature engineering, ML modeling, and APIs             |
| **C / C++**  | Systems-level implementation of multi-threaded and distributed HPC benchmark workloads  |
| **GCC / G++**| GNU compilers used to build optimized C and C++ parallel binaries (`-O3`, `-fopenmp`)   |
| **CMake**    | Cross-platform build configuration generator for structured C/C++ benchmark suites      |
| **Makefile** | Automates incremental compilation targets and reproducible build workflows              |

### 19.3 HPC Workload Management

| Technology | Role in Project Ecosystem                                                                 |
| ---------- | ----------------------------------------------------------------------------------------- |
| **Slurm**  | Centralized cluster workload manager handling scheduling, resource isolation, and logging |
| **CLI Suite**| `sbatch`, `squeue`, `sinfo`, `sacct`, `sstat`, `srun`, `scancel`, `scontrol`            |

### 19.4 Parallel & GPU Computing Frameworks

| Technology   | Role in Project Ecosystem                                                               |
| ------------ | --------------------------------------------------------------------------------------- |
| **OpenMP**   | Directive-based shared-memory multi-threading for intra-node CPU parallelism            |
| **Pthreads** | Explicit POSIX thread lifecycle and mutex synchronization benchmarks                    |
| **MPI**      | Distributed-memory message passing across multi-node compute topologies                 |
| **CUDA**     | NVIDIA GPU kernel programming for massively parallel SIMD acceleration workloads        |

### 19.5 Data Science, Machine Learning & Visualization

| Technology       | Role in Project Ecosystem                                                           |
| ---------------- | ----------------------------------------------------------------------------------- |
| **NumPy / Pandas** | High-performance array operations, tabular cleaning, and time-series aggregation  |
| **SciPy**        | Statistical hypothesis testing, distributions, and numerical optimization routines  |
| **Scikit-learn** | Preprocessing pipelines, baseline/ensemble regressors, cross-validation, and metrics|
| **XGBoost**      | Gradient-boosted decision trees optimized for structured tabular HPC telemetry      |
| **TensorFlow / PyTorch** | Deep neural network architectures for complex non-linear workload modeling  |
| **Joblib**       | Efficient binary serialization of trained Scikit-learn pipelines and scalers        |
| **Matplotlib / Seaborn** | Static and statistical visualization of distributions, correlations, and residuals|
| **Jupyter Notebook** | Interactive environment for exploratory data analysis and model prototyping     |

### 19.6 Application Serving, Persistence & MLOps

| Technology       | Role in Project Ecosystem                                                           |
| ---------------- | ----------------------------------------------------------------------------------- |
| **Streamlit**    | Interactive web UI for uploading job logs, inspecting EDA, and querying recommendations|
| **FastAPI / Flask** | High-throughput REST APIs serving real-time model predictions and `#SBATCH` configs|
| **PostgreSQL**   | Relational database persisting historical telemetry, model metadata, and audit logs |
| **MLflow**       | Tracks training hyperparameters, evaluation metrics, and versioned model artifacts  |
| **Docker / Apptainer** | Containerizes dependencies for portable, rootless execution on shared HPC clusters|
| **VS Code / Git / GitHub** | IDE, distributed version control, and collaborative repository hosting      |

---

## 20. Slurm and Linux Integration

### 20.1 Sample Slurm Batch Submission Script (`slurm/job_submission.sh`)

```bash
#!/bin/bash

#SBATCH --job-name=hpc_ai_training
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00

echo "=========================================="
echo "Job ID         : $SLURM_JOB_ID"
echo "Execution Node : $(hostname)"
echo "Allocated CPUs : $SLURM_CPUS_PER_TASK"
echo "Start Time     : $(date)"
echo "=========================================="

# Activate Python virtual environment
source .venv/bin/activate

# Execute ML training pipeline
python3 src/train_model.py

echo "Job execution completed at $(date)."
```

### 20.2 Operational Slurm Management Commands

```bash
# Submit batch script to scheduler
sbatch slurm/job_submission.sh

# Monitor active and queued jobs for current user
squeue -u "$USER"

# Inspect available cluster partitions and node states
sinfo -o "%P %a %l %D %t %c %m"

# Query accounting metrics for a specific completed job
sacct -j <JOB_ID> \
      --format=JobID,JobName,State,Elapsed,AllocCPUS,ReqMem,MaxRSS,ExitCode

# Cancel a running or pending job
scancel <JOB_ID>
```

---

## 21. Parallel and Distributed Computing

To evaluate how predictive models capture distinct parallel scaling behaviors, representative benchmark kernels are implemented across shared-memory, distributed-memory, and GPU paradigms.

### 21.1 Shared-Memory Parallelism (OpenMP)

```c
#include <stdio.h>
#include <omp.h>

int main(void) {
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        if (tid == 0) {
            printf("Executing OpenMP parallel region with %d threads.\n", nthreads);
        }
    }
    return 0;
}
```

**Compilation:**
```bash
gcc -O3 -fopenmp parallel/openmp/openmp_example.c -o openmp_example
```

### 21.2 POSIX Threads (Pthreads)

```c
#include <stdio.h>
#include <pthread.h>

void *worker(void *arg) {
    printf("POSIX worker thread executing.\n");
    return NULL;
}

int main(void) {
    pthread_t thread;
    pthread_create(&thread, NULL, worker, NULL);
    pthread_join(thread, NULL);
    return 0;
}
```

**Compilation:**
```bash
gcc -O3 parallel/pthreads/pthread_example.c -o pthread_example -pthread
```

### 21.3 Distributed-Memory Parallelism (MPI)

```c
#include <stdio.h>
#include <mpi.h>

int main(int argc, char **argv) {
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    printf("MPI process rank %d of %d active.\n", rank, size);

    MPI_Finalize();
    return 0;
}
```

**Compilation:**
```bash
mpicc -O3 parallel/mpi/mpi_example.c -o mpi_example
```

### 21.4 GPU Acceleration (CUDA)

CUDA kernels target compute-intensive matrix multiplications, stencil computations, and deep learning workloads on NVIDIA GPUs, allowing analysis of host-to-device memory transfer overhead and GPU utilization patterns.

---

## 22. Application Development and Deployment

### 22.1 Interactive Analytics Dashboard (`Streamlit`)
Provides researchers with an intuitive browser-based interface to:
* Upload raw `sacct` telemetry exports or connect to PostgreSQL job logs.
* Visualize historical CPU/memory efficiency distributions and waste heatmaps.
* Input prospective workload parameters and inspect AI-generated resource recommendations alongside confidence intervals.

### 22.2 Inference REST API (`FastAPI` / `Flask`)
Exposes low-latency programmatic endpoints for integration with job submission wrappers or CI/CD workflows:
* `POST /predict/runtime` — Returns estimated wall-clock duration in seconds.
* `POST /predict/memory` — Returns estimated peak `MaxRSS` in Megabytes.
* `POST /recommend/resources` — Returns constraint-validated CPU, memory, and wall-time suggestions formatted as `#SBATCH` flags.
* `GET /model/metrics` — Exposes latest validation benchmarks ($MAE$, $RMSE$, $R^2$) logged in MLflow.

### 22.3 Persistence & Experiment Tracking (`PostgreSQL` & `MLflow`)
* **PostgreSQL:** Stores normalized job telemetry, user feedback, and historical recommendation audit trails.
* **MLflow:** Logs dataset hashes, feature subsets, model hyperparameters, and evaluation metrics across iterative experiments.

### 22.4 Containerized Portability (`Docker` & `Apptainer`)
While **Docker** packages the web dashboard and API services for standard Linux servers, **Apptainer (Singularity)** enables rootless, privilege-safe execution of the Python ML inference stack directly on multi-tenant HPC compute nodes without violating cluster security policies.

---

## 23. Security, Reliability, and Data Management

* **Data Privacy & Authorization:** Collect only authorized Slurm accounting fields; anonymize sensitive user identifiers or proprietary job names where required by cluster governance.
* **Secrets Management:** Enforce strict `.gitignore` rules and environment variable injection (`.env`) so database credentials, API tokens, and SSH keys are never committed to version control.
* **Immutable Raw Data:** Maintain strict separation between raw `sacct` dumps (`data/raw/`) and cleaned feature tables (`data/processed/`) to guarantee reproducible ETL pipelines.
* **Fail-Safe Guardrails:** Validate all model outputs against hard cluster partition ceilings and apply conservative safety buffers so automated recommendations never instruct users to request invalid or dangerously low resources.

---

## 24. Expected Outcomes

Upon implementation and experimental validation, the project aims to deliver:
1. A structured, sanitized historical HPC workload dataset derived from Slurm telemetry.
2. Quantitative exploratory analysis identifying key drivers of CPU/memory over- and under-allocation.
3. Benchmarked regression models predicting job execution time and peak memory consumption without data leakage.
4. A constraint-aware resource recommendation engine generating calibrated `#SBATCH` configurations.
5. Comprehensive evaluation reports comparing baseline and ensemble ML models across $MAE$, $RMSE$, $R^2$, and simulated cluster resource savings.
6. An interactive Streamlit dashboard and FastAPI service demonstrating end-to-end decision support.

---

## 25. Challenges and Considerations

| Technical Challenge               | Engineering Mitigation Strategy                                              |
| --------------------------------- | ---------------------------------------------------------------------------- |
| **Incomplete / Noisy `sacct` Logs** | Implement robust step-consolidation parsers and explicit state filtering   |
| **Extreme Target Skewness**       | Apply $\log(1 + x)$ transformations and evaluate both raw and log-scale errors |
| **Hardware Heterogeneity**        | Include partition/node architecture metadata to normalize CPU speed differences|
| **Temporal Concept Drift**        | Use chronological train/test splits and schedule periodic model retraining   |
| **Target Data Leakage**           | Enforce strict schema validation separating pre-execution vs. post-hoc fields|
| **Risk of OOM / Timeout Failures**| Incorporate configurable safety margins and evaluate under-prediction rates   |
| **Non-Linear Parallel Scaling**   | Supplement historical logs with controlled OpenMP/MPI scaling benchmarks     |

---

## 26. Future Enhancements

1. **Automated Streaming Telemetry:** Integrate continuous ingestion from `slurmdbd` or Prometheus/Grafana node exporters.
2. **Quantile Regression & Uncertainty Quantification:** Replace point estimates with conformal prediction intervals or quantile regression forests to dynamically size safety margins based on prediction confidence.
3. **CLI Submission Wrapper (`sbatch-ai`):** Develop a drop-in command-line wrapper that intercepts user batch scripts, queries the FastAPI inference service, and displays inline resource optimization hints prior to `sbatch` dispatch.
4. **Source-Code & Binary Static Analysis:** Extract features directly from submitted job scripts (e.g., detecting `mpirun`, `OMP_NUM_THREADS`, input file sizes) using AST/regex parsers.
5. **GPU Telemetry Integration:** Incorporate NVIDIA DCGM metrics (SM utilization, VRAM footprint, NVLink bandwidth) for deep learning workload optimization.
6. **Multi-Cluster Transfer Learning:** Evaluate domain adaptation techniques to transfer pretrained performance models across HPC clusters with differing hardware architectures.

---

## 27. Installation and Environment Setup

### 27.1 Clone the Repository

```bash
git clone https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM.git
cd AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM
```

### 27.2 Configure Python Virtual Environment

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
```

### 27.3 Install Core Data Science and ML Dependencies

```bash
pip install numpy pandas scipy scikit-learn \
            matplotlib seaborn joblib jupyter \
            xgboost tensorflow torch
```

### 27.4 Install Application, API, and MLOps Packages

```bash
pip install streamlit fastapi flask \
            "uvicorn[standard]" mlflow \
            psycopg2-binary
```

### 27.5 Verify Compilers and Slurm Client Availability

```bash
# Verify C/C++ compilers
gcc --version
g++ --version

# Verify Slurm client utilities (requires configured HPC environment)
sbatch --version
squeue --version
sacct --version
```

---

## 28. Suggested Project Structure

```text
AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM/
│
├── data/
│   ├── raw/                        # Immutable Slurm sacct telemetry exports
│   └── processed/                  # Sanitized, feature-engineered datasets
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb
│
├── src/
│   ├── data_collection.py          # Automated sacct/sinfo extraction wrappers
│   ├── preprocess.py               # Unit normalization and step consolidation
│   ├── feature_engineering.py      # Leakage-free pre-submission feature builders
│   ├── train_model.py              # Model training, tuning, and MLflow logging
│   ├── predict.py                  # Inference pipeline for runtime and memory
│   ├── resource_recommendation.py  # Safety buffers and partition constraint logic
│   └── evaluation.py               # MAE, RMSE, R2, and resource-savings metrics
│
├── parallel/
│   ├── openmp/                     # Shared-memory C/C++ benchmarks
│   ├── pthreads/                   # POSIX threading benchmarks
│   ├── mpi/                        # Distributed-memory MPI benchmarks
│   └── cuda/                       # GPU acceleration kernels
│
├── scripts/
│   ├── collect_slurm_data.sh       # Scheduled Bash data extraction script
│   └── run_pipeline.sh             # End-to-end ETL and training orchestrator
│
├── slurm/
│   └── job_submission.sh           # Template Slurm batch script
│
├── app/
│   ├── streamlit_app.py            # Interactive analytics & recommendation UI
│   ├── api.py                      # FastAPI REST inference endpoints
│   └── flask_app.py                # Lightweight Flask web service
│
├── models/                         # Serialized model binaries (.joblib / .pkl)
├── results/                        # Evaluation metrics, plots, and benchmark reports
├── logs/                           # Slurm stdout/stderr execution logs
│
├── Dockerfile                      # Container definition for API/UI deployment
├── CMakeLists.txt                  # CMake build configuration for C/C++ benchmarks
├── Makefile                        # Build automation rules
├── requirements.txt                # Pinned Python package dependencies
├── .gitignore                      # Version control exclusion rules
└── README.md                       # Comprehensive project documentation
```

---

## 29. References and Documentation

### High-Performance Computing & Slurm
* [Slurm Workload Manager Documentation](https://slurm.schedmd.com/documentation.html)
* [Slurm Quick Start User Guide](https://slurm.schedmd.com/quickstart.html)
* [Slurm `sbatch` Manual](https://slurm.schedmd.com/sbatch.html)
* [Slurm `squeue` Manual](https://slurm.schedmd.com/squeue.html)
* [Slurm `sacct` Accounting Manual](https://slurm.schedmd.com/sacct.html)

### Linux Systems & Build Toolchains
* [Ubuntu Server Documentation](https://ubuntu.com/server/docs/)
* [GNU Bash Reference Manual](https://www.gnu.org/software/bash/manual/)
* [GCC Online Documentation](https://gcc.gnu.org/onlinedocs/)
* [CMake Reference Documentation](https://cmake.org/documentation/)

### Parallel & GPU Computing
* [OpenMP API Specifications](https://www.openmp.org/specifications/)
* [MPI Forum Standards](https://www.mpi-forum.org/)
* [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/)
* [POSIX Threads (`pthreads`) Linux Man Pages](https://man7.org/linux/man-pages/man7/pthreads.7.html)

### Machine Learning & Data Engineering
* [Scikit-learn User Guide](https://scikit-learn.org/stable/)
* [XGBoost Documentation](https://xgboost.readthedocs.io/)
* [TensorFlow Guides](https://www.tensorflow.org/learn)
* [PyTorch Documentation](https://pytorch.org/docs/stable/)
* [NumPy](https://numpy.org/doc/) | [Pandas](https://pandas.pydata.org/docs/) | [SciPy](https://docs.scipy.org/doc/scipy/) | [Joblib](https://joblib.readthedocs.io/)

### Visualization, Deployment & MLOps
* [Matplotlib](https://matplotlib.org/stable/) | [Seaborn](https://seaborn.pydata.org/) | [Jupyter](https://docs.jupyter.org/)
* [Streamlit Documentation](https://docs.streamlit.io/)
* [FastAPI Documentation](https://fastapi.tiangolo.com/)
* [Flask Documentation](https://flask.palletsprojects.com/)
* [PostgreSQL Documentation](https://www.postgresql.org/docs/)
* [MLflow Documentation](https://mlflow.org/docs/latest/)
* [Docker Documentation](https://docs.docker.com/) | [Apptainer Documentation](https://apptainer.org/docs/)

---

## 30. Author

**Pratik Abhang**  
**Areas of Interest:** High-Performance Computing | Artificial Intelligence | Machine Learning | Parallel Computing | Linux Systems | Software Engineering

<p align="left">
  <a href="https://github.com/pratikabhang">
    <img src="https://img.shields.io/badge/GitHub-pratikabhang-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Profile">
  </a>
</p>

**Project Repository:**  
[AI-Driven HPC Job Performance Prediction and Intelligent Resource Recommendation System](https://github.com/pratikabhang/AI-DRIVEN-HPC-JOB-PERFORMANCE-PREDICTION-AND-RESOURCE-RECOMMENDATION-SYSTEM)

---


---

## Final Publication Checklist

Before treating this as a formally verified project report, check the repository and attach evidence for the following:

- [ ] Confirm the canonical GitHub repository and project/version tag.
- [ ] Run the current test suite and replace the conflicting 249 / 172 counts with the verified result.
- [ ] Attach the latest acceptance report and test log.
- [ ] Clearly label archived 1-vCPU measurements separately from measurements collected on the target multi-node cluster.
- [ ] Run the cluster pipeline on the actual target cluster before making multi-node scaling claims.
- [ ] Keep CUDA, OpenVINO, Streamlit, FastAPI, PostgreSQL, MLflow, XGBoost, TensorFlow, and PyTorch labelled as optional/proposed unless the delivered repository and test evidence confirm they are implemented and tested.
- [ ] Preserve the limitations on model generalisation and the fixed-validation MAPE result when presenting model performance.
- [ ] Confirm team details, guide name, and contact information before external publication.

**Editorial rule:** Do not present illustrative recommendation values, proposed architecture components, archived single-node results, or unverified optional features as live cluster results or production-validated capabilities.

---

<p align="center">
  <strong>LEARN • DEVELOP • ANALYSE • PREDICT • OPTIMIZE</strong><br>
  <em>Exploring the convergence of Artificial Intelligence, Machine Learning, and High-Performance Computing to enable intelligent workload analysis, performance prediction, and cluster resource optimization.</em>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:1D4ED8,100:06B6D4&height=100&section=footer" alt="Footer Banner" width="100%">
</p>
