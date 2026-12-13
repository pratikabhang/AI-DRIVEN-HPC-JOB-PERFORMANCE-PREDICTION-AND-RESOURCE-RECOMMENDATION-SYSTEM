> **Cluster deployment:** the advisor (Flask, models, SQLite, `sbatch` client) runs on the master; jobs run on the workers via SLURM. New module `cluster.py` (topology from `sinfo`, node placement, per-node memory) and `cluster_check.py` (`hpcadv check-cluster`); `slurm.make_jobspec` turns a workload into a multi-node job. See `10_CLUSTER_GUIDE.md`.

# 03 - Architecture

```
 user/browser -> Flask (validate, CSRF) -> Predictor (runtime + risk) -> Recommender -> script generator -> sbatch | local runner | mock
                         ^                                                                                      |
                         |                    SQLite (workloads, predictions*, recommendations, jobs, results, runs, models)   v
                 retrain gate <- dataset (raw CSV, append-only) <- feedback (measured result, error %)  <- benchmark (seq/OpenMP/MPI)
```
`predictions` rows are immutable (SQLite triggers) so old predictions are never overwritten by a new model.

## Modules (synopsis M1-M12) -> files
| Module | File(s) |
|---|---|
| M1 benchmark engine | `benchmarks/sequential/matmul_seq.c`, `openmp/matmul_omp.c`, `mpi/matmul_mpi.c`, `common/matgen.h`, `cuda_optional/matmul_cuda.cu` (unverified) |
| M2 experiment automation | `src/hpcadvisor/collect.py` (profiles smoke/quick/full; local or `sbatch --wait`; resumable) |
| M3 metrics collector | `runner.py` (wait4 + `/usr/bin/time`), `parsing.py`, `scheduler.py::outcome_from_slurm` |
| M4 preprocessing | `dataset.py`, `features.py` |
| M5 runtime prediction | `models.py::train_runtime`, `predict.py` |
| M6 risk classification | `models.py::train_risk`, `predict.py::heuristic_risk` |
| M7 recommendation | `recommend.py` |
| M8 SLURM generator/submitter | `slurm.py`, `scheduler.py::SlurmScheduler` |
| M9 job monitor/result reader | `jobs.py::JobService.refresh`, `cli.py monitor` |
| M10 database | `database.py`, `database/migrations/001_initial.sql` |
| M11 web/API | `web/app.py`, `templates/`, `static/` |
| M12 feedback/retraining | `feedback.py` |
| analysis/plots | `analysis.py` |

## Execution modes (never mixed up)
| Mode | What runs | Recorded as | Use |
|---|---|---|---|
| `slurm` | real `sbatch/squeue/scontrol/sacct/scancel` | `execution_mode=slurm`, scheduler id stored | production/cluster, dataset-slurm |
| `local` | direct process on this machine (no scheduler) | `execution_mode=local` | development, default dataset collection |
| `mock` | simulated lifecycle | `execution_mode=mock`, banner in UI, **never** added to training data | automated tests only |

## Database (schema v1)
workloads - predictions (immutable) - recommendations - job_submissions - results - benchmark_runs - model_versions - evaluations - schema_version.
Foreign keys on, CHECK constraints, indexes on joins, WAL journal, parameterised SQL only, transactions via `Database.tx()`.
Backup: `make backup` (SQLite online backup API) -> `database/backups/`.

## Security design
Allow-listed application names; numeric ranges; consistency rules; fixed script template; SLURM commands allow-listed, `shell=False`, bounded timeouts,
numeric-only job ids; CSRF token on HTML forms, JSON-only API; CSP/`X-Frame-Options`/`nosniff` headers; secret key from environment; web app bound to localhost;
generated scripts mode 0750; no user text ever reaches a shell.
