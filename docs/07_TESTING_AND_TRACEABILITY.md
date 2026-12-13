> **Cluster version:** `tests/test_cluster.py` adds 28 tests (172 in total): sinfo parsing, node placement, per-node memory, multi-node scripts (mpirun / srun / hostfile), emulated TIMEOUT / OOM outcomes, the multi-node dataset matrix, old-CSV compatibility and the dashboard on a simulated 3-node cluster. They need no SLURM. Real multi-node behaviour is checked on the cluster by `make cluster-check` (not by pytest). The figures below (144 tests, 80 s, 1 vCPU) are from the original build machine.

# 07 - Testing and requirements traceability

## Commands
```bash
make lint                       # ruff: "All checks passed!"
make test                       # 144 tests (~80 s on 1 vCPU incl. real SLURM jobs)
make acceptance                 # reports/acceptance_report.md (PASS / NOT MET against synopsis targets)
.venv/bin/python -m pytest tests/test_benchmarks.py -v        # one file
.venv/bin/python -m pytest -m slurm -v                        # only real-SLURM tests (skipped automatically if no controller)
```
**Actual result (Ubuntu 24.04, 1 vCPU, GCC 13.3, Open MPI 4.1.6, SLURM 23.11.4, Python 3.12):** `144 passed in 79.96s`, 0 failed, 0 skipped
(`reports/test_results_verbose.txt`). Real SLURM tests ran (not skipped) because a single-node SLURM was running; without a running controller the 3 real-SLURM tests are skipped automatically (re-verified from a clean extraction of the ZIP: 141 passed, 3 skipped with SLURM stopped; 144 passed with it running). The CUDA source was **not** compiled (no GPU/nvcc).

## Test files
| File | Covers |
|---|---|
| test_parsing_and_math.py | sacct/time/RESULT parsers, days and K/M/G suffixes, speedup/efficiency/Karp-Flatt/Amdahl, memory formula, wall-time rounding |
| test_validation.py | allow-list, injection string, ranges, types, consistency, hardware limits |
| test_benchmarks.py | seq = OpenMP = MPI checksums, seed reproducibility, bad arguments, MPI no-hang, OOM / TIMEOUT / missing-binary handling, oversubscribed MPI |
| test_dataset_models.py | cleaning, duplicates, outliers, labels, missing columns, synthetic exclusion, model metadata, baselines beaten, leakage-free split, reproducibility, artifact round-trip, class-imbalance guard |
| test_predict_recommend.py | fallback labelling, heuristic risk, trained-model labelling, extrapolation warning, latency, hard constraints, no-valid-configuration, goals |
| test_database.py | migrations, constraints, SQL-injection-safe storage, immutable predictions, FKs, rollback, upsert, import, registry, backup |
| test_slurm.py | script content (matches synopsis example), injection rejection, partition validation, permissions, command allow-list, real `sbatch --test-only` |
| test_jobs_feedback.py | mock lifecycle, error calculation, result pending, cancel, failed jobs, hardware limits, local real run feeding the dataset, retraining skip/failure/reject/promote, old predictions preserved |
| test_web_api.py | all pages, CSRF, headers, API valid/invalid, TC-06/07/08/10, submit + poll |
| test_end_to_end.py | predict -> recommend -> submit -> run -> measure -> compare -> dataset, via the web app |
| test_startup_and_slurm_integration.py | dependency versions, config errors, CLI check-env, **real SLURM job end-to-end and cancel** |

## Synopsis test cases TC-01 ... TC-15
| TC | Result | Where |
|---|---|---|
| 01 seq/OpenMP/MPI agree | pass (rel. 1e-9, n=200, 3 ranks) | test_benchmarks::test_sequential_openmp_mpi_agree |
| 02 MPI n not divisible by p | **improved**: handled via `MPI_Scatterv`; bad arguments abort cleanly without hang | test_benchmarks (two tests) |
| 03 spread of 3 repetitions < 5 % | **not met on this machine**: median spread 8 %, max 27 % (shared 1-vCPU VM) - reported, not hidden | `reports/performance_table.csv` |
| 04 parse sacct incl. days, suffixes | pass | test_parsing_and_math |
| 05 script accepted by `sbatch --test-only` | pass (real) | test_slurm::test_real_sbatch_test_only... |
| 06 invalid input -> 400 | pass | test_web_api |
| 07 injection attempt rejected | pass | test_validation, test_slurm, test_web_api |
| 08 `/api/predict` < 1 s | pass (35 ms median) | test_web_api, `reports/overhead.json` |
| 09 memory far below need -> HIGH risk | pass | test_predict_recommend |
| 10 recommendation for n=4000 MPI | pass | test_web_api::test_api_recommend |
| 11 memory-limit exceeded -> OUT_OF_MEMORY stored | pass (rlimit emulation, 36 real rows) | test_benchmarks, dataset |
| 12 short time limit -> TIMEOUT stored | pass (41 real rows) | test_benchmarks, dataset |
| 13 full loop, stored error = manual error | pass (local real run and real SLURM run; mock for lifecycle) | test_end_to_end, test_jobs_feedback, test_startup_and_slurm_integration |
| 14 retrain keeps old version | pass | test_jobs_feedback |
| 15 sacct empty -> "result pending" | pass | test_jobs_feedback |

## Requirements traceability matrix
| Requirement (prompt / synopsis) | Implementation | Verification |
|---|---|---|
| C/C++ sequential baseline, validated input, timing, errors (FR-03) | `benchmarks/sequential/matmul_seq.c`, `common/matgen.h` | test_benchmarks |
| OpenMP, configurable threads, correctness (FR-03) | `benchmarks/openmp/matmul_omp.c` | test_benchmarks |
| MPI, scatter/bcast/gather, verification | `benchmarks/mpi/matmul_mpi.c` | test_benchmarks |
| Optional CUDA only when available | `benchmarks/cuda_optional/matmul_cuda.cu` | **unverified** (no GPU) |
| Controlled dataset, repetitions, warm-up, failed runs (FR-04, O4) | `collect.py`, `runner.py` | test_benchmarks, dataset in `data/raw/` |
| Dataset validation, duplicates, missing values, outliers (FR-06) | `dataset.py` | test_dataset_models |
| Measured vs synthetic separation | `data_origin`, `synthetic.py`, `dataset.load_raw` | test_dataset_models |
| Runtime regression: Dummy, Linear, RF, metrics, persistence (FR-07) | `models.py`, `predict.py` | test_dataset_models, test_predict_recommend |
| Leakage prevention, seeds, versions | `models.group_key/validation_mask`, metadata JSON | test_dataset_models |
| Risk classifier with documented target, imbalance guard, heuristic fallback (FR-08) | `models.train_risk`, `predict.heuristic_risk` | test_dataset_models, test_predict_recommend |
| Resource recommendation with hard constraints and explanations (FR-09) | `recommend.py` | test_predict_recommend |
| SLURM script generation (FR-10) | `slurm.py` | test_slurm |
| sbatch/squeue/sacct/scancel, safe subprocess (FR-11, FR-05) | `scheduler.py`, `slurm.run_cmd` | test_slurm, test_startup_and_slurm_integration |
| SQLite schema, FK, migrations, immutability, backup (FR-12) | `database/migrations/001_initial.sql`, `database.py` | test_database |
| Flask pages and API, CSRF, validation (FR-01/02/13) | `web/app.py`, `templates/` | test_web_api, test_end_to_end |
| Actual vs predicted, source label | `templates/compare.html`, `feedback.compare` | test_jobs_feedback, test_web_api |
| Graphs: runtime, speedup, efficiency, weak scaling, P-vs-A, residuals, importance, confusion (FR-14) | `analysis.py` | `reports/figures/*.png` (generated by `make report`) |
| Feedback loop + gated retraining (FR-15, O10) | `feedback.py` | test_jobs_feedback |
| Overhead evaluation (synopsis 29.2) | `scripts/measure_overhead.py` | `reports/overhead.json` |
| Ubuntu setup and troubleshooting | `scripts/setup_ubuntu.sh`, `docs/02`, `docs/08` | executed on Ubuntu 24.04 |
