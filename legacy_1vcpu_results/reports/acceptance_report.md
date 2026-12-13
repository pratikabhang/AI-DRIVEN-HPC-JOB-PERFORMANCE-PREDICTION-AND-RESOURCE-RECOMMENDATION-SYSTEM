# Acceptance report

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 1 physical core(s).

| Area | Criterion | Result | Detail |
|---|---|---|---|
| Benchmark | sequential/OpenMP/MPI binaries built | **PASS** | matmul_seq, matmul_omp, matmul_mpi |
| Testing | full automated test suite passes (reports/test_results.txt) | **PASS** | 144 passed in 58.90s |
| Dataset | >= ~300 measured rows | **PASS** | 318 rows (77 failed runs included) |
| Dataset | failed / risky runs included | **PASS** | {'SUCCESS': 241, 'TIMEOUT': 41, 'OUT_OF_MEMORY': 36} |
| Dataset | every row traceable to a SLURM job ID | **NOT MET** | execution modes: {'local': 318} (local rows carry run_id, not a job ID) |
| Runtime model | grouped-CV MAPE <= 15 % | **PASS** | 12.8 % (linear_log) |
| Runtime model | fixed-validation MAPE <= 15 % | **NOT MET** | 20.9 % on 45 unseen-group rows |
| Runtime model | unseen-size (extrapolation) MAPE <= 15 % | **PASS** | 14.7 % (train <= 1024, test [1536, 2048]) |
| Runtime model | better than baselines | **PASS** | MAE 0.170s vs mean-baseline 1.111s |
| Risk model | recall of failure class >= 0.90 | **PASS** | 0.929 (CV, random_forest) |
| Risk model | F1 >= 0.85 | **PASS** | 0.945; precision 0.963; confusion tn/fp/fn/tp = 173/2/4/52 |
| Performance | prediction latency < 1 s | **PASS** | 22.4 ms per prediction |
| Recommendation | valid configuration within hardware limits | **PASS** | Selected matmul_omp with 1 core(s), 0.125 GB, time limit 60s: fastest candidate with parallel efficiency >= 70%. Predicted runtime 0.480s (u |
| SLURM | SLURM installed and controller reachable | **PASS** | real sbatch used in tests when True |
