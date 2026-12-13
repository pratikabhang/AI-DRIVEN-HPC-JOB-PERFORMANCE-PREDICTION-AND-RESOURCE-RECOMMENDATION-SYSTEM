# 09 - Six-step demo script, presentation preparation and viva questions

## Before the demo (10 minutes)
`make check && make dataset-quick && make dataset && make train && make report` - then `make run`; keep a second terminal for `make slurm-setup` (if SLURM is needed) and `watch squeue`.
Set `[scheduler] mode = "slurm"` for the real-scheduler demo (or `local` if SLURM is not available - **say which one you use**).

## The six steps
1. **Enter workload** (Advisor page): application *OpenMP*, n = 1024, 1 core, 1 GB -> validation messages for invalid input (try `abc`).
2. **Predict**: runtime, upper estimate, source badge (trained model / baseline / fallback), risk level and whether it is a trained or *heuristic* score.
3. **Recommend**: table of all candidates, excluded ones in red with the reason, chosen one highlighted, explanation sentence, comparison with "request the maximum".
4. **Submit**: generated SLURM script -> *Submit recommended job* -> job page (PENDING -> RUNNING -> COMPLETED; auto-refresh).
5. **Run**: show `squeue`, `jobs/hpcadv_*.out` (RESULT and TIMEV lines).
6. **Compare**: job page and *Actual vs predicted* page - actual runtime, absolute and % error, model version; the row was appended to `data/raw/feedback_runs.csv`; show `make retrain` (skipped until enough new data; promotion gate).
Closing line: *"The model is useful only when we compare its prediction with the real HPC run."*

## Slide order (matches `presentation/HPC_AI_Advisor_Presentation.pptx`)
Title - problem - solution loop - architecture - benchmarks - dataset - models - recommendation - SLURM - dashboard/API - results - validation honesty - testing - limitations - future scope - demo - Q&A.

## Viva questions with short answers
1. *Why matrix multiplication?* Known cost 2n^3, regular, easy to verify; the pipeline, not the application, is the contribution.
2. *Speedup/efficiency formulas?* S = T(1)/T(p); E = S/p; here T(1) = sequential runtime of the same n; p = threads or processes.
3. *Why is your measured speedup about 1?* The build machine has 1 vCPU; workers > cores are oversubscribed and flagged. Real scaling needs >= 8 cores - the matrix is ready (`make dataset-full`).
4. *Why does MPI use more memory?* B is copied to every rank: (p+4) n^2 doubles vs 3 n^2.
5. *Why log-transform runtime?* Time grows as n^3 (power law); log turns it linear, so linear regression can extrapolate and errors are relative.
6. *Why can't Random Forest extrapolate?* Trees predict averages of seen values; our test (train <= 1024, test 1536/2048) gave MAPE 14.7 % (linear) vs 79.8 % (RF).
7. *How did you avoid leakage?* Grouped CV by (application, size), fixed hash-based validation groups never used for fitting, repeated runs never split.
8. *Is your risk probability calibrated?* No - calibration was not evaluated; it is a score; levels are LOW/MEDIUM/HIGH thresholds.
9. *Where do failures come from?* Real runs: memory-limited (prlimit emulation) and time-limited (kill) sweeps - 36 OOM, 41 TIMEOUT. Not invented. They are deterministic by design, which is a limitation.
10. *What if no failures exist?* Classifier is not trained (guard); labelled heuristic rules are used.
11. *Why is the validation MAPE (20.9 %) worse than CV (12.8 %)?* Validation groups are dominated by sub-70 ms runs where start-up jitter is large; MAE is only 3 ms.
12. *What does the recommendation optimise?* Fastest candidate with efficiency >= 70 % subject to risk <= 0.30, deadline, memory budget and core limits; or fastest / cheapest modes.
13. *How is wall time chosen?* max(1.5 x prediction, upper estimate) + 30 s, rounded up to a minute.
14. *How is command injection prevented?* Allow-listed names, numeric validation, fixed template, `shell=False`, allow-listed SLURM commands, numeric job ids.
15. *What is CSRF?* Cross-site request forgery; forms carry a session token; the JSON API refuses non-JSON bodies.
16. *Local vs SLURM vs mock?* Recorded in `execution_mode`; mock never enters datasets.
17. *Why SQLite?* Zero-admin, transactional, enough for thousands of rows; schema is portable to MySQL.
18. *How does retraining stay safe?* Needs new data, validated on the same fixed groups, promoted only if not worse; old versions kept; predictions immutable.
19. *Amdahl vs Gustafson?* Fixed-size vs scaled-size speedup; weak scaling uses n ~ p^(1/3).
20. *Karp-Flatt?* e = (1/S - 1/p)/(1 - 1/p): measured serial fraction; growing e signals overhead.
21. *What is `OMP_PROC_BIND`?* Pins threads to cores to reduce noise.
22. *Why `/usr/bin/time`?* sacct may be absent; gives peak memory accurately (child rusage inherits the parent's high-water mark otherwise).
23. *What would you do with a GPU?* Compile `matmul_cuda.cu` (provided, unverified), add rows with `gpu=1`, compare including transfer time.
24. *Limitations?* One machine, one application, small dataset, heuristic labels from sweeps, 1-vCPU measurements, no queue-time prediction.
25. *Future scope?* More applications, hardware features, uncertainty (conformal), energy, Open OnDemand plug-in, containers.


## Cluster demo (1 master + 3 workers)
1. `make cluster-info` - show the detected topology (3 nodes x cores x RAM).  `make cluster-check` - real 1-node and 2-node MPI jobs.
2. Advisor page: MPI, n = 4096, goal *fastest*: the candidate table now has a **nodes** column; OpenMP candidates above one node's cores are excluded ("OpenMP runs on ONE node").
3. Submit; `watch squeue` shows the job on `worker1,worker2`; the job output has `NODELIST,...` and one `TIMEV` line per rank.
4. Viva answers: *Why is `--mem` converted?* SLURM's `--mem` is per node and rank 0 holds extra matrices. *Why can't OpenMP use 12 threads?* Shared memory ends at the node boundary. *Why `--exclusive`?* clean timings. *What proves it works on the cluster?* `make cluster-check`, then the measured dataset.
