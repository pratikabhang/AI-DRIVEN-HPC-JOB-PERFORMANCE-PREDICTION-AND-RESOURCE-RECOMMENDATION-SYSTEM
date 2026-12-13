const L = require("./lib");
const { p, h2, h3, bl, nl, tbl, gap, img, code, callout, W } = L;
const FIG = "/home/claude/hpc-ai-advisor/reports/figures/";
const SHOT = "/home/claude/hpc-ai-advisor/screenshots/";

module.exports = function (H1, F) {
  const o = [];
  const add = (...x) => x.forEach((e) => (Array.isArray(e) ? o.push(...e) : o.push(e)));
  const oh = F.overhead;

  add(H1("1. Project Title"),
    p("**AI-Driven HPC Job Performance Prediction and Resource Recommendation System**", { size: 26 }),
    p("Predict \u2192 Run \u2192 Measure \u2192 Compare \u2192 Improve  |  OpenMP \u00b7 MPI \u00b7 SLURM \u00b7 Machine Learning \u00b7 Flask \u00b7 SQL"),
    p("Academic project of the C-DAC HPC + AI programme. Source requirements: the project discussion presentation \u201cAI-Assisted HPC Job Performance Prediction & Resource Recommendation\u201d and the approved synopsis. Source code, data, models, tests and scripts are delivered in the accompanying ZIP (hpc-ai-advisor_final.zip); repository: https://github.com/pratikabhang/CDAC-ACC-HPC-AI-PROJECT."));

  add(H1("2. Abstract"),
    p("Users of a shared HPC cluster must declare CPU cores, memory and a wall-time limit before a job runs, but rarely know the true needs. Over-requests waste the cluster and lengthen queues; under-requests end in TIMEOUT or OUT_OF_MEMORY and lost work. This project builds a complete, closed-loop system that **predicts job runtime and execution risk, recommends cores/memory/wall time, generates and submits a SLURM job script, measures the real run and compares it with the stored prediction** so that the models can be improved from real results."),
    p("A matrix-multiplication benchmark in C (sequential, OpenMP, MPI) is run under controlled conditions. **318 measured runs** (241 successful, 41 TIMEOUT, 36 OUT_OF_MEMORY) form the dataset. A log-linear regression model predicts runtime (grouped cross-validation MAPE 12.8 %, unseen-size MAPE 14.7 %, fixed-validation MAPE 20.9 %); a Random Forest classifies job failure (cross-validated recall 0.93, precision 0.96, F1 0.95). A constrained recommendation engine, a SQLite history, a Flask dashboard with REST API, a gated retraining process and **144 automated tests (all passing, including real SLURM jobs)** complete the system."),
    p("All measurements were taken on a single-vCPU Ubuntu 24.04 machine, so multi-worker runs are oversubscribed and no parallel-scaling claim is made; the project ships the full benchmark matrix for a real multi-core node or cluster. Limitations are stated openly throughout."));

  add(H1("3. Introduction"),
    p("High Performance Computing (HPC) combines many processors to solve problems that are too large or too slow for one computer. An HPC cluster is shared: users describe what a program needs (cores, memory, GPUs, maximum running time) in a batch script and give it to a scheduler such as SLURM [1], which queues the job, places it, and stops it when it exceeds the declared limits."),
    p("The difficulty is that the request must be written **before** the job runs. Research on real supercomputer logs shows that user estimates are often far from the truth and that predictions learned from past jobs can be better [2][3][4][5]. This project turns that idea into a small but complete teaching system: real parallel code produces real measurements; machine-learning models learn from them; and the models' output controls the next HPC run."),
    callout("**Key idea.** The data is produced by real HPC runs, and the ML output is used to control the next HPC run. The strongest part of the project is the feedback loop: Predict \u2192 Run \u2192 Measure \u2192 Compare \u2192 Improve."));

  add(H1("4. Background of the Project"),
    ...bl(["**Batch scheduling.** SLURM allocates resources from a queue and enforces limits (wall time, memory). Job states include PENDING, RUNNING, COMPLETED, FAILED, TIMEOUT, OUT_OF_MEMORY, CANCELLED.",
      "**Parallel programming.** OpenMP runs many threads in one shared address space; MPI runs processes with separate memory that exchange messages. Both are used on the same kernel so their cost and memory behaviour can be compared.",
      "**Runtime prediction research.** History-based and machine-learning predictors have been used to improve backfill scheduling [2][3][4][5]. This project applies the same idea at a teachable scale and adds a risk flag, a recommendation and a ready-to-run script.",
      "**Why a benchmark.** Matrix multiplication costs about 2n\u00b3 floating-point operations and has well-known parallel forms, so predictions can be checked against theory instead of being trusted blindly."]));

  add(H1("5. Problem Statement"),
    p("When a user submits a job, four things must be guessed in advance: number of CPU cores, memory, GPU need and wall time. The scheduler cannot correct a bad guess; it trusts the request."),
    tbl(["Wrong request", "Effect on the user", "Effect on the cluster"], [
      ["Over-request (large \u201csafe\u201d values)", "Long queue wait; allocation charged for unused resources", "Reserved but idle resources; other jobs wait"],
      ["Under-request: memory", "Job killed with OUT_OF_MEMORY; work lost", "CPU time wasted on a job that must be re-run"],
      ["Under-request: time", "TIMEOUT; guess again and resubmit", "Same compute paid twice"],
      ["Poor parallel configuration", "Little speedup or low efficiency (Amdahl [6])", "Occupied cores do little useful work"],
      ["No learning from past runs", "Same mistakes repeated", "Measurement data never becomes knowledge"]], [2400, 3300, 3326]),
    gap(), callout("**Problem statement.** There is no simple, data-driven tool that, before submission, tells a user how long a job is likely to run, whether it is at risk of failing, and which resources to request \u2014 and that then checks its own predictions against the real run so that it can improve."));

  add(H1("6. Exact Problem Definition"),
    p("A job is described by a workload descriptor **x** = (application, problem size n, cores c, OpenMP threads t, MPI processes p, memory m in GB, GPU flag g). The system must produce four outputs:"),
    ...nl(["Predicted runtime T_pred(x) in seconds (regression).", "Risk class and score shown as LOW, MEDIUM or HIGH (classification).",
      "Recommended configuration r* = (cores, threads or processes, memory, wall time) chosen from candidates (constrained search).",
      "A valid SLURM job script for r*, and after execution a comparison of T_pred with T_actual (integration and validation)."]),
    p("Recommendation as constrained search over a small candidate list:"),
    ...code("choose r minimising cost(r) = c x T_pred(w, r)               (core-seconds)\nsubject to  T_pred(w, r) <= D (optional deadline),  P(job fails | w, r) <= tau,\n            memory >= 1.5 x estimated need,  cores <= allocatable cores"),
    tbl(["Sub-problem", "Input \u2192 Output", "Success measure"], [
      ["P1 runtime prediction", "x \u2192 T_pred (s)", "MAE, RMSE, MAPE, R\u00b2 on unseen groups; must beat baselines"],
      ["P2 risk classification", "x \u2192 failure score / level", "precision, recall, F1, confusion matrix (failure recall most important)"],
      ["P3 resource recommendation", "workload, deadline \u2192 cores, memory, wall time", "valid, within hardware limits, explained"],
      ["P4 SLURM integration", "configuration \u2192 script, job id, record", "accepted by sbatch; result read back"],
      ["P5 feedback and validation", "T_pred, T_actual \u2192 error, new version", "error shown per job; no regression after retraining"]], [2300, 3000, 3726]),
    gap(), p("**Not attempted:** replacing the SLURM scheduler, predicting queue waiting time, predicting arbitrary applications, or beating optimised BLAS libraries."));

  add(H1("7. Existing System"),
    ...bl(["Resource requests are written from habit, copied from a colleague, or set to a large \u201csafe\u201d value.",
      "The scheduler enforces the request but cannot judge it; user-supplied run-time estimates are known to be unreliable [2].",
      "SLURM accounting (sacct) records elapsed time, CPU time and MaxRSS for every job, but this data usually stays in logs.",
      "Research prototypes predict runtimes from production logs of large machines [3][4][5]; they are not packaged as a teachable end-to-end tool with a risk flag, recommendation and script generator."]));
  add(H1("8. Limitations of the Existing System"),
    ...bl(["No advance warning of memory or time failures; problems appear only after the job is killed.",
      "Resource requests are not data-driven and not explained.", "Job scripts are written by hand and error-prone.",
      "Finished-job measurements are not compared with any expectation and are not reused.", "Students see OpenMP, MPI, SLURM and machine learning as separate subjects."]));

  add(H1("9. Proposed System"),
    p("A closed-loop pipeline of five parts connected by data:"),
    tbl(["Part", "What it does", "Technology"], [
      ["1 Benchmark engine", "Runs one workload in sequential, OpenMP and MPI form; measures time, memory and checks correctness", "C, OpenMP, MPI"],
      ["2 Dataset builder", "Executes a reproducible experiment matrix (local or through SLURM); one row per run", "Python, SLURM, CSV"],
      ["3 ML layer", "Runtime regression and failure-risk classification", "pandas, scikit-learn"],
      ["4 Recommendation + job generator", "Evaluates candidates with the models under hard constraints; writes the SLURM script", "Python"],
      ["5 Application layer", "Web form, REST API, history database, graphs; compares prediction with the real run; gated retraining", "Flask, SQLite, matplotlib"]], [2300, 4600, 2126]),
    gap(), p("**Key design decisions:** (1) the project generates its own dataset; (2) simple, explainable models first, with baselines; (3) two models, because a job can have a good predicted runtime and still be risky; (4) recommendation by search, not guesswork; (5) SLURM is part of the loop; (6) the minimum complete loop first \u2014 CUDA/OpenVINO only after the core works; (7) never fabricate: measured, synthetic and mock data are labelled and kept apart."));
  add(H1("10. Need for the Proposed System"),
    ...bl(["Every wasted core-hour and every killed job costs time, energy and money; one oversized request delays other users.",
      "Beginners lack intuition for memory and time needs: for example, the MPI version keeps B on every rank, so its memory is (p+4)\u00b7n\u00b2 doubles versus 3\u00b7n\u00b2 for OpenMP.",
      "Accounting data already exists and is a natural, free source of training data.", "A single demo that shows prediction, risk, recommendation, submission, execution and validation is easy to explain and assess."]));

  add(H1("11. Real-World Scenario"),
    p("A university cluster is shared by about 150 users; each node has 32 cores and 128 GB. A postgraduate student, Priya, must multiply two 8000 \u00d7 8000 matrices with an MPI program she has never measured."),
    tbl(["Choice", "Request", "Result"], [
      ["A. \u201cBe safe\u201d", "32 cores, 128 GB, 4 hours", "Long queue wait; most memory and cores idle; other users delayed"],
      ["B. \u201cKeep it small\u201d", "2 cores, 2 GB, 5 minutes", "MPI needs (p+4)\u00b78n\u00b2 bytes = 6\u00d7512 MB = 3 GB \u2192 job killed with OUT_OF_MEMORY"]], [2000, 2800, 4226]),
    gap(), p("Neither Priya nor the administrator has a tool that says in advance: \u201cfor this size, 8 cores and 16 GB are a good request, the run takes about 35 s, and the risk is low.\u201d"));

  add(H1("12. Scenario-Based Solution"),
    p("With the system, Priya follows the six-step demo: (1) enter the workload, (2) predict runtime and risk, (3) receive a recommendation, (4) submit the generated script, (5) the benchmark runs, (6) the system compares the real run time with the prediction and stores it for retraining. If she had typed 2 cores and 2 GB, the risk step would report HIGH (memory below the estimated need) and the recommendation would raise the memory before any job is submitted."),
    h2("12.1 A real measured example from this implementation"),
    p("On the build machine, an OpenMP job (n = 1024, 1 core, 0.5 GB) was predicted, submitted through **real sbatch** (SLURM job 39), and read back:"),
    tbl(["Item", "Value"], [["Predicted runtime (runtime_v1, trained model)", "0.480 s"], ["Actual runtime (program RESULT line)", "0.518 s"],
      ["Absolute error / percentage error", "0.0376 s  /  |0.518 \u2212 0.480| / 0.518 = 7.3 %"], ["Peak memory (/usr/bin/time)", "0.026 GB"], ["Final state", "COMPLETED (source: scontrol + program output + time wrapper)"]], [4300, 4726]),
    gap(), p("Relative errors are larger for very short runs (a few milliseconds), where process start-up jitter dominates \u2014 see Section 44.", { italics: true }),
    p("Generated script (OpenMP, 1 core):"),
    ...code("#!/bin/bash\n#SBATCH --job-name=hpcadv_matmul_omp\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=1\n#SBATCH --mem=512M\n#SBATCH --time=00:01:00\n#SBATCH --output=<jobs_dir>/%x_%j.out\n...\nexport OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK\nexport OMP_PROC_BIND=close\nexport OMP_PLACES=cores\n$TIMECMD <project>/build/bin/matmul_omp 1024 42"));

  add(H1("13. Aim of the Project"),
    p("To design, implement and validate a closed-loop, AI-assisted system that, for a parallel benchmark workload under SLURM, predicts the runtime and the risk of a job before submission, recommends a CPU/thread/memory configuration, generates the SLURM job script, and checks the prediction against the real execution so that the models can be improved from actual results."));
  add(H1("14. Motivation"),
    ...bl(["Real cost of wrong requests (time, energy, money, other users' waiting time).", "Evidence from research that history-based prediction beats user estimates [2][3][5].",
      "A gap in learning: parallel programming, schedulers and ML are taught separately.", "SLURM accounting data is free but usually discarded.",
      "Industry relevance: HPC centres such as C-DAC (PARAM systems) care about utilisation and AI-assisted operations.", "Strong demonstration value for evaluation and viva."]));

  add(H1("15. Objectives"),
    tbl(["ID", "Objective", "Status", "Evidence"], [
      ["O1", "Linux HPC environment: GCC/OpenMP, MPI, SLURM, Python", "Achieved", "Ubuntu 24.04; GCC 13.3, Open MPI 4.1.6, SLURM 23.11.4 single node; scripts/setup_*.sh"],
      ["O2", "Sequential, OpenMP, MPI matmul with correctness check", "Achieved", "Checksums identical (test_benchmarks)"],
      ["O3", "Runtime, speedup, efficiency, scaling for 1/2/4/8", "Partly", "Implemented; measured 1/2/4 on 1 vCPU, oversubscribed \u2192 no scaling claim"],
      ["O4", "Reproducible dataset \u2248 300+ rows incl. failures", "Achieved", "318 measured rows; 77 failures; plus 30 real sbatch runs (18 measured + 12 warm-up)"],
      ["O5", "Regression models for runtime", "Achieved*", "CV MAPE 12.8 %; fixed-validation MAPE 20.9 % (target 15 % not met there)"],
      ["O6", "Risk classifier, recall \u2265 0.90", "Achieved*", "CV recall 0.93, F1 0.95; failures from deliberate sweeps"],
      ["O7", "Recommendation engine using both models", "Achieved", "Constraint and explanation tests"],
      ["O8", "Generate, submit, monitor SLURM; read back results", "Achieved", "Real sbatch tests; sacct fallback documented"],
      ["O9", "Flask dashboard + database", "Achieved", "10 pages, 11 API endpoints, SQLite schema v1"],
      ["O10", "Feedback loop and retraining", "Achieved", "Gated retraining tests"],
      ["O11", "CUDA / OpenVINO (optional)", "Not verified", "CUDA source provided, never run (no GPU); OpenVINO not implemented"]], [600, 3000, 1100, 4326], { size: 16 }),
    p("* = see Sections 44 and 47 for the honest figures.", { size: 18 }));

  add(H1("16. Scope of the Project"),
    tbl(["In scope", "Out of scope"], [["Matrix multiplication (double precision): sequential, OpenMP, MPI", "Queue waiting-time prediction; changing SLURM scheduling policy"],
      ["Single-node or small-cluster SLURM", "Production multi-user authentication and billing"], ["Runtime regression, risk classification, rule-plus-model recommendation", "Hundreds-of-nodes experiments"],
      ["Script generation, submission, monitoring, accounting read-back", "Irregular or I/O-heavy real applications"], ["Flask dashboard, REST API, SQLite history, reports", "GPU/OpenVINO as verified results (optional only)"]], [4513, 4513]),
    gap(), p("Phased scope: must-have core first (Linux setup, benchmark, OpenMP/MPI, SLURM, dataset, models, recommendation, dashboard, graphs); add-ons only after the core works (CUDA, OpenVINO, containers, more applications, automated retraining)."));

  add(H1("17. Syllabus Alignment"),
    tbl(["Syllabus topic", "Where used", "Evidence"], [
      ["Linux and shell scripting", "Setup, job scripts, experiment drivers", "scripts/*.sh, Makefile"], ["C / C++", "Benchmark kernels, timing, checks", "benchmarks/"],
      ["OpenMP", "Shared-memory version, thread counts", "matmul_omp.c, speedup tables"], ["MPI", "Row-block decomposition, Scatterv/Bcast/Gatherv", "matmul_mpi.c"],
      ["Performance analysis", "Speedup, efficiency, Karp\u2013Flatt, strong/weak scaling", "reports/performance_table.csv, figures"], ["Schedulers \u2014 SLURM", "Scripts, sbatch/squeue/scontrol/sacct/scancel", "slurm.py, scheduler.py"],
      ["Benchmarking", "Controlled matrix, repetitions, warm-up", "collect.py, data/raw"], ["Python / Pandas", "Cleaning, features, labels", "dataset.py, features.py"],
      ["Machine learning", "Regression, classification, grouped CV, metrics", "models.py, artifacts/models"], ["Flask / web", "Dashboard and REST API", "web/app.py, templates/"],
      ["Databases", "Job history, predictions, results, model registry", "database/migrations/001_initial.sql"], ["CUDA (optional)", "Tiled kernel source", "cuda_optional/ (unverified)"]], [2400, 3600, 3026], { size: 16 }));

  add(H1("18. Concepts Applied"),
    h2("18.1 Parallel computing"),
    tbl(["Concept", "Use in the project"], [["Shared vs distributed memory", "OpenMP threads share arrays; MPI ranks hold copies and exchange messages"],
      ["Domain decomposition / data parallelism", "Row blocks of C; each thread/rank computes its own rows"], ["Race condition", "None: every thread writes only its own rows of C"],
      ["Load balancing", "Static equal row blocks; MPI blocks differ by at most one row (any n works)"], ["Cache behaviour", "i\u2013k\u2013j loop order walks memory sequentially"],
      ["NUMA first-touch", "Arrays initialised inside a parallel loop (OpenMP)"], ["Strong / weak scaling", "Fixed n with more workers; n \u221d p^(1/3) for constant work per worker"]], [3000, 6026]),
    h2("18.2 Scheduling and SLURM"),
    p("Batch queues, resource options (--ntasks, --cpus-per-task, --mem, --time), job states, backfill scheduling (over-long limits reduce the chance to backfill, too-short limits cause TIMEOUT), accounting (sacct: State, Elapsed, CPUTime, MaxRSS)."),
    h2("18.3 Machine learning"),
    p("Supervised regression and classification; feature engineering (log n, estimated memory, memory ratio, time budget per GFLOP); target transformation (predict log runtime); grouped cross-validation to prevent leakage; class imbalance (balanced class weights); over-fitting and extrapolation (trees cannot predict outside the training range); evaluation metrics; model drift and retraining."),
    h2("18.4 Software engineering"),
    p("REST design with input validation, layered architecture, relational schema with constraints, versioned migrations, unit/integration/end-to-end testing, version control, reproducible environments."));

  add(H1("19. Theoretical Foundation"),
    ...code("Speedup            S(p) = T(1) / T(p)\nEfficiency         E(p) = S(p) / p\nAmdahl (fixed n)   S(p) = 1 / ((1 - f) + f / p)\nGustafson (scaled) S(p) = p - alpha (p - 1)\nKarp-Flatt         e    = (1/S - 1/p) / (1 - 1/p)\nMatmul cost        about 2 n^3 floating-point operations; one matrix = 8 n^2 bytes\nMemory model       OpenMP/seq: 3 x 8 n^2 bytes;  MPI: (p + 4) x 8 n^2 bytes (B on every rank)"),
    tbl(["Workers p", "S(p), f = 0.95", "E(p), f = 0.95", "S(p), f = 0.99", "E(p), f = 0.99"], [["1", "1.00", "100 %", "1.00", "100 %"], ["2", "1.90", "95 %", "1.98", "99 %"], ["4", "3.48", "87 %", "3.88", "97 %"], ["8", "5.93", "74 %", "7.48", "93 %"]], [1500, 1900, 1900, 1900, 1826]),
    p("Theoretical values (Amdahl); computed by analysis.amdahl and verified by a unit test against these numbers.", { size: 18, italics: true }));

  add(H1("20. Practical Component"),
    tbl(["Lab", "What was done", "Deliverable (in the ZIP)"], [
      ["Environment", "Installed GCC, Open MPI, SLURM, Python; ran test jobs", "scripts/setup_ubuntu.sh, setup_slurm_single_node.sh"], ["Benchmark programming", "Sequential/OpenMP/MPI matmul with timing and checks", "benchmarks/, Makefile"],
      ["Performance measurement", "Runs for 10 sizes, 1/2/4 workers; speedup, efficiency", "reports/performance_table.csv, figures"], ["Dataset", "Automated matrix; 318 rows + 30 sbatch runs", "data/raw, data/slurm_demo"],
      ["Data science", "Cleaning, labels, models, metrics", "dataset.py, models.py, artifacts/models"], ["Recommendation", "Search, constraints, script generation", "recommend.py, slurm.py"],
      ["Web application", "Flask API, DB, dashboard; real submission", "web/app.py, templates/"], ["Validation", "Unseen sizes, fixed validation groups, real jobs", "reports/acceptance_report.md"],
      ["Documentation and demo", "Report, slides, demo and viva notes", "this report, PPTX, docs/09"]], [2100, 3700, 3226], { size: 16 }));

  add(H1("21. System Requirements"),
    h2("21.1 Functional Requirements"),
    tbl(["ID", "Requirement", "Priority", "Status"], [
      ["FR-01", "Accept workload (application, size, cores, threads, processes, memory, GPU)", "M", "Done"], ["FR-02", "Validate every input; reject invalid values with a clear message", "M", "Done"],
      ["FR-03", "Sequential, OpenMP, MPI benchmarks printing runtime and correctness", "M", "Done"], ["FR-04", "Automated experiment matrix; one row per run incl. failures", "M", "Done (local + SLURM)"],
      ["FR-05", "Read job state, elapsed, CPU time, peak memory after each job", "M", "Done (sacct or scontrol + time)"], ["FR-06", "Pre-process: clean, encode, features, labels", "M", "Done"],
      ["FR-07", "Predict runtime", "M", "Done"], ["FR-08", "Classify risk, show LOW/MEDIUM/HIGH", "M", "Done (trained + heuristic)"], ["FR-09", "Recommend cores, threads/processes, memory, wall time", "M", "Done"],
      ["FR-10", "Generate valid SLURM script and show it", "M", "Done"], ["FR-11", "Submit with sbatch after confirmation; show state", "M", "Done"], ["FR-12", "Store inputs, predictions, results, errors", "M", "Done"],
      ["FR-13", "Predicted-vs-actual and error % per finished job", "M", "Done"], ["FR-14", "Graphs: runtime, speedup, efficiency, predicted-vs-actual", "M", "Done"],
      ["FR-15", "Retrain from stored records; keep versions and metrics", "S", "Done (gated)"], ["FR-16", "Per-job and per-experiment reports", "S", "Done (HTML, CSV)"],
      ["FR-17", "CUDA path and CPU-vs-GPU comparison", "C", "Source only, unverified"], ["FR-18", "More applications; periodic automatic retraining", "C", "Not implemented"]], [900, 5300, 900, 1926], { size: 16 }),
    h2("21.2 Non-Functional Requirements"),
    tbl(["Category", "Requirement", "Result"], [
      ["Accuracy", "MAPE \u2264 15 %; failure recall \u2265 0.90", "CV 12.8 % / 0.93; fixed validation MAPE 20.9 % (not met)"], ["Tool performance", "Prediction < 1 s", "35 ms median (Section 45)"],
      ["Reproducibility", "Same code, data, seed \u2192 same models; environment saved", "Tested (test_training_is_reproducible); env_*.json"], ["Reliability", "Failures, missing accounting handled", "Tested (result-pending, failed jobs, retrain failure)"],
      ["Usability", "Recommendation in a few clicks; plain language", "One form, explanations, badges"], ["Security", "No shell injection; no secrets in code; ordinary user", "Allow-lists, shell=False, CSRF, .env.example"],
      ["Portability", "Common Linux; configuration in one file", "Ubuntu 22.04/24.04; config/config.toml"], ["Maintainability", "Modular, README, tests, version control", "144 tests, ruff clean"],
      ["Transparency", "Explainable models, reasons shown", "Baselines, feature importance, explanation text"], ["Data integrity", "Row traceable to run/job id, version", "run_id, scheduler_job_id, data hash"]], [1700, 3400, 3926], { size: 16 }),
    h2("21.3 Hardware Requirements"),
    tbl(["Item", "Minimum", "Recommended", "Used for the shipped results"], [["CPU", "x86-64, 4 physical cores", "\u2265 8 physical cores (clean 1/2/4/8 scaling)", "1 vCPU Intel Xeon (virtual)"], ["RAM", "8 GB", "16\u201332 GB", "3.9 GB"], ["Disk", "50 GB free", "100 GB SSD", "< 1 GB used"],
      ["GPU", "none", "NVIDIA GPU for the optional CUDA path", "none"], ["Network", "none for one machine", "Gigabit Ethernet between nodes", "n/a"]], [1300, 2300, 3000, 2426], { size: 16 }),
    h2("21.4 Software Requirements"),
    tbl(["Category", "Software (version used)"], [["Operating system", "Ubuntu 24.04.4 LTS (kernel 6.18); 22.04 LTS also supported"], ["Compiler", "GCC 13.3.0 with OpenMP (-fopenmp), GNU make"], ["MPI", "Open MPI 4.1.6 (mpicc, mpirun)"],
      ["Scheduler", "SLURM 23.11.4 (slurmctld, slurmd, munge)"], ["Python", "3.12.3 in a virtual environment"], ["Python libraries", "Flask 3.1.3, pandas 3.0.2, NumPy 2.4.4, scikit-learn 1.8.0, matplotlib 3.10.8, joblib 1.5.3, pytest, ruff"],
      ["Database", "SQLite 3 (WAL mode)"], ["Utilities", "/usr/bin/time, util-linux prlimit, numactl (optional)"]], [2300, 6726], { size: 16 }),
    h2("21.5 Network Requirements"),
    p("A single machine needs no network at run time (the dashboard binds to 127.0.0.1). Internet access is needed once for apt and pip. Multi-node MPI needs a cluster interconnect (Gigabit Ethernet minimum, InfiniBand optional). Remote access to a login-node deployment should use SSH port forwarding rather than opening ports."));

  add(H1("22. Technologies Used"),
    tbl(["Layer", "Technology", "Why"], [["Benchmarks", "C with OpenMP and MPI", "Fast, standard for HPC"], ["Resource management", "SLURM", "Industry-standard scheduler [1]"], ["Data and ML", "Python, pandas, NumPy, scikit-learn, joblib", "Documented tools [10][11]"],
      ["Web", "Flask, Jinja2", "Light-weight REST and dashboard"], ["Database", "SQLite", "Zero administration, transactional"], ["Visualisation", "matplotlib", "Static figures, headless"], ["Optional", "CUDA", "CPU-vs-GPU comparison (not run here)"]], [2200, 3500, 3326], { size: 17 }));
  add(H1("23. Tools Used"),
    tbl(["Tool", "Purpose"], [["gcc, mpicc, make", "Build benchmarks"], ["sbatch, squeue, scontrol, sacct, scancel, sinfo", "Submit, watch, inspect, cancel jobs"], ["lscpu, free, numactl", "Record machine details"],
      ["omp_get_wtime(), MPI_Wtime(), clock_gettime", "In-program timing"], ["/usr/bin/time -f, prlimit", "Peak memory; memory-limit emulation"], ["pytest, ruff", "Tests and static checks"], ["curl", "Manual API tests"], ["git", "Version control"],
      ["wkhtmltoimage, LibreOffice", "Screenshots; PDF conversion of documents"]], [3600, 5426], { size: 17 }));

  add(H1("24. System Architecture"),
    p("The architecture is kept simple: every block has one job and data moves in a loop from the user through prediction and execution back into the database and the ML layer."),
    tbl(["Layer", "Components", "Responsibility"], [["Presentation", "Jinja2 pages, static plots", "Collect workload; show prediction, risk, recommendation, history, graphs"], ["Application", "Flask app, REST endpoints, validation", "Receive requests, call ML and job layers, protect the system from invalid input"],
      ["AI / ML", "Features, runtime regressor, risk classifier, recommender, model files", "Predict, estimate risk, search the best configuration"], ["Job management", "Script generator, sbatch/squeue/scontrol/sacct wrapper", "Create, submit, monitor, finish jobs"],
      ["Execution", "C benchmarks (seq/OpenMP/MPI)", "Run the real workload and print timing"], ["Data", "SQLite, CSV, model registry", "Store inputs, predictions, results, metrics, versions"]], [1700, 3300, 4026], { size: 17 }));
  add(H1("25. System Architecture Diagram"), img(FIG + "diagram_architecture.png", 600, "Figure 1: System architecture and data flow (numbers show the order of steps)"));
  add(H1("26. System Workflow"), img(FIG + "diagram_workflow.png", 600, "Figure 2: The feedback loop"),
    ...nl(["The user enters the workload; Flask validates it.", "Features are built; the runtime and risk models give T_pred and a risk score (labelled trained model, baseline or fallback).",
      "The recommendation engine tests candidates under hard constraints and chooses one.", "The job generator writes the SLURM script; after confirmation sbatch submits it and the job id is stored.",
      "The benchmark runs; its RESULT line and the /usr/bin/time line are written to the job output.", "The monitor polls squeue; at the end it reads sacct (or scontrol) and the output file.",
      "Actual result and error are stored; the dashboard shows predicted vs actual.", "Valid observations are appended to the measured dataset.", "A gated retraining step may create a new model version."]));
  add(H1("27. Data Flow Diagram"), h2("27.1 Level 0 DFD"), img(FIG + "diagram_dfd0.png", 560, "Figure 3: Level 0 data-flow diagram"),
    h2("27.2 Level 1 DFD"), img(FIG + "diagram_dfd1.png", 580, "Figure 4: Level 1 data-flow diagram"));
  add(H1("28. Use Case Diagram"), img(FIG + "diagram_usecase.png", 560, "Figure 5: Use cases"),
    p("Actors: **student/researcher** (enters workloads, reads predictions, submits and compares jobs), **administrator** (monitors history, triggers gated retraining, reviews status), and the **SLURM cluster** (executes and accounts jobs)."));
  return o;
};
