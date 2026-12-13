const L = require("./lib");
const { p, h2, h3, bl, nl, tbl, gap, img, code, callout } = L;
const FIG = "/home/claude/hpc-ai-advisor/reports/figures/";
const SHOT = "/home/claude/hpc-ai-advisor/screenshots/";

module.exports = function (H1, F) {
  const o = [];
  const add = (...x) => x.forEach((e) => (Array.isArray(e) ? o.push(...e) : o.push(e)));
  const oh = F.overhead;
  const T = F.tests;

  add(H1("29. System Modules"),
    callout("**Note on the module list.** The synopsis template names monitoring modules (process, CPU, memory, disk, log parsing, alerts). Those belong to a different project. This report keeps the template's position for \u201cSystem Modules\u201d but documents this project's own twelve modules, M1\u2013M12 (from the approved synopsis). Where a template topic has a counterpart here (resource utilisation, thresholds, anomaly detection, log format, reports, graphs, error handling) it is covered in its own section below."),
    gap(),
    tbl(["Module", "Input \u2192 processing \u2192 output", "Code"], [
      ["29.1 M1 Benchmark engine", "n, threads/processes \u2192 runs matmul, checks result, times it \u2192 RESULT line", "benchmarks/*/*.c, common/matgen.h"],
      ["29.2 M2 Experiment automation", "run matrix \u2192 generates runs (local or sbatch --wait), resumable \u2192 raw CSV rows", "collect.py"],
      ["29.3 M3 Metrics collector", "job output/accounting \u2192 parse RESULT/TIMEV/sacct, wait4 rusage \u2192 measurements", "runner.py, parsing.py, scheduler.py"],
      ["29.4 M4 Data preprocessing", "raw CSV \u2192 clean, features, labels, speedup/efficiency \u2192 clean dataset + report", "dataset.py, features.py"],
      ["29.5 M5 Runtime prediction", "feature row \u2192 regression pipeline \u2192 seconds + upper estimate", "models.py, predict.py"],
      ["29.6 M6 Risk classification", "feature row \u2192 classifier or heuristic \u2192 score + level", "models.py, predict.py"],
      ["29.7 M7 Resource recommendation", "workload, deadline, goal \u2192 constrained search \u2192 cores, memory, wall time, explanation", "recommend.py"],
      ["29.8 M8 SLURM generator/submitter", "configuration \u2192 fixed template, sbatch --parsable \u2192 script + job id", "slurm.py, scheduler.py"],
      ["29.9 M9 Job monitor/result reader", "job id \u2192 squeue, sacct/scontrol, output file \u2192 actual result, error %", "jobs.py"],
      ["29.10 M10 Database", "all records \u2192 SQLite with constraints \u2192 history, comparisons", "database.py, 001_initial.sql"],
      ["29.11 M11 Web API and dashboard", "user input \u2192 Flask routes, templates \u2192 pages, JSON", "web/app.py, templates/"],
      ["29.12 M12 Feedback and retraining", "new records \u2192 train candidate, compare on fixed groups \u2192 promote or reject", "feedback.py"]], [2300, 4600, 2126], { size: 16 }));

  add(H1("30. Methods and Techniques Used"),
    tbl(["Method", "Purpose", "Why chosen"], [
      ["Design of experiments (full-factorial matrix)", "Cover each size \u00d7 resource combination", "Balanced, unbiased data"], ["Repetition (3 + warm-up)", "Reduce timing noise; medians", "Real timings vary"],
      ["Row-block decomposition", "Share matrix rows among workers", "Simple, correct, scalable"], ["Speedup, efficiency, Karp\u2013Flatt, weak scaling", "Describe parallel performance", "Standard metrics"],
      ["Linear regression on log time", "Explainable baseline that can extrapolate", "Power-law growth of runtime"], ["Random Forest [8]", "Non-linear regression and classification", "Interactions; importances"],
      ["Logistic regression", "Baseline classifier", "Simple"], ["Grouped / stratified-grouped CV", "Honest error estimates", "Repeated runs never split"], ["Fixed hash-based validation groups", "Compare model versions fairly", "Never used for fitting"],
      ["Constrained search", "Choose the configuration", "Transparent, no extra training"], ["Safety margins", "Memory \u2265 1.5\u00d7 need; wall time \u2265 1.5\u00d7 prediction + 30 s", "Avoid OOM/TIMEOUT cheaply"], ["Promotion gate", "Accept a new model only if not worse", "Feedback must not damage the model"]], [3000, 3300, 2726], { size: 16 }));

  add(H1("31. Algorithms Used"),
    h2("31.1 Benchmark kernels"),
    p("C[i][j] += A[i][k] \u00b7 B[k][j] in i\u2013k\u2013j order. OpenMP: `#pragma omp parallel for schedule(static)` over rows i. MPI: rank 0 builds A and B; MPI_Scatterv distributes row blocks of A; MPI_Bcast sends B; each rank computes its rows; MPI_Gatherv collects C; the reported time is the maximum over ranks of (scatter + bcast + compute + gather). Matrices come from a deterministic generator, so every implementation multiplies the same data; verification recomputes 24 random entries of C from the definition (tolerance 10\u207b\u2079)."),
    h2("31.2 Recommendation search"),
    ...code("for each implementation (or only the requested one) and each worker count w in {1,2,4,8,16,32,64}:\n    mem  = smallest tier >= 1.5 x estimated memory need   (exclude if above budget)\n    t, t_upper = predicted runtime;  limit = ceil_minutes(max(1.5 t, t_upper) + 30 s)\n    risk = score(trained classifier or heuristic rules)    (using mem and limit)\n    exclude if: w > allocatable cores | no memory tier | risk > tau | t > deadline\nbalanced : fastest candidate with efficiency >= 70 % (else fastest valid)\nfastest  : minimal t        cheapest : minimal cores x t\nreturn best + all candidates + reasons, or 'no valid configuration' with reasons"),
    h2("31.3 Other algorithms"),
    ...bl(["**Outlier flag:** runtime > 3\u00d7 the median of \u2265 3 identical repetitions \u2192 excluded from regression.", "**Risk heuristic:** memory < 1.0\u00d7 need \u2192 0.95; < 1.2\u00d7 \u2192 0.55; time limit < 1.0\u00d7 predicted \u2192 0.90; oversubscription \u2192 \u2265 0.35 (labelled HEURISTIC).",
      "**Upper runtime estimate:** prediction \u00d7 exp(1.2816\u00b7\u03c3), \u03c3 = std of out-of-fold log residuals (approximate, not calibrated).", "**Retraining gate:** candidate MAPE (runtime) or F1 (risk) on the fixed validation groups must not be worse than the active model."]));

  add(H1("32. Mathematical Calculations and Performance Metrics"),
    p("Regression: MAE = mean|y \u2212 \u0177|; RMSE = \u221amean(y \u2212 \u0177)\u00b2; MAPE = mean(|y \u2212 \u0177| / y)\u00b7100; R\u00b2 = 1 \u2212 SS_res/SS_tot. Classification: precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R); ROC-AUC. Prediction error of a job: error % = |actual \u2212 predicted| / actual \u00b7 100."),
    h2("32.1 Worked example from measured data (n = 2048, median of 3 runs)"),
    tbl(["Implementation", "Workers p", "T(p) s", "Speedup T_seq/T(p)", "Efficiency", "Karp\u2013Flatt e (vs own p=1)"], [
      ["Sequential", "1", "3.762", "1.000", "1.000", "\u2014"], ["OpenMP", "2", "4.508", "0.834", "0.417", "1.20"], ["OpenMP", "4", "4.363", "0.862", "0.216", "1.09"],
      ["MPI", "2", "5.422", "0.694", "0.347", "1.89"], ["MPI", "4", "8.481", "0.444", "0.111", "2.68"]], [1800, 1100, 1200, 1900, 1200, 1826], { size: 16 }),
    gap(), callout("**Interpretation.** The machine has **one** physical core, so 2 or 4 workers are oversubscribed: speedup \u2264 1 and Karp\u2013Flatt e \u2265 1 are expected and say nothing about the algorithm. MPI is slower than OpenMP at the same worker count because it also scatters, broadcasts and gathers data and context-switches processes on one core. Genuine speedup needs \u2265 8 physical cores (run `make dataset-full`).", "FFF6E5"));

  add(H1("33. Methodology"),
    p("The project follows an experimental, data-driven and iterative method (similar to CRISP-DM) in eight phases: (1) study and requirements, (2) environment set-up, (3) benchmark development, (4) experiments and data collection, (5) pre-processing and analysis, (6) model training and evaluation, (7) recommendation and SLURM integration, (8) dashboard, validation and reporting \u2014 with the feedback arrow from actual results back to training."),
    h2("33.1 Principles for reliable measurement"),
    ...bl(["Fixed compiler flags (-O3); timers wrap only the compute (and, for MPI, communication) region; MPI uses a barrier and the maximum over ranks.", "Every configuration: 1 warm-up (recorded, excluded) + 3 repetitions; medians used for tables.",
      "Thread binding: OMP_PROC_BIND=close, OMP_PLACES=cores. Environment recorded in env_*.json (CPU, OS, GCC, MPI, library versions).", "Oversubscription (workers > physical cores) is never hidden: each row has an oversubscribed flag and the plots mark it.",
      "Peak memory from /usr/bin/time (exact) because the child's ru_maxrss inherits the parent's high-water mark."]));

  add(H1("34. Data Collection and Storage"),
    p("The dataset is built from controlled benchmark runs, not copied from another source. Profile **quick** (used for the shipped data):"),
    tbl(["Part", "Application", "Sizes n", "Workers", "Reps"], [["Runtime sweep", "seq, OpenMP, MPI", "128, 256, 384, 512, 648, 768, 816, 1024, 1536, 2048", "1; 1/2/4; 1/2/4", "3 (+1 warm-up)"],
      ["Risk sweep: memory", "seq, OpenMP", "1024, 1536, 2048", "1, 1, 2 (memory 0.5\u00d7, 0.9\u00d7, 1.5\u00d7 of need)", "2 (+1)"], ["Risk sweep: time", "seq, OpenMP, MPI", "1024, 1536, 2048", "limit 0.4\u00d7, 0.8\u00d7, 1.5\u00d7 of measured median", "2 (+1)"]], [1700, 1500, 2900, 2126, 800], { size: 15 }),
    gap(), tbl(["Result of collection", "Count"], [["Rows collected (incl. warm-ups)", "442"], ["Warm-up rows removed", "124"], ["**Measured rows used**", "**318** (210 runtime sweep, 54 memory sweep, 54 time sweep)"],
      ["SUCCESS / TIMEOUT / OUT_OF_MEMORY", "241 / 41 / 36"], ["By application (seq / OpenMP / MPI)", "66 / 144 / 108"], ["Oversubscribed rows (workers > 1 core)", "174"],
      ["Rows through real sbatch (data/slurm_demo)", "30 runs (18 measured + 12 warm-ups), each with its own job id, all SUCCESS"]], [4500, 4526], { size: 17 }),
    p("The full synopsis matrix (n up to 10000, 1/2/4/8 workers, about 330 runs) is `make dataset-full` for a machine with \u2265 8 cores."),
    h2("34.1 Storage design"),
    tbl(["Item", "Location", "Content"], [["Raw run log", "data/raw/runs_*.csv (append-only)", "Every run as collected; never edited"], ["Clean dataset", "data/processed/runs_clean.csv + validation_report.json", "Cleaned, labelled, hashed"],
      ["Environment record", "data/raw/env_*.json", "CPU, RAM, OS, GCC, MPI, versions"], ["Database", "database/hpcadvisor.db (SQLite)", "workloads, predictions (immutable), recommendations, job_submissions, results, benchmark_runs, model_versions, evaluations"],
      ["Model registry", "artifacts/models/*.joblib/.json, active.json", "Versioned models and metadata"], ["Jobs", "jobs/", "Generated scripts and outputs"], ["Synthetic sample", "data/sample/*_SYNTHETIC.csv", "Formula-generated, never used for training by default"]], [1800, 3600, 3626], { size: 16 }));

  add(H1("35. Log File Structure and Format"),
    p("Every benchmark prints one machine-readable line; the SLURM script adds two more lines to the job output file (jobs/hpcadv_<app>_<jobid>.out):"),
    ...code("JOBINFO,39,vm,1,1                      <- job id, host, ntasks, cpus-per-task\nRESULT,matmul_omp,1024,1,0.517612,OK,2.685816604474e+08,0.517612\n  tag, application, n, workers, runtime_sec, OK|WRONG, checksum, compute_sec\nTIMEV,0.53,27028                       <- /usr/bin/time: wall seconds, peak RSS in KiB"),
    p("Raw CSV columns (33): run_id, timestamp, data_origin, execution_mode, profile, sweep, application, implementation_type, input_size, cpu_cores, threads, mpi_processes, memory_gb, gpu, time_limit_sec, requested_resources, repetition, is_warmup, runtime_sec, compute_sec, elapsed_sec, cpu_time_sec, cpu_utilization, max_rss_gb, status, exit_code, job_state, scheduler_job_id, checksum, memory_enforcement, host_cores, oversubscribed, environment_id. Excerpt (real rows):"),
    tbl(["run_id", "application", "n", "cores", "mem GB", "limit s", "runtime s", "peak GB", "status"], F.csv_head.map((r) => [r[0].replace("quick-20261013T070848-", "q-"), r[1], r[2], r[3], r[4], r[5], r[6], r[8], r[9]]), [1000, 1300, 600, 700, 900, 900, 1200, 1000, 1426], { size: 15 }));

  add(H1("36. Data Processing and Analysis"),
    p("`dataset.py` validates and cleans the raw rows. Counts for the shipped data: 442 rows in \u2192 124 warm-ups removed \u2192 0 duplicates, 0 rows with missing key fields, 0 out-of-range rows \u2192 **318 rows**; 0 timing outliers flagged (rule: > 3\u00d7 median of \u2265 3 repetitions)."),
    ...bl(["**Features:** log n, log workers, threads, MPI processes, oversubscription ratio (workers / host cores), requested memory, estimated memory need, memory ratio, log time limit, log time-per-GFLOP, application (one-hot).",
      "**Derived performance columns:** speedup and efficiency against the sequential run of the same n and against the same implementation at 1 worker.",
      "**Labels:** primary risk target `job_failed` = 1 for OUT_OF_MEMORY, TIMEOUT, FAILED (real outcomes only); secondary `memory_pressure` (> 90 % of limit), `poor_efficiency` (< 50 %, not oversubscribed) \u2014 both 0 rows in this dataset.",
      "**Leakage control:** groups (application, size) for runtime and (application, size, workers) for risk; fixed hash-based validation groups never used for fitting."]));

  add(H1("37. CPU, Memory, and Disk Utilization Calculations"),
    ...code("cpu_utilization = (user + system CPU seconds) / (wall seconds x workers)\nmemory_used_ratio  = peak RSS / memory limit\nestimated memory   = 3 x 8 n^2 bytes (seq, OpenMP);  (p + 4) x 8 n^2 bytes (MPI)\nmemory_ratio       = requested memory / estimated memory     (risk feature; < 1.0 means allocation fails)\nefficiency         = T_seq(n) / (p x T(p))\ncore-seconds       = cores x runtime"),
    p("Disk use is small: raw CSV and clean dataset are well under 1 MB each; model files are 7 KB (runtime) and 393 KB (risk); the SQLite database holds the 318 runs and job history in well under 1 MB. Disk performance is not a factor in this compute-bound benchmark (the matrices are never written to disk)."));

  add(H1("38. Resource Threshold Configuration"),
    p("All limits live in one file, `config/config.toml`:"),
    tbl(["Parameter", "Value", "Meaning"], [["recommendation.risk_threshold", "0.30", "maximum acceptable failure score (tau)"], ["recommendation.min_efficiency", "0.70", "efficiency required in the balanced goal"], ["recommendation.memory_safety_margin", "1.5", "memory \u2265 1.5\u00d7 estimated need"],
      ["recommendation.walltime_factor / buffer / minimum", "1.5 / 30 s / 60 s", "wall time = max(1.5\u00b7T, upper) + 30 s, rounded up to a minute"], ["models.risk_level_low / high", "0.30 / 0.60", "LOW < 0.30 \u2264 MEDIUM < 0.60 \u2264 HIGH"],
      ["models.validation_fraction", "0.20", "fixed validation groups (hash-based)"], ["models.min_failure_rows", "15", "below this the classifier is not trained"], ["models.min_new_records", "20", "new rows required before retraining"],
      ["models.promotion_tolerance", "0.0", "candidate may not be worse than the active model"], ["hardware.max_cores / max_memory_gb", "auto", "allocatable limits (physical cores; 85 % of RAM)"], ["hardware.allow_oversubscribe", "false", "never recommend more workers than cores"]], [3500, 1500, 4026], { size: 16 }));

  add(H1("39. Anomaly and Abnormal Usage Detection"),
    p("In this project, \u201cabnormal\u201d means a run or request that is unlikely to behave normally:"),
    ...bl(["**Timing outliers** (> 3\u00d7 median of repetitions): flagged and excluded from regression \u2014 none were found.", "**Memory pressure / poor efficiency:** secondary labels computed from measurements \u2014 none occurred.",
      "**Oversubscription:** every run with more workers than physical cores is flagged (174 rows); the recommender never proposes it unless explicitly allowed.", "**Risky requests:** the failure classifier (or labelled heuristic rules) flags memory below the estimated need and time limits below the predicted runtime; extrapolation beyond the trained size range raises a warning.",
      "**Failed jobs:** OUT_OF_MEMORY, TIMEOUT, FAILED and WRONG_RESULT are recorded, never discarded silently; WRONG_RESULT rows are excluded from both models."]));

  add(H1("40. Report Generation"),
    tbl(["Report", "How produced", "Where"], [["Per-job report (input, recommendation, script, prediction, actual, error)", "HTML page /report/<id>", "dashboard"], ["Performance tables (median, spread, speedup, efficiency, Karp\u2013Flatt, weak scaling)", "make report", "reports/performance_table.csv, weak_scaling_table.csv"],
      ["Model report (metrics, importances, residuals)", "make evaluate / make report; metadata JSON", "artifacts/models/*.json, /models page"], ["Recommendation report (candidates and reasons)", "Advisor page, API /api/recommend", "dashboard, DB recommendations table"],
      ["Acceptance report", "make acceptance", "reports/acceptance_report.md"], ["Overhead report", "make overhead", "reports/overhead.json"], ["Test report", "make test", "reports/test_results_verbose.txt"]], [3700, 2500, 2826], { size: 16 }));

  add(H1("41. Graphs, Charts, and Visualization"),
    p("All figures below are produced from the measured dataset by `make report` (analysis.py). Figures on a 1-core machine that involve more than one worker are marked as oversubscribed."),
    img(FIG + "runtime_vs_size.png", 440, "Figure 6: Runtime vs problem size (log-log; slope close to 3 as expected for O(n\u00b3))"),
    img(FIG + "speedup.png", 600, "Figure 7: Speedup T_seq/T(p). Flat curves: 1 physical core, ringed markers = oversubscribed"),
    img(FIG + "efficiency.png", 600, "Figure 8: Parallel efficiency S(p)/p (falls as 1/p on one core, as theory predicts for no extra capacity)"),
    img(FIG + "weak_scaling.png", 400, "Figure 9: Weak scaling with n ~ p^(1/3)"),
    img(FIG + "predicted_vs_actual.png", 380, "Figure 10: Predicted vs actual runtime (out-of-fold, grouped cross-validation)"),
    img(FIG + "residuals.png", 420, "Figure 11: Relative error vs size \u2014 largest relative errors at the smallest (millisecond) runs"),
    img(FIG + "model_comparison.png", 480, "Figure 12: Runtime models: MAPE in grouped CV and on the fixed validation groups"),
    img(FIG + "feature_importance.png", 440, "Figure 13: Runtime Random-Forest feature importance (log n dominates)"),
    img(FIG + "confusion_matrix.png", 330, "Figure 14: Risk model confusion matrix (grouped CV)"),
    img(FIG + "risk_feature_importance.png", 440, "Figure 15: Risk-model feature importance (time budget and memory ratio dominate)"),
    img(FIG + "job_outcomes.png", 420, "Figure 16: Job outcomes by experiment sweep"));

  add(H1("42. Implementation Plan"),
    tbl(["Week", "Planned tasks (synopsis)", "Output"], [["1 (days 1\u20137)", "Linux, GCC, MPI, SLURM, Python; sequential, OpenMP, MPI; correctness; first data", "Working sbatch test; programs; raw runs.csv"],
      ["2 (days 8\u201314)", "Pandas cleaning, runtime and risk models, recommendation, validation", "Clean dataset; models v1; recommendation module"], ["3 (days 15\u201321)", "Flask API, database, SLURM submission, graphs, feedback, tests, report, demo", "Running application; report; demo"]], [1500, 4800, 2726], { size: 16 }),
    p("Checkpoint rule respected: no dashboard work before the benchmark and data pipeline produced repeatable results."));

  add(H1("43. Implementation Steps"),
    p("Very basic steps on Ubuntu (full detail in docs/02_INSTALL_UBUNTU.md):"),
    ...nl(["Unzip the project and open a terminal in it.", "`bash scripts/setup_ubuntu.sh` \u2014 installs packages (sudo), creates the virtual environment, builds the C programs, creates the database.",
      "`source .venv/bin/activate`, then `make check` \u2014 must end with \u201cenvironment OK\u201d.", "Optional real scheduler: `make slurm-setup`, then in config/config.toml set mode = \"slurm\".",
      "`make dataset-quick` \u2014 real benchmark runs (about 8 minutes); `make dataset` \u2014 clean and import.", "`make train` \u2014 trains and activates the runtime and risk models; `make evaluate` prints metrics.", "`make report` \u2014 graphs and tables; `make run` \u2014 dashboard at http://127.0.0.1:5000.",
      "`make test` \u2014 144 tests; `make acceptance` \u2014 acceptance report."]),
    ...code("sudo apt install -y build-essential openmpi-bin libopenmpi-dev slurm-wlm munge python3-venv sqlite3 time\npython3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt\nmake build && make init-db && make check"));

  add(H1("44. Testing and Validation"),
    p("Testing checks that the software is correct; validation checks that the predictions are useful against real runs. **Result: 144 passed, 0 failed, 0 skipped in 79.96 s** (Ubuntu 24.04, 1 vCPU), including real SLURM jobs."),
    tbl(["Test file", "Tests", "Level"], [["test_parsing_and_math.py", String(T["test_parsing_and_math.py"]), "Unit: parsers, formulas, memory model, wall-time rounding"], ["test_validation.py", String(T["test_validation.py"]), "Unit / boundary: allow-list, ranges, types, consistency"],
      ["test_benchmarks.py", String(T["test_benchmarks.py"]), "Functional: correctness, errors, OOM, TIMEOUT, MPI"], ["test_dataset_models.py", String(T["test_dataset_models.py"]), "Unit / ML: cleaning, leakage, baselines, reproducibility"],
      ["test_predict_recommend.py", String(T["test_predict_recommend.py"]), "Functional: predictions, constraints, no-valid-configuration"], ["test_database.py", String(T["test_database.py"]), "Integration: schema, constraints, immutability, backup"],
      ["test_slurm.py", String(T["test_slurm.py"]), "Unit / security: script content, injection, allow-list, sbatch --test-only"], ["test_jobs_feedback.py", String(T["test_jobs_feedback.py"]), "Integration: mock lifecycle, local run, retraining gate"],
      ["test_web_api.py", String(T["test_web_api.py"]), "Integration: pages, CSRF, API, invalid input"], ["test_end_to_end.py", String(T["test_end_to_end.py"]), "System: full loop through the web app"],
      ["test_startup_and_slurm_integration.py", String(T["test_startup_and_slurm_integration.py"]), "System: dependencies, CLI, real SLURM run and cancel"]], [3600, 800, 4626], { size: 16 }),
    h2("44.1 Unit testing"), p("Parsers (days and K/M/G suffixes), speedup/efficiency/Karp\u2013Flatt/Amdahl against the synopsis values, memory model (n = 8000, p = 8), wall-time rounding (82 s \u2192 00:02:00), feature builder, cleaning rules, labels, script generator."),
    h2("44.2 Integration testing"), p("API \u2194 models, API \u2194 SLURM wrapper (mock and real), API \u2194 database; retraining against the registry; old predictions unchanged after retraining."),
    h2("44.3 Functional testing"), p("Benchmarks agree across implementations (checksums identical, also when n is not divisible by the number of ranks); recommendation respects all hard constraints; invalid configurations produce \u201cno valid configuration\u201d with reasons."),
    h2("44.4 System testing"), p("Predict \u2192 recommend \u2192 submit \u2192 run \u2192 measure \u2192 compare \u2192 store \u2192 dataset, once through local execution and once through real sbatch."),
    h2("44.5 Performance testing"), p("Prediction latency 35 ms (median), recommendation 75 ms (Section 45); training 16 s (runtime) and 2.3 s (risk) on one vCPU."),
    h2("44.6 Boundary value testing"), p("Sizes 5, 16, 20000, 10\u2079; memory 0, NaN, infinity; cores 0 and 10\u2076; booleans and fractional integers; GPU 2; negative time limit; n = 1 and the 40000 limit in the C programs."),
    h2("44.7 Error handling testing"), p("Missing binary, MPI bad argument (clean exit, no hang), allocation failure (OUT_OF_MEMORY), killed job (TIMEOUT), accounting empty (RESULT_PENDING), SLURM missing, scheduler disabled, training failure and class imbalance (previous model kept), corrupt/missing CSV columns."),
    h2("44.8 Synopsis test cases TC-01 \u2026 TC-15"),
    tbl(["TC", "Result"], [["01 seq = OpenMP = MPI", "Pass (relative difference \u2264 10\u207b\u2079; 3 ranks, n = 200)"], ["02 n not divisible by p", "Improved: handled by Scatterv; bad arguments abort cleanly"],
      ["03 spread of repeats < 5 %", "**Not met**: median spread 8.1 %, 38.6 % of configurations < 5 %, maximum 27.2 % (shared 1-vCPU VM)"], ["04 sacct parsing", "Pass"], ["05 script accepted by sbatch --test-only", "Pass (real SLURM)"],
      ["06 invalid input \u2192 400", "Pass"], ["07 injection attempt rejected", "Pass"], ["08 /api/predict < 1 s", "Pass (35 ms)"], ["09 memory far below need \u2192 HIGH", "Pass"], ["10 recommendation n = 4000 MPI", "Pass"],
      ["11 memory limit exceeded \u2192 OUT_OF_MEMORY", "Pass (36 real rows; rlimit emulation)"], ["12 short time limit \u2192 TIMEOUT", "Pass (41 real rows)"], ["13 full loop, stored error = manual error", "Pass"],
      ["14 retrain keeps old version", "Pass"], ["15 sacct empty \u2192 result pending", "Pass"]], [3600, 5426], { size: 16 }),
    h2("44.9 Machine-learning validation (actual numbers)"),
    tbl(["Runtime model (log-time target)", "Grouped CV (196 rows)", "Fixed validation (45 rows)", "Unseen-size test"], [["Dummy (geometric mean)", "MAPE 1629 %, MAE 1.11 s, R\u00b2 \u22120.29", "MAPE 18438 %", "MAPE 97.9 %"], ["Formula k\u00b7n\u00b3/p", "MAPE 56.6 %, MAE 0.64 s, R\u00b2 0.46", "MAPE 62.3 %", "MAPE 45.1 %"],
      ["**Linear (log) \u2014 selected**", "**MAPE 12.8 %, MAE 0.17 s, RMSE 0.49 s, R\u00b2 0.92**", "**MAPE 20.9 %, MAE 3 ms, R\u00b2 0.94**", "**MAPE 14.7 %** (train \u2264 1024, test 1536/2048)"], ["Random Forest (tuned)", "MAPE 43.1 %, MAE 0.30 s, R\u00b2 0.77", "MAPE 84.1 %", "MAPE 79.8 % (cannot extrapolate)"]], [2400, 2500, 2000, 2126], { size: 15 }),
    p("Interpretation: the log-linear model beats every baseline and is the only one that extrapolates. Its 12.8 % cross-validated and 14.7 % extrapolation errors meet the 15 % target; the **20.9 % error on the fixed validation groups does not**, because those groups are dominated by runs of a few milliseconds (n = 128\u2013512), where start-up jitter is large relative to the runtime (the absolute error is only 3 ms)."),
    tbl(["Risk model (target job_failed; 77 failed / 241 successful)", "Precision", "Recall", "F1", "ROC-AUC"], [["Dummy (prior)", "0.00", "0.00", "0.00", "0.45"], ["Logistic regression (balanced)", "0.80", "1.00", "0.89", "0.98"], ["**Random Forest (balanced) \u2014 selected, CV**", "**0.96**", "**0.93**", "**0.95**", "**1.00**"],
      ["Random Forest on fixed validation (87 rows)", "0.91", "0.95", "0.93", "1.00"], ["Transparent heuristic rules (not trained)", "1.00", "0.94", "0.97", "0.97"]], [4200, 1200, 1200, 1200, 1226], { size: 16 }),
    p("Confusion matrix (CV): TN 173, FP 2, FN 4, TP 52. **Caution:** failures were produced by deliberate sweeps, so they are near-deterministic functions of memory ratio and time budget; the high scores show that the pipeline works, not that organic failures are predicted this well. Scores are not calibrated probabilities."));

  add(H1("45. Performance and Overhead Evaluation"),
    tbl(["Item", "Measured", "Target"], [["Model load at start-up", oh.model_load_sec + " s", "\u2014"], ["/api/predict logic (median / p95)", oh.predict.median_ms + " ms / " + oh.predict.p95_ms + " ms", "< 1 s"], ["Recommendation, 1 implementation (median)", oh.recommend.median_ms + " ms", "< 1 s"],
      ["Recommendation, all implementations", oh.recommend_all_implementations.median_ms + " ms", "< 1 s"], ["Database insert / history query (median)", oh.db_insert_workload.median_ms + " ms / " + oh.db_query_history.median_ms + " ms", "milliseconds"],
      ["Training time (runtime / risk)", oh.training_seconds.runtime + " s / " + oh.training_seconds.risk + " s", "seconds to minutes"], ["Model size (runtime / risk)", "7 KB / 393 KB", "few MB"], ["Process peak memory (models loaded)", oh.process_peak_rss_mb + " MB", "\u2014"],
      ["Job start-up overhead (SLURM job 39)", "elapsed 0.53 s vs program time 0.518 s", "reported"], ["Data-collection cost", "about 8.4 minutes on one core for 442 runs", "reported"]], [4000, 3200, 1826], { size: 16 }),
    p("Break-even (synopsis 29.2): N = C(data)/S(job), the core-hours spent building the dataset divided by core-hours saved per job. This project measures C(data) (about 0.14 core-hour for the quick profile) but does **not** claim a production saving S(job); that needs real user workloads."));

  add(H1("46. Security, Reliability, and Error Handling"),
    tbl(["Area", "Measure"], [["Input", "Allow-listed application names, strict numeric parsing (booleans, NaN, fractions rejected), ranges, consistency rules (no hybrid MPI\u00d7OpenMP oversubscription)"],
      ["Command execution", "Fixed job-script template; only validated integers/floats reach it; SLURM commands allow-listed, shell=False, bounded timeouts, numeric job ids only; no user text reaches a shell"],
      ["Web", "CSRF token on forms; JSON-only API; security headers (CSP, X-Frame-Options, nosniff); secret key from environment; app binds to localhost; MAX_CONTENT_LENGTH 64 KB; no stack traces to clients"],
      ["Files and permissions", "Scripts mode 0750; no secrets in the repository (.env.example); least privilege (runs as ordinary user; sudo only for apt/SLURM daemons)"],
      ["Database", "Parameterised SQL, foreign keys, CHECK constraints, transactions with rollback, immutable predictions, WAL, online backup"],
      ["Reliability", "Missing accounting \u2192 RESULT_PENDING and retry; failed jobs recorded; training failure keeps the previous model; every prediction labelled trained / baseline / fallback; mock data never enters datasets"]], [1800, 7226], { size: 16 }));

  add(H1("47. Expected Results"),
    p("Targets from the synopsis versus what was obtained (`make acceptance`, machine: 1 vCPU Xeon):"),
    tbl(["Criterion", "Target", "Obtained", "Verdict"], [["Measured rows", "\u2248 300+ incl. failures", "318 (77 failures)", "Met"], ["Rows traceable to a SLURM job id", "every row", "the 30 sbatch runs have job ids; the 318 local rows have run_id only", "Partly"],
      ["Runtime MAPE (grouped CV)", "\u2264 15 %", "12.8 %", "Met"], ["Runtime MAPE (fixed validation)", "\u2264 15 %", "20.9 %", "**Not met**"], ["Runtime MAPE (unseen sizes)", "\u2264 15 %", "14.7 %", "Met"], ["Better than baselines", "yes", "yes (dummy 1629 %, formula 56.6 %)", "Met"],
      ["Failure recall (CV)", "\u2265 0.90", "0.93", "Met*"], ["Risk F1 (CV)", "\u2265 0.85", "0.95", "Met*"], ["API latency", "< 1 s", "35 ms", "Met"], ["Recommendation within limits", "valid", "valid, explained", "Met"],
      ["Real SLURM submission", "works", "real sbatch jobs in tests and dataset", "Met"], ["Automated tests", "pass", "144 / 144", "Met"], ["Speedup / efficiency scaling", "tables and graphs", "produced; oversubscribed on 1 core", "Method done; scaling not measurable here"]], [2700, 1700, 3300, 1326], { size: 16 }),
    p("* failures come from deliberate sweeps (see Section 44.9). Expected observations (n\u00b3 growth, OpenMP vs MPI, MPI memory) were confirmed where measurable: runtime follows n\u00b3 (Figure 6); MPI is slower than OpenMP at equal worker count and needs (p+4)\u00b7n\u00b2 memory; efficiency scaling could not be demonstrated on one core.", { size: 18 }));

  add(H1("48. Sample Output and Demonstration"),
    p("Command-line recommendation (real output, n = 1024, all implementations compared, 1-core machine):"),
    ...code(F.recommend_cli.split("\n").slice(0, 9).map((l) => l.length > 90 ? l.slice(0, 87) + "..." : l).join("\n")),
    p("Dashboard \u2014 Advisor page (prediction, risk, recommendation, explanation table):", { keepNext: true }),
    img("/home/claude/build_docs/adv_top.png", 560, "Figure 17: Advisor page"),
    p("Generated SLURM script and submit button:", { keepNext: true }), img("/home/claude/build_docs/adv_bottom.png", 520, "Figure 18: Generated script"),
    img(SHOT + "13_job_detail.png", 520, "Figure 19: Job detail after a real sbatch run: predicted 0.480 s, actual 0.518 s, error 7.3 %"),
    img(SHOT + "05_compare.png", 560, "Figure 20: Actual vs predicted comparison page"));

  add(H1("49. Advantages"),
    ...bl(["Complete working loop: HPC programming, scheduling, ML, web and databases in one project.", "Own reproducible data; every result can be repeated.", "Explainable: simple models, baselines, formulas and reasons.",
      "Safe by design: risk warning, safety margins, allow-lists, fixed templates, immutable predictions.", "Honest: measured, synthetic and mock data are separated and labelled.", "Self-improving with a promotion gate.", "Low cost: open source, one machine."]));
  add(H1("50. Limitations"),
    ...bl(["**One platform:** models describe the machine they were trained on (here a 1-vCPU virtual machine).", "**No real scaling data:** multi-worker runs are oversubscribed; scaling results need \u2265 8 physical cores.",
      "**Runtime accuracy:** fixed-validation MAPE 20.9 % (millisecond runs); only one application.", "**Risk labels:** produced by deliberate sweeps; memory limits emulated with prlimit (no cgroups in the container); organic failures untested; scores uncalibrated.",
      "**SLURM:** single node; no slurmdbd, so sacct MaxRSS comes from /usr/bin/time; wall times are whole minutes so short time-limit sweeps run only locally.", "**Not delivered:** CUDA run, OpenVINO, queue-time prediction, authentication."]));
  add(H1("51. Assumptions and Constraints"),
    ...bl(["A1 MPI sizes need not be divisible by the process count (Scatterv).", "A2 Only pure OpenMP and pure MPI are implemented; hybrid is rejected.", "A3 Memory in GiB; SLURM --mem in MiB.", "A4 Primary risk target = real job failure.",
      "A5 Fixed 20 % hash-based validation groups.", "A6 Models are valid for one machine.", "A7 Default time limit for risk features = 3600 s when none is given.", "A8 Peak memory from /usr/bin/time or sacct.", "A9 Synthetic data excluded from training unless explicitly requested.",
      "A10 Local mode is for development; real scheduler evidence is execution_mode = slurm.", "A11 The mock scheduler is for tests only.", "A12 Wall time = max(1.5\u00b7T, upper) + 30 s, rounded up to whole minutes.", "Constraint: three-week academic scope; one benchmark application."]));

  add(H1("52. Risk Analysis and Mitigation"),
    tbl(["Risk", "Mitigation", "Outcome"], [["SLURM set-up problems (munge, accounting)", "Standard configuration, early test, fallback to scontrol + /usr/bin/time", "Single-node SLURM working; accounting via fallback"], ["Noisy timing", "Warm-up, repetitions, medians, outlier rule", "Median spread 8 %; reported honestly"],
      ["Too little data", "Simple models, grouped CV, honest limits", "318 rows; limits stated"], ["No failed runs", "Controlled risk sweeps", "77 real failures"], ["MPI/OpenMP misconfiguration", "Printed thread/process counts; correctness checks", "Checksums identical"],
      ["Only 1 core available", "Flag oversubscription; no scaling claims; full matrix provided", "Documented"], ["Time overrun", "Core first, extras optional", "Core complete; CUDA/OpenVINO not done"]], [2700, 3600, 2726], { size: 16 }));

  add(H1("53. Project Feasibility Study"),
    h2("53.1 Technical Feasibility"), p("Demonstrated: everything runs on one Ubuntu machine with open-source tools; the full pipeline, 144 tests and real SLURM jobs ran on a 1-vCPU VM."),
    h2("53.2 Operational Feasibility"), p("A user fills one form and receives a prediction, a risk level, a recommendation and a ready script; administrators can review history and trigger gated retraining; the same code can be deployed on a login node or ported to a cluster (docs/05)."),
    h2("53.3 Economic Feasibility"), p("No licence cost (all open source). Dataset collection took about eight minutes of one core; the full synopsis matrix takes hours on a multi-core node. Cost saving in production is not claimed."));

  add(H1("54. Project Timeline and Milestones"),
    tbl(["Milestone", "Status"], [["M1 environment + SLURM test job", "Done"], ["M2 benchmarks + correctness", "Done"], ["M3 dataset (318 measured rows + 30 sbatch runs)", "Done"], ["M4 models v1 frozen", "Done"], ["M5 recommendation + script generator", "Done"], ["M6 Flask + database", "Done"],
      ["M7 SLURM submission from the app", "Done (real sbatch verified)"], ["M8 feedback + retraining gate", "Done"], ["M9 tests, documentation, report, PPTX, ZIP", "Done"], ["M10 optional CUDA / OpenVINO", "Not done"]], [5500, 3526], { size: 17 }));

  add(H1("55. Project Deliverables"),
    ...bl(["hpc-ai-advisor_final.zip: source code, benchmarks, scripts, tests, data, models, figures, documentation.", "HPC_AI_Advisor_Final_Report.docx and .pdf (this report).", "HPC_AI_Advisor_Presentation.pptx and .pdf (editable slides).", "Research_Paper.docx and .pdf (5-page IEEE-style paper with the real results and threats to validity).", "Viva_and_Presentation_Prep.docx and .pdf.",
      "reports/: acceptance report, test results, overhead measurements, performance tables, figures; screenshots/: nine dashboard screenshots."]));
  add(H1("56. Deployment and Usage"),
    ...bl(["**Single machine:** `make run` \u2192 http://127.0.0.1:5000; scheduler mode local (direct) or slurm (real).", "**Login node of a cluster:** the app must run where sbatch/sacct are available; bind to localhost and use SSH port forwarding; set partition/account in config.toml.",
      "**Modes:** slurm (real), local (direct, development), mock (tests only) \u2014 recorded per job; the UI shows a banner for mock.", "**Background polling:** `python -m hpcadvisor.cli monitor`."]));
  add(H1("57. User Instructions"),
    ...nl(["Open the Advisor page. Choose the application, matrix size, cores and memory (time limit and deadline optional).", "Press **Predict & recommend**; read the runtime, source badge, risk level and warnings.", "Read the candidate table and the explanation; excluded candidates show why.",
      "Review the generated script; press **Submit recommended job** (if the scheduler is enabled).", "Watch the job page (PENDING \u2192 RUNNING \u2192 COMPLETED). It refreshes automatically.", "Open **Actual vs predicted** for the error; open **Models** and **Performance** for evaluation and graphs."]));
  add(H1("58. Maintenance and Troubleshooting"),
    p("Routine: `make backup` (database copy), `make retrain` after enough new runs (gated), `make test` after changes, `make report` to refresh graphs. Full table of symptoms and fixes: docs/08_TROUBLESHOOTING.md. The most common ones:"),
    tbl(["Symptom", "Fix"], [["mpicc not found", "sudo apt install openmpi-bin libopenmpi-dev; make build"], ["MPI: not enough slots", "more ranks than cores: use --oversubscribe only for flagged experiments"], ["sinfo cannot contact controller", "sudo bash scripts/setup_slurm_single_node.sh; check munge"],
      ["sacct: accounting disabled", "expected without slurmdbd; fallback is automatic"], ["No trained model banner", "make dataset && make train"], ["NOT TRAINED: class imbalance", "collect the risk sweeps; heuristic rules are used meanwhile"], ["ModuleNotFoundError", "source .venv/bin/activate"]], [3300, 5726], { size: 16 }));
  add(H1("59. Applications of the Project"),
    ...bl(["Training aid for HPC courses (OpenMP, MPI, SLURM, ML in one project).", "Helper for new cluster users to choose resources.", "Template for site-specific resource advisors (retrain on a cluster's own accounting data).", "Basis for an Open OnDemand plug-in or SLURM job-submit helper."]));
  add(H1("60. Comparison Between Existing and Proposed Systems"),
    tbl(["Aspect", "Existing practice", "Proposed system"], [["Resource request", "Guess, copy, or request the maximum", "Data-driven, constrained, explained"], ["Failure risk", "Found after the job is killed", "Flagged before submission (labelled trained or heuristic)"], ["Wall time", "Very long or too short", "Based on prediction and upper estimate with margin"],
      ["Script writing", "Manual, error-prone", "Generated from a fixed template and validated numbers"], ["Learning", "Result forgotten", "Actual vs predicted stored; gated retraining"], ["Teaching value", "Separate topics", "One demo shows all"]], [2000, 3200, 3826], { size: 16 }));
  add(H1("61. Social and Industrial Relevance"),
    p("Better resource requests reduce wasted energy and shorten queues for everyone on shared national facilities (such as the PARAM systems at C-DAC). Skills in job management combined with machine learning are directly useful in HPC centres, research computing groups and cloud-HPC operations."));
  add(H1("62. Future Scope"),
    ...bl(["More applications (stencil, FFT, N-body, sparse kernels) and real scientific codes.", "Hardware features (CPU model, cache, bandwidth) for one model across machines; transfer learning.", "Multi-node and network effects; GPU and heterogeneous runs (CUDA to be verified on a GPU).",
      "Uncertainty with prediction intervals (quantile regression, conformal prediction); calibrated risk.", "Online learning and drift detection; energy prediction; queue-wait prediction.", "Open OnDemand / job-submit plug-in; containers (Apptainer/Docker); authentication and per-user history; OpenVINO inference."]));
  add(H1("63. Conclusion"),
    p("Choosing resources for an HPC job is a guessing game that costs users time and clusters efficiency. This project replaces the guess by an informed, explained estimate learned from real measurements, and checks every prediction against the real run. A C benchmark in three forms, a controlled dataset of 318 measured runs (plus 30 through real SLURM), explainable runtime and risk models, a constrained recommender, a SLURM job layer verified with real jobs, a Flask dashboard and API, a gated feedback loop and 144 passing tests were delivered. The limits are stated plainly: one machine with one core (so no scaling conclusions), one application, a small dataset, deliberately produced failures, and no GPU run. The path to a larger and more realistic system is clear: run the provided full matrix on a multi-core node or cluster, retrain, and extend to more applications."),
    callout("**\u201cThe model is useful only when we compare its prediction with the real HPC run.\u201d**"));

  add(H1("64. References"),
    ...[
      "[1] A. B. Yoo, M. A. Jette, M. Grondona, \u201cSLURM: Simple Linux Utility for Resource Management,\u201d JSSPP 2003, LNCS 2862, Springer, pp. 44\u201360.",
      "[2] D. Tsafrir, Y. Etsion, D. G. Feitelson, \u201cBackfilling Using System-Generated Predictions Rather than User Runtime Estimates,\u201d IEEE TPDS 18(6), 2007, pp. 789\u2013803.",
      "[3] W. Smith, I. Foster, V. Taylor, \u201cPredicting Application Run Times Using Historical Information,\u201d JSSPP 1998, LNCS 1459, pp. 122\u2013142.",
      "[4] A. Matsunaga, J. A. B. Fortes, \u201cOn the Use of Machine Learning to Predict the Time and Resources Consumed by Applications,\u201d CCGrid 2010, pp. 495\u2013504.",
      "[5] E. Gaussier, D. Glesser, V. Reis, D. Trystram, \u201cImproving Backfilling by Using Machine Learning to Predict Running Times,\u201d SC \u201915, ACM, 2015.",
      "[6] G. M. Amdahl, \u201cValidity of the Single Processor Approach to Achieving Large Scale Computing Capabilities,\u201d AFIPS 1967, pp. 483\u2013485.",
      "[7] J. L. Gustafson, \u201cReevaluating Amdahl\u2019s Law,\u201d CACM 31(5), 1988, pp. 532\u2013533.", "[8] L. Breiman, \u201cRandom Forests,\u201d Machine Learning 45(1), 2001, pp. 5\u201332.",
      "[9] T. Chen, C. Guestrin, \u201cXGBoost: A Scalable Tree Boosting System,\u201d KDD 2016, pp. 785\u2013794 (comparison model named in the synopsis; not used in this implementation).",
      "[10] F. Pedregosa et al., \u201cScikit-learn: Machine Learning in Python,\u201d JMLR 12, 2011, pp. 2825\u20132830.", "[11] W. McKinney, \u201cData Structures for Statistical Computing in Python,\u201d SciPy 2010, pp. 56\u201361.",
      "[12] S. Williams, A. Waterman, D. Patterson, \u201cRoofline: An Insightful Visual Performance Model for Multicore Architectures,\u201d CACM 52(4), 2009, pp. 65\u201376.",
      "[13] B. Chapman, G. Jost, R. van der Pas, Using OpenMP, MIT Press, 2008.", "[14] W. Gropp, E. Lusk, A. Skjellum, Using MPI, 3rd ed., MIT Press, 2014.", "[15] D. B. Kirk, W. W. Hwu, Programming Massively Parallel Processors, 4th ed., Morgan Kaufmann, 2022.",
      "[16] P. S. Pacheco, An Introduction to Parallel Programming, Morgan Kaufmann, 2011.", "[17] A. Grama et al., Introduction to Parallel Computing, 2nd ed., Addison-Wesley, 2003.", "[18] A. G\u00e9ron, Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd ed., O\u2019Reilly, 2022.",
      "[19] T. Hastie, R. Tibshirani, J. Friedman, The Elements of Statistical Learning, 2nd ed., Springer, 2009.", "[20] OpenMP ARB, OpenMP API Specification, https://www.openmp.org/specifications/", "[21] MPI Forum, MPI: A Message-Passing Interface Standard, v4.0, 2021, https://www.mpi-forum.org/docs/",
      "[22] SchedMD, Slurm Workload Manager Documentation, https://slurm.schedmd.com/documentation.html", "[23] SchedMD, sacct manual, https://slurm.schedmd.com/sacct.html", "[24] SchedMD, sbatch manual, https://slurm.schedmd.com/sbatch.html",
      "[25] Pallets Projects, Flask Documentation, https://flask.palletsprojects.com/", "[26] scikit-learn User Guide, https://scikit-learn.org/stable/user_guide.html", "[27] pandas Documentation, https://pandas.pydata.org/docs/",
      "[28] NVIDIA, CUDA C++ Programming Guide, https://docs.nvidia.com/cuda/cuda-c-programming-guide/", "[29] Intel, OpenVINO Documentation, https://docs.openvino.ai/", "[30] SQLite Documentation, https://www.sqlite.org/docs.html",
      "[31] C-DAC HPC + AI project discussion document, \u201cAI-Assisted HPC Job Performance Prediction & Resource Recommendation\u201d (13 slides)."].map((t) => p(t, { size: 18, after: 60 })));

  add(H1("65. Appendix"),
    h2("65.1 Source Code Overview"),
    ...code("hpc-ai-advisor/\n  benchmarks/  sequential openmp mpi cuda_optional common (+ Makefile)\n  src/hpcadvisor/  config validation features parsing environment runner collect\n                   dataset models predict recommend slurm scheduler jobs feedback\n                   database analysis cli web/app.py\n  templates/ static/   Flask pages, CSS, JS, plots\n  config/config.toml   every limit and path      database/migrations/001_initial.sql\n  artifacts/models/    versioned models          data/{raw,processed,sample,slurm_demo}\n  scripts/ tests/ docs/ reports/ screenshots/ presentation/"),
    tbl(["Area", "Lines"], Object.entries(F.loc).map(([k, v]) => [k, String(v)]), [5500, 3526], { size: 16 }),
    h2("65.2 Sample Log Files"),
    ...code("# jobs/hpcadv_matmul_omp_39.out  (real SLURM job)\nJOBINFO,39,vm,1,1\nRESULT,matmul_omp,1024,1,0.517612,OK,2.685816604474e+08,0.517612\nTIMEV,0.53,27028\n\n# OpenMP and MPI checksums agree (n = 200)\nRESULT,matmul_seq,200,1,0.0014,OK,<same checksum>,0.0014\nRESULT,matmul_omp,200,4,0.0009,OK,<same checksum>,0.0009\nRESULT,matmul_mpi,200,3,0.0016,OK,<same checksum>,0.0013"),
    h2("65.3 Sample Generated Reports"),
    p("Performance table excerpt (reports/performance_table.csv; median runtime, spread, speedup and efficiency against the sequential run):"),
    tbl(["application", "n", "p", "median s", "spread %", "speedup", "efficiency"], F.perf, [1900, 800, 700, 1400, 1300, 1500, 1426], { size: 15 }),
    gap(), p("Acceptance report (generated by make acceptance):"), ...code(F.acceptance.split("\n").filter((l) => l.startsWith("| ") && !l.startsWith("| Area") && !l.startsWith("|---")).map((l) => l.split("|").slice(1, 4).map((s) => s.trim().replace(/\*\*/g, "")).join(" | ").slice(0, 90)).join("\n")),
    h2("65.4 Test Cases and Results"),
    p("144 tests, 144 passed (reports/test_results_verbose.txt). Per file counts are in Section 44. Command: `make test`."),
    h2("65.5 Screenshots of Execution"),
    img(SHOT + "01_dashboard.png", 480, "Home page"), img(SHOT + "04_jobs.png", 480, "Jobs and monitoring"), img(SHOT + "06_models.png", 480, "Model evaluation"), img(SHOT + "12_status.png", 480, "System status and diagnostics"),
    h2("65.6 Abbreviations and Glossary"),
    tbl(["Term", "Meaning"], [["HPC", "High Performance Computing"], ["SLURM", "Simple Linux Utility for Resource Management (batch scheduler)"], ["OpenMP", "Shared-memory parallel programming API"], ["MPI", "Message Passing Interface"], ["Wall time", "Maximum real time a job may run (--time)"],
      ["MaxRSS", "Peak resident memory reported by sacct"], ["OOM", "Out-of-memory: the job exceeded its memory"], ["MAE / RMSE / MAPE", "Mean absolute / root-mean-square / mean absolute percentage error"], ["R\u00b2", "Fraction of variance explained"], ["F1", "Harmonic mean of precision and recall"],
      ["CV", "Cross-validation"], ["Oversubscription", "More workers than physical cores"], ["Karp\u2013Flatt", "Experimentally measured serial fraction e"], ["Amdahl / Gustafson", "Fixed-size / scaled-size speedup laws"], ["DFD", "Data-flow diagram"], ["CSRF", "Cross-site request forgery"]], [2600, 6426], { size: 16 }));
  return o;
};
