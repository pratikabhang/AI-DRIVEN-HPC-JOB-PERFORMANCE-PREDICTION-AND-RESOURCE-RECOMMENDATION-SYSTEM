const L = require("./lib");
const { p, h2, bl, tbl, gap, img, code, callout } = L;
const SHOT = "/home/claude/hpc-ai-advisor/screenshots/";

module.exports = function (H1, F) {
  const o = [];
  const add = (...x) => x.forEach((e) => (Array.isArray(e) ? o.push(...e) : o.push(e)));
  add(H1("66. Release 1.2: The Merged System"),
    p("Release 1.2 merges the two lines of development of this project into one code base with one test suite: (a) the **cluster, any-application and green-computing line** (master node and worker nodes, advisor for any command-line program, energy and carbon estimates, one-command setup) and (b) the **modern interface line** (animated dashboard, live cluster view, job diagnosis, downloads, terminal tools, identical software versions on all nodes, production deployment). Sections 1 to 65 describe the matrix-multiplication study on which the machine-learning models were first built and measured; sections 66 to 75 describe what the merged release adds and the work plan."),
    tbl(["Capability", "What it does", "Where"], [
      ["Predict, then run, then compare", "Runtime and failure risk are predicted and stored before the run; after the run the real runtime is measured and the error is shown", "Job advisor, job page, Actual vs predicted"],
      ["Any application", "Describe your own program in a JSON spec; the system profiles it with real runs, trains models and advises", "My applications, `hpcadv app ...`"],
      ["Green computing", "Energy (kWh) and carbon (gCO2e) per job and a greener-configuration goal", "Green computing, `hpcadv green ...`"],
      ["Cluster view", "Master and every worker: state, CPU and memory use, running jobs, real TCP check of each slurmd, connectivity test", "Cluster nodes, `hpcadv status`"],
      ["SLURM ON/OFF and nodes connected", "Shown on every page and refreshed every 8 seconds", "Top bar of the dashboard"],
      ["Node used by a job", "The node(s) a job ran on are recorded and shown", "Job page, Jobs list"],
      ["Why is my job stuck?", "Automatic diagnosis with the action to take", "Job page, `/api/jobs/<id>/diagnose`"],
      ["Downloads", "CSV, JSON and ZIP exports; per-job script, output and report", "Downloads page, `/download/...`"],
      ["Terminal tools", "status, doctor, versions, wizard, watch", "`hpcadv ...`"],
      ["Same versions on all nodes", "Master versions are installed on the workers; verified", "`scripts/sync_versions.sh`, `hpcadv doctor --cluster`"],
      ["Production deployment", "Installer, systemd service, nginx TLS, backup, container files", "`deploy/`"]], [2300, 4400, 2326], { size: 16 }),
    gap());

  add(H1("67. Any-Application Advisor"),
    p("The advisor is not tied to matrix multiplication. **Any command-line program** (C, Fortran, Python or a vendor binary) can be registered with a small JSON specification that states how to start it, which inputs it has and how its runtime is printed. No model can know a program it has never seen, so the system **measures** it: a profiling campaign runs the program (locally or through `sbatch`) on a small, automatically chosen set of inputs and resource sizes, learns how runtime and memory scale, reports the **measured cross-validated error** and only then predicts. Every prediction carries a 90 % interval and a confidence level and is flagged when it extrapolates beyond the profiled range."),
    ...bl(["Four ready examples are included: `stencil2d`, `montecarlo_pi`, `nbody` (C with OpenMP) and `fft_bench` (Python with NumPy).", "Commands: `make examples`, `make apps-register`, `make apps-profile APP=nbody`, `hpcadv app recommend nbody bodies=6000 steps=40 --all`, `hpcadv app run nbody ...`.",
      "Experiments are chosen by a design-of-experiments step with active learning: cheap runs first, then where the model is least certain, stopping when the target accuracy is reached.", "Every job of a registered application is tracked; prediction versus actual feeds a gated retraining step (a new model is accepted only if it is not worse)."]),
    p("Honest limit: the accuracy of a registered application is whatever its own profiling reports. It is shown next to every prediction and must be re-measured when the hardware or the software versions change."), gap());

  add(H1("68. Green Computing"),
    p("Energy and carbon are **estimated** with the Green Algorithms method (operational emissions only):"),
    ...code("energy [kWh]   = runtime[h] x (cores x TDP_per_core x usage + memory_GB x 0.3725 W) x PUE / 1000\ncarbon [gCO2e] = energy x carbon_intensity [g/kWh]"),
    p("The settings are in the `[green]` section of `config/config.toml` (TDP per core, PUE, carbon intensity of the local electricity grid, CPU usage model, per-partition profiles). The default carbon intensity is a **placeholder** and must be replaced by the value of the user's location. The recommender has a goal **greenest**; every recommendation shows its footprint and the saving compared with the fastest valid configuration. Values are estimates, not measurements."),
    img(SHOT + "11_green.png", 500, "Figure 68.1: Green computing page"), gap());

  add(H1("69. Cluster Deployment: Master and Worker Nodes"),
    p("The target system is a SLURM cluster with one **master node** (`masternode`) and three **worker nodes** (`worknode1`, `worknode2`, `worknode3`). More workers can be added by naming them in the setup command and in `[cluster] worker_nodes`."),
    tbl(["Node", "What runs there", "What the user does there"], [
      ["masternode (controller)", "slurmctld, munge, NFS server for the shared project folder, the dashboard (`make run`), the Python environment, the compiler, the SQLite database and the models", "Everything: `./run_all.sh`, browser and terminal tools, submitting and watching jobs"],
      ["worknode1, 2, 3 (compute)", "slurmd, munge, NFS client (the shared folder at the same path), Open MPI runtime, the compiled programs through NFS", "Nothing during normal use; SLURM starts the jobs there"],
      ["User's PC", "A web browser", "Opens http://127.0.0.1:5000 through an SSH tunnel to the masternode (or the cluster address if the dashboard is bound to it)"]], [2200, 4300, 2526], { size: 16 }),
    h2("69.1 Automatic setup"),
    ...code("./run_all.sh --subnet 192.168.1.0/24 --workers \"worknode1 worknode2 worknode3\""),
    p("The script performs, in order: preflight checks, master setup, setup of every worker over ssh, **software-version synchronisation**, the test suite, the cluster check (`srun` on every node and an MPI job across the nodes), demo applications, data collection and training, reports, green-computing summary and the start of the dashboard. It can be repeated; finished steps are skipped."),
    h2("69.2 Live connection status"),
    p("The dashboard shows **SLURM ON/OFF** and **\"3 / 3 nodes connected\"** on every page. A node counts as connected only if SLURM reports a usable state **and** a TCP connection to its slurmd port succeeds, so a stopped slurmd is detected immediately, even while SLURM still lists the node as idle. The Cluster page adds CPU and memory allocation, the jobs running on each node, a topology diagram and a connectivity test that runs one task on every node with `srun`."),
    img(SHOT + "03_cluster.png", 560, "Figure 69.1: Cluster nodes page - master and three workers, all connected"),
    h2("69.3 Verification performed"),
    p("The real machines of the project team were not available to the authors of this document. The cluster features were therefore verified on **one machine that emulates a controller and three worker nodes** (one slurmctld and three slurmd processes with different ports, real SLURM 23.11.4, real munge, real Open MPI, `scripts/emulate_cluster_one_host.sh`):"),
    ...bl(["`hpcadv status` and `hpcadv doctor --cluster` reported SLURM ON and 3/3 nodes connected; `hpcadv versions --cluster` compared all nodes and found them identical.", "The terminal wizard predicted a job, recommended resources, submitted it through `sbatch`, followed it and printed predicted versus actual; the job record kept the node it ran on (`worknode1`).",
      "After stopping the slurmd of `worknode2` the status changed to **2/3 connected, worknode2 NOT CONNECTED**, `hpcadv doctor` failed with the fix to apply, and the top-bar chip turned amber.", "A 3-node MPI job (`sbatch -N3`) ran correctly across the emulated nodes."]),
    callout("Network behaviour between physical machines (NFS speed, MPI over the real network) is not tested by the emulation. After installation on the real cluster the acceptance step is `hpcadv doctor --cluster` with exit code 0."), gap());

  add(H1("70. Modern Dashboard and Terminal Tools"),
    p("The dashboard has a sidebar layout, a light and a dark theme, smooth page and chart animations (disabled automatically for users who prefer reduced motion), live status chips, KPI cards and server-drawn SVG charts. No inline scripts or styles are used, so a strict Content-Security-Policy stays active."),
    img(SHOT + "01_dashboard.png", 560, "Figure 70.1: Dashboard - SLURM status, KPIs, actual vs predicted, job states"),
    h2("70.1 Predict first, then run, then see the actual"),
    ...bl(["**Job advisor**: enter application, size, cores; the page shows the predicted runtime and risk, the recommended cores, nodes, memory and time limit, and every candidate with the reason it was kept or excluded.", "**Run**: one button runs the recommended configuration.", "**Job page**: live state, the node(s) used, the automatic diagnosis, then predicted, actual and error side by side."]),
    img(SHOT + "13_job_detail.png", 520, "Figure 70.2: Job page after a real sbatch run with node, diagnosis, predicted and actual"),
    h2("70.2 Why is my job stuck?"),
    p("The diagnosis translates SLURM reasons into plain words and checks the request against the cluster: *Waiting for free CPUs*, *a requested node is not available*, *needs 8 cores per node but the largest node has 4*, *asks 50 GB per node but the largest node has 15 GB*, *pending although every node is idle*, *running longer than predicted*, time-out, out-of-memory, failure and cancellation. Every finding states the action to take."),
    h2("70.3 Downloads"),
    p("CSV, JSON and ZIP exports of the benchmark history, the jobs, actual versus predicted, the models and metrics, the training dataset and the cluster state, and for every job its script, output and a JSON report. Only allow-listed names are served."),
    img(SHOT + "07_downloads.png", 480, "Figure 70.3: Downloads page"),
    h2("70.4 Terminal tools"),
    tbl(["Command", "Purpose"], [["`hpcadv status`", "SLURM ON/OFF, nodes connected with CPU and memory, jobs, models"], ["`hpcadv doctor [--cluster]`", "All checks with the fix for each failure; exit code 1 when something is wrong"], ["`hpcadv versions [--cluster] [--json]`", "Installed versions; with --cluster compares every node"],
      ["`hpcadv wizard [--yes]`", "Guided predict - recommend - run - actual versus predicted"], ["`hpcadv watch JOB_ID`", "Follow a job to its end and print predicted versus actual"]], [3300, 5726], { size: 16 }), gap());

  add(H1("71. Identical Software Versions on All Nodes"),
    p("Different compiler, MPI or SLURM versions on different nodes make timings incomparable and can break MPI jobs. The system therefore enforces and checks identical versions."),
    ...bl(["`bash scripts/sync_versions.sh` records the exact package versions installed on the master (gcc, g++, make, libgomp, Open MPI, SLURM, munge, time, numactl, Python) in `deploy/versions.lock` and installs exactly those versions on every worker over ssh (`--check-only` only reports).", "`run_all.sh` runs it as a step after the workers are set up.",
      "`hpcadv versions --cluster` and `hpcadv doctor --cluster` run one fixed command per node through SLURM and compare the results; the dashboard page **Versions** shows the same.", "Python libraries are pinned in `requirements.txt`; `hpcadv doctor` reports every installed library that differs from its pin."]),
    img(SHOT + "08_versions.png", 500, "Figure 71.1: Versions page"), gap());

  add(H1("72. Deployment, Operation and Commercialisation"),
    tbl(["Model", "Use"], [["Cluster (recommended)", "`./run_all.sh` for the first setup, then `sudo bash deploy/install.sh` on the master for a permanent hardened systemd service"], ["Single server", "`./run_all.sh --local`"], ["Container", "`docker compose -f deploy/docker-compose.yml up -d` for evaluation (mode local; SLURM and the MPI nodes stay outside the container; not tested in the delivery sandbox)"]], [2300, 6726], { size: 16 }),
    gap(), p("**Security**: random secret key, CSRF protection, strict CSP, no shell for scheduler calls (allow-listed commands with validated arguments and time-outs), server-side validation of every input, TLS through nginx (`deploy/nginx-hpc-advisor.conf`), NFS limited to the cluster subnet. **Operation**: nightly `deploy/backup.sh`, gated retraining, journal and SLURM logs, schema migrations that run automatically on upgrade."),
    p("**Commercial use.** The repository is under the MIT licence, which allows commercial use and resale. Suggested models are open core (enterprise add-ons such as SSO and multi-cluster view under a commercial licence), support and services (installation, training, tuning, custom application models) and managed hosting. A customer hand-over contains the acceptance run (`make acceptance`, `hpcadv doctor --cluster`), the installation record (`hpcadv versions --cluster`, `deploy/versions.lock`, the final configuration), training and an honest performance statement measured on the customer's own cluster. Licensing, intellectual-property and data-protection terms must be reviewed by a lawyer and by the institute before a sale (`docs/15_COMMERCIAL_GUIDE.md`)."), gap());

  add(H1("73. How to Run and Which Node"),
    tbl(["Step", "Where", "Command or action"], [
      ["1. Unzip the project", "masternode", "`unzip hpc-ai-advisor-cluster-green_v1.2_FINAL.zip && cd hpc-ai-advisor-cluster`"],
      ["2. One-time automatic setup", "masternode (it configures the workers over ssh)", "`./run_all.sh --subnet 192.168.1.0/24 --workers \"worknode1 worknode2 worknode3\"`"],
      ["3. Check everything", "masternode", "`source .venv/bin/activate && hpcadv doctor --cluster`"],
      ["4. Start the dashboard", "masternode", "`make run` (or the systemd service); from your PC `ssh -L 5000:127.0.0.1:5000 user@masternode`, then open http://127.0.0.1:5000"],
      ["5. Predict, run, compare", "browser or masternode terminal", "Job advisor then Run, or `hpcadv wizard`"],
      ["6. If a node is red", "that worker, then masternode", "`sudo systemctl restart munge slurmd`; then `sudo scontrol update nodename=<node> state=resume`"],
      ["7. Try without the real cluster", "one Ubuntu machine", "`sudo bash scripts/emulate_cluster_one_host.sh` or `./run_all.sh --local`"]], [2300, 2500, 4226], { size: 16 }), gap());

  add(H1("74. Verification of the Merged Release"),
    tbl(["Check", "Result"], [
      ["Automated tests", `${F.total_tests} tests in ${Object.keys(F.tests).length} files; all pass (tests that need a running SLURM controller skip when none is running and pass against the emulated cluster)`],
      ["Static analysis", "ruff reports no findings on src, tests and scripts"],
      ["Pages", "all dashboard pages return HTTP 200; downloads are allow-listed (unknown names return 404)"],
      ["Real SLURM", "end-to-end job through sbatch with node recorded; 3-node MPI job; detection of a stopped worker (emulated cluster on one machine)"],
      ["Documentation", "docs 01 to 16, README, CHANGELOG; this report, the research paper, the presentation, the viva guide, the six-week plan and LaTeX sources"]], [2300, 6726], { size: 16 }),
    p("Open items stated honestly: the physical four-machine cluster has to be verified by the team with `hpcadv doctor --cluster`; measured accuracy figures in sections 1 to 65 come from a one-core build machine; CUDA code is not compiled here; the container files are untested; `slurmdbd` accounting (sacct reports) was not tested."), gap());

  add(H1("75. Six-Week Milestone Plan (Two-Week Coding Phase)"),
    p("The work is planned in six weeks and reviewed every Friday with the project guide, Dr. Siddhivinayak Kulkarni. **Weeks 2 and 3 are the coding implementation phase** (two weeks). The delivered repository is the reference implementation: in these two weeks each member implements, runs, adapts and extends the modules assigned below and writes their tests, so that every member can explain every line they submit. The detailed plan with owners and exit criteria is in `docs/16_SIX_WEEK_MILESTONES.md`."),
    tbl(["Week", "Phase", "Main work", "Exit criteria / evidence"], [
      ["1", "Analysis, design and environment", "Requirements, architecture, dataset design, repository and environment; cluster bring-up (masternode + worknode1-3) with identical versions", "`hpcadv doctor --cluster` exit code 0; architecture and data-flow diagrams approved"],
      ["2", "Coding implementation - sprint 1: core engine", "C benchmarks (sequential, OpenMP, MPI) with verification; runner and parser; data collection and validation; SQLite schema; features; runtime and risk models; unit tests", "Benchmarks give identical checksums; dataset validated; models trained; module tests pass"],
      ["3", "Coding implementation - sprint 2: platform", "Recommender and hard constraints; SLURM script generator, sbatch/squeue/sacct and multi-node; feedback loop; Flask dashboard, API and terminal tools; any-application and green modules; live cluster view and diagnosis; lint", "Predict - recommend - run - compare works end to end on SLURM; full test suite and lint pass"],
      ["4", "Integration and real data", "Run on the real cluster; collect multi-node data; retrain and evaluate; compare with reference models", "Evaluation tables from cluster data; actual-vs-predicted on at least 20 real jobs"],
      ["5", "Testing, hardening and users", "Failure drills, backup/restore, TLS service, soak test, security review, user trial with two real applications", "Drill log, restore proof, user feedback handled"],
      ["6", "Final evaluation and submission", "Rebuild report, paper, presentation and viva guide with cluster results; demo rehearsal; release package", "Documents match measured results; guide sign-off"]], [600, 2300, 3626, 2500], { size: 15 }),
    callout("If a week's exit criteria are not met, the next week starts with the missing items; the evaluation and documentation of Week 6 never shrink. Dates are fixed by the team at the start of Week 1."));
  return o;
};
