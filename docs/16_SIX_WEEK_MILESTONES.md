# AI-Driven HPC Job Performance Prediction and Resource Recommendation System
## Six-Week Milestone Plan (deployment, evaluation and final submission)

**Project guide:** Dr. Siddhivinayak Kulkarni  
**Team:** Akanksha Jadhao (260740150004) - Harshal Wasekar (260740150011) - Kaveri Jarhad (260740150012) - Pratik Abhang (260740150018) - Shubhangi Khavle (260740150025)

**How to read this plan.** The repository delivered with this project is the **reference implementation** (release 1.2, 271 tests, lint clean). The six weeks are the team's own work schedule: analysis and design (Week 1), **two weeks of coding implementation (Weeks 2 and 3)**, then integration on the real cluster, hardening and final submission. In the coding weeks each member implements, runs, adapts and extends the modules assigned below with the reference code as the starting point, and writes the tests for them; nothing is submitted that its author cannot explain. Dates are fixed by the team at the start of Week 1; every Friday ends with a review with the guide.

### Proposed roles (adjust as a team)
| Member | Main responsibility | Back-up |
|---|---|---|
| Harshal Wasekar | Cluster and SLURM: nodes, munge, NFS, `run_all.sh`, failure drills | Pratik |
| Pratik Abhang | Integration, deployment, versions, security, release package | Harshal |
| Akanksha Jadhao | Data collection, models, evaluation, green computing | Shubhangi |
| Kaveri Jarhad | Dashboard, API, user trials, any-application onboarding | Akanksha |
| Shubhangi Khavle | Testing, documentation, report, presentation, viva preparation | Kaveri |

## Overview
| Week | Phase | Milestone (what must exist at the end of the week) | Evidence |
|---|---|---|---|
| 1 | Analysis, design, environment | Requirements and architecture approved; the four machines run the same software; SLURM sees 3/3 workers | `hpcadv doctor --cluster` exit code 0; diagrams |
| **2** | **Coding implementation - sprint 1: core engine** | Benchmarks, runner, data collection and validation, database, features and models implemented and unit-tested | module tests pass; dataset validation report; trained models |
| **3** | **Coding implementation - sprint 2: platform** | Recommender, SLURM integration, feedback loop, dashboard, API, terminal tools, any-application, green computing, live cluster view and diagnosis implemented; lint clean | end-to-end predict - recommend - run - compare on SLURM; full test suite and lint pass |
| 4 | Integration and real data | System runs on the real cluster; multi-node data collected; models retrained and evaluated | evaluation tables; 20 real jobs with actual vs predicted |
| 5 | Testing, hardening, users | Permanent service with TLS, backup/restore, failure drills, soak test, user trial | drill log, restore proof, feedback list |
| 6 | Final evaluation and submission | Report, paper, presentation and viva guide rebuilt with cluster results; demo; signed-off release | documents, demo, guide sign-off |

## Week 1 - Analysis, design and environment
**Goal:** everybody understands the problem and the design, and one identical, verified software stack runs on masternode and worknode1-3.

| Task | Owner | Done when |
|---|---|---|
| Requirements, scope, risks; read the synopsis and `docs/01_REQUIREMENTS_AND_PLAN.md` | all | scope list agreed with the guide |
| Architecture, data flow and database design (`docs/03_ARCHITECTURE.md`, `make_diagrams.py`) | Pratik, Shubhangi | diagrams approved |
| Host names, IPs, subnet, passwordless ssh from the master to every worker | Harshal | `ssh worknodeN true` works |
| `./run_all.sh --subnet <subnet> --workers "worknode1 worknode2 worknode3"` | Harshal, Pratik | every step finished or skipped |
| `bash scripts/sync_versions.sh`, `hpcadv versions --cluster`, `hpcadv doctor --cluster`; stopped-slurmd drill | Pratik, Harshal | all SAME; exit code 0; drill noted |

**Exit criteria:** SLURM ON, 3/3 nodes connected, MPI job across all nodes correct, versions identical, design approved.
**Risks:** host name or clock mismatch (munge fails) - check `chronyc tracking`; firewall on ports 6817-6818.

## Week 2 - Coding implementation, sprint 1: core engine
**Goal:** the measurement and learning engine works on one node and is tested.

| Module (repository path) | What is implemented / extended | Owner | Done when |
|---|---|---|---|
| `benchmarks/` (C: sequential, OpenMP, MPI) | kernels with correctness check and checksum; timing; argument validation | Harshal | identical checksums for all three; bad arguments rejected |
| `runner.py`, `parsing.py`, `environment.py` | safe process execution, time and memory limits, result parsing, environment record | Harshal | timeouts and OOM are detected and labelled |
| `collect.py`, `dataset.py`, `validation.py` | resumable data collection, validation and cleaning, warm-up removal, failure sweeps | Akanksha | validated dataset + validation report |
| `database.py`, `database/migrations/` | schema, immutable predictions, migrations | Kaveri | schema tests, integrity check ok |
| `features.py`, `models.py`, `predict.py` | features, runtime and risk models, baselines, grouped cross-validation, unseen-size test, intervals, warnings | Akanksha | models trained; evaluation tables |
| `tests/` for every module above | unit tests | Shubhangi | module tests pass |

**Exit criteria:** one-node pipeline `build - collect - dataset - train - evaluate` runs from a clean checkout; module tests pass.
**Risks:** noisy timings - repetitions >= 3 and report the spread; too few failure rows - run the deliberate sweeps.

## Week 3 - Coding implementation, sprint 2: platform
**Goal:** the complete predict - recommend - run - compare loop on SLURM, with the dashboard and terminal tools.

| Module (repository path) | What is implemented / extended | Owner | Done when |
|---|---|---|---|
| `recommend.py` | candidate search, hard constraints (cores and memory per node, nodes), goals, explanations | Akanksha | all candidates listed with keep/exclude reason |
| `slurm.py`, `scheduler.py`, `jobs.py`, `feedback.py` | job-script generator, sbatch/squeue/sacct/scancel with allow-list, multi-node, node used, feedback and gated retraining | Harshal, Pratik | real job runs; predicted vs actual stored |
| `web/` (`app.py`, `extras.py`, `charts.py`), `templates/`, `static/` | dashboard, advisor, job page, cluster page, downloads, versions, animations, API | Kaveri | every page returns 200; chips update live |
| `live.py`, `diagnostics.py`, `versions.py`, `cli_extra.py` | node connection check, job diagnosis, version comparison, terminal tools | Pratik | `doctor` and `status` correct with a stopped worker |
| `generic/`, `green/` | any-application profiling and advice; energy and carbon estimates | Akanksha, Kaveri | registered example applications predicted; carbon report |
| `tests/`, `ruff` | tests for every new module; lint clean | Shubhangi | full suite and lint pass |

**Exit criteria:** from a clean install, `hpcadv wizard` completes a real SLURM job and prints predicted versus actual; the full test suite passes; lint is clean.
**Risks:** scope creep - the optional items (extra applications, cosmetic changes) are cut first.

## Week 4 - Integration and real data
**Goal:** know how accurate the system is on *this* cluster, honestly.

| Task | Owner | Done when |
|---|---|---|
| Run the data collection on the real cluster, including multi-node runs and failure sweeps | Akanksha | raw CSV files for single-node and multi-node runs |
| `make dataset`, `make train`, `make evaluate`; compare with the reference (1-vCPU) models and the baselines | Akanksha | table: grouped-CV error, unseen-size error, risk precision/recall |
| Gated retraining test and rollback test | Shubhangi | gate accepts/rejects as designed |
| Prediction versus actual on at least 20 real jobs through the dashboard | Kaveri | actual-vs-predicted table and graph |

**Targets (measured, not promised):** runtime error <= 15 % (grouped CV), failure-risk recall >= 0.90, prediction time < 1 s. Misses are reported as they are.

## Week 5 - Testing, hardening and users
| Task | Owner | Done when |
|---|---|---|
| `sudo bash deploy/install.sh`; nginx with TLS; the service survives a reboot | Pratik | dashboard reachable over https |
| Backup with `deploy/backup.sh` and restore on a clean machine | Pratik | restore proof |
| Failure drills: stop slurmd, stop slurmctld, impossible request, cancel a running job | Harshal | each shows the right status and diagnosis |
| Soak test: 100 jobs over a day without manual action | Shubhangi | no stuck jobs; log kept |
| User trial with two real applications (`docs/11_ANY_APPLICATION_GUIDE.md`) and green settings for the site | Kaveri, Akanksha | feedback list; fixes merged |
| Security review: secrets, ports, NFS export subnet, users | Pratik | checklist signed |

## Week 6 - Final evaluation and submission
| Task | Owner | Done when |
|---|---|---|
| Rebuild report, paper, presentation and viva guide with the cluster results (`docs/build_scripts`) | Shubhangi, Akanksha | numbers in the documents come from the cluster data |
| Final screenshots on the real cluster (`scripts/take_screenshots.py`) | Kaveri | screenshots show real nodes |
| Demo rehearsal (wizard + dashboard + stopped-node drill) and viva questions | all | demo under 15 minutes; every member answers |
| Final test run, lint, `hpcadv doctor --cluster`, clean install from the zip | Pratik | all green |
| Release package and guide sign-off | Pratik, guide | final zip + signed acceptance record |

## Weekly routine, definition of done, slip rules
Monday: plan (30 min). Daily: 10-minute stand-up. Friday: demo of the week's milestone to the guide; update this plan (done / slipped / why); keep `CHANGELOG.md` current.
**Definition of done:** works on the cluster; has evidence (output, screenshot or log); tests pass; documentation updated; reviewed by a second member.
**Slip rule:** if a week's exit criteria are not met, the next week starts with the missing items; Week 6 never shrinks; optional work is cut first. The two coding weeks (2 and 3) are protected: no other task is scheduled against them except the daily stand-up and the Friday review.
