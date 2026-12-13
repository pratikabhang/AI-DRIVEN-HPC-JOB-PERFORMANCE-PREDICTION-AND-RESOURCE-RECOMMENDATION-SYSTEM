# 15 - Commercial guide (packaging, licensing, support)

> This is practical product guidance, not legal advice. Have a lawyer review licensing and data-protection terms before you sell.

## 1. What is being offered
An **AI job advisor for SLURM-based HPC sites**: before a job runs it predicts runtime and failure risk, recommends cores / nodes / memory / time limit, submits through SLURM,
compares prediction with reality, estimates energy and carbon, works for **any** application, and shows the whole cluster (SLURM ON/OFF, which nodes are connected) in a modern web UI and in the terminal.

**Value for the customer:** fewer failed and over-requested jobs (time-outs and out-of-memory kills are the usual waste), higher cluster utilisation, fewer helpdesk tickets ("why is my job stuck?" is answered automatically),
and a sustainability report (energy / CO2e per job) that funding bodies increasingly ask for.

## 2. Intellectual property and licence
* The repository is under the **MIT licence** (`LICENSE`): anyone, including you, may use, change and sell it, provided the licence text stays. MIT also means **customers may redistribute it**.
* To sell exclusive value, common models are: (a) **open core** - keep this MIT core, sell the enterprise add-ons (LDAP/SSO login, multi-cluster federation, SLA dashboards) under a commercial licence;
  (b) **support and services** - installation, training, cluster tuning, custom application models, annual support contract; (c) **hosted/managed** - you operate it for the customer.
* Third-party components (Flask, scikit-learn, pandas, numpy, matplotlib, joblib, Open MPI, SLURM) keep their own licences (all permissive or LGPL/GPL for system tools used as separate programs); see `NOTICE`.
* All team members' contribution agreements and the institute's IP policy (C-DAC / training programme) must be checked before commercial use.

## 3. Editions (suggested)
| Edition | Contents | Typical customer |
|---|---|---|
| **Community** (MIT) | everything in this release | students, small labs |
| **Professional** | + installer/upgrade support, quarterly model retraining on the customer's data, e-mail support (next business day) | university departments |
| **Enterprise** | + SSO, audit log, multi-cluster view, SLA, on-site installation, custom applications | national labs, industry |

## 4. Deliverables checklist for a customer hand-over
1. Signed-off **acceptance test**: `make acceptance` (report generated) and `hpcadv doctor --cluster` with exit code 0.
2. **Installation record**: output of `hpcadv versions --cluster`, `deploy/versions.lock`, the final `config/config.toml`.
3. **Training**: 2 hours for administrators (docs/13, 14), 1 hour for users (dashboard + wizard).
4. **Operations**: backup schedule (`deploy/backup.sh`), upgrade procedure, contact for support.
5. **Honest performance statement**: prediction error is measured on the customer's own cluster after the data-collection step; do not promise numbers measured on other hardware.

## 5. Pricing approach (example, adjust to your market)
Price by **cluster size** (nodes) per year for support, plus a one-time installation/training fee. Typical pilot: 1 cluster of 4-16 nodes, 4 weeks (install, collect data, train, review results with the users).

## 6. Risks to manage
Model quality depends on data from the customer's hardware (collect it); changing hardware or software versions requires retraining (`make retrain`); keep software versions identical across nodes (`scripts/sync_versions.sh`);
never present the 1-vCPU reference results as customer results.
