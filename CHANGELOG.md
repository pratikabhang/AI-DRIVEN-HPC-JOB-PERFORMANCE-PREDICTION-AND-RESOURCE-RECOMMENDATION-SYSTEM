# Changelog

## 1.2.0 - merged release
* Merged the cluster / any-application / green-computing line with the modern interface line: one code base, one test suite.
* **Modern animated dashboard**: sidebar layout, light/dark theme, page / chart animations, live **SLURM ON/OFF** and **nodes connected** chips on every page, dashboard KPIs and charts.
* **Cluster nodes page and API** (`/cluster`, `/api/cluster`, `/api/cluster/summary`, `POST /api/cluster/check`): per-node state, CPU/memory allocation, running jobs, real TCP reachability of every `slurmd`, topology diagram, connectivity test.
* **Job pages show the node(s) the job ran on** (`node_list`, DB migration 002) and the SLURM pending reason; **automatic diagnosis** ("why is my job stuck/failed?") in plain language with the action to take.
* **Downloads**: CSV/JSON/ZIP exports and per-job script/output/report with an allow-list.
* **Terminal tools**: `hpcadv status | doctor [--cluster] | versions [--cluster] | wizard | watch`.
* **Identical software on all nodes**: `scripts/sync_versions.sh`, `run_all.sh` step `versions`, `hpcadv doctor --cluster`, `/versions` page.
* **Deployment**: `deploy/install.sh`, hardened systemd unit, nginx TLS config, backup script, Dockerfile/compose (evaluation).
* Docs 13-15; lint clean; tests: 245 inherited + new tests for every new module.

## 1.1.0
Cluster support (master + workers), any-application advisor, green computing, one-command `run_all.sh`.
