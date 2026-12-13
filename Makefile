# HPC AI Advisor - convenience targets (Ubuntu 22.04/24.04).  `make help` lists them.
# CLUSTER (1 master + workers): run everything on the MASTER, inside the NFS-shared project directory,
# then `make cluster-check` and `make cluster-pipeline` (see docs/10_CLUSTER_GUIDE.md).
PY      := .venv/bin/python
export PYTHONPATH := src

help:            ## show this help
	@grep -E '^[a-zA-Z_-]+:.*##' Makefile | sed 's/:.*##/\t/'
setup:           ## create venv + install pinned Python deps (system packages: scripts/setup_ubuntu.sh)
	python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -r requirements-dev.txt
build:           ## compile sequential / OpenMP / MPI benchmarks into build/bin
	$(MAKE) -C benchmarks
check:           ## verify the environment (compilers, MPI, SLURM, binaries)
	$(PY) -m hpcadvisor.cli check-env
init-db:         ## create/upgrade the SQLite schema
	$(PY) -m hpcadvisor.cli init-db
dataset-smoke:   ## ~1 minute dataset run (pipeline test)
	$(PY) -m hpcadvisor.cli collect --profile smoke --allow-oversubscribe
dataset-quick:   ## ~8 min benchmark matrix (laptop / 1-4 cores); re-run with --resume FILE if interrupted
	$(PY) -m hpcadvisor.cli collect --profile quick --allow-oversubscribe
dataset-full:    ## synopsis matrix (n up to 10000, 1/2/4/8 workers). Needs >= 8 physical cores and hours
	$(PY) -m hpcadvisor.cli collect --profile full
dataset-slurm:   ## same quick matrix but every run goes through sbatch --wait (needs running SLURM)
	$(PY) -m hpcadvisor.cli collect --profile quick --mode slurm --allow-oversubscribe
dataset:         ## validate + clean raw CSVs, import into the database
	$(PY) -m hpcadvisor.cli build-dataset
train:           ## train runtime + risk models and activate them
	$(PY) -m hpcadvisor.cli train
evaluate:        ## print model metrics
	$(PY) -m hpcadvisor.cli evaluate
report:          ## figures + tables in reports/figures and static/plots
	$(PY) -m hpcadvisor.cli report
retrain:         ## controlled retraining with promotion gate
	$(PY) -m hpcadvisor.cli retrain
run:             ## start the Flask dashboard on http://127.0.0.1:5000
	$(PY) -m hpcadvisor.cli serve
cluster-info:    ## print the SLURM cluster topology the advisor detected (nodes, cores, RAM)
	$(PY) -m hpcadvisor.cli cluster-info
cluster-check:   ## verify shared filesystem + real 1-node and 2-node MPI test jobs on the cluster
	$(PY) -m hpcadvisor.cli check-cluster
cluster-check-quick: ## same without the 2-node launcher tests
	$(PY) -m hpcadvisor.cli check-cluster --quick
cluster-dataset: ## measure the multi-node matrix through sbatch (profile "cluster"; hours on a small cluster)
	$(PY) -m hpcadvisor.cli collect --profile cluster --mode slurm
cluster-dataset-full: ## bigger matrix (n up to 10000)
	$(PY) -m hpcadvisor.cli collect --profile cluster_full --mode slurm
cluster-pipeline: build cluster-check cluster-dataset dataset train evaluate report ## everything for a fresh cluster
	@echo "Cluster pipeline finished: start the dashboard with 'make run' (or 'make run-cluster')"
run-cluster:     ## dashboard reachable from other machines (no login!): prefer 'make run' + SSH tunnel
	$(PY) -m hpcadvisor.cli serve --host 0.0.0.0
# ---- ANY application (docs/11_ANY_APPLICATION_GUIDE.md) ---------------------------------------------------------
examples:        ## build the example applications (stencil, Monte-Carlo, N-body, FFT) into build/examples
	$(MAKE) -C examples/apps

apps-register:   ## register every spec in examples/specs (built-in examples + matmul) in apps/
	$(PY) -m hpcadvisor.cli app add examples/specs/*.json

apps-list:       ## registered applications with model accuracy
	$(PY) -m hpcadvisor.cli app list

apps-profile:    ## profile ONE application: make apps-profile APP=stencil2d  (real runs; stops at the target accuracy)
	$(PY) -m hpcadvisor.cli app profile $(APP)

apps-profile-all: ## profile every registered application one after the other (long on a cluster)
	for a in $$($(PY) -c "from hpcadvisor.generic.appspec import AppRegistry;from hpcadvisor.config import load_config;print(' '.join(AppRegistry(load_config()).names()))"); do $(PY) -m hpcadvisor.cli app profile $$a || true; done

history-report:  ## right-sizing report from SLURM accounting: make history-report SINCE=2025-01-01
	$(PY) -m hpcadvisor.cli history-fetch --since $(or $(SINCE),2025-01-01) --out sacct.csv
	$(PY) -m hpcadvisor.cli history-report sacct.csv

green-info:      ## show the carbon profile ([green] in config.toml) and the detected CPU
	$(PY) -m hpcadvisor.cli green info
green-jobs:      ## carbon footprint of the jobs run through the advisor
	$(PY) -m hpcadvisor.cli green jobs
green-report:    ## carbon report from SLURM accounting (needs slurmdbd): make green-report SINCE=2026-10-01
	$(PY) -m hpcadvisor.cli green fetch --since $(or $(SINCE),2025-01-01) --out sacct.csv
	$(PY) -m hpcadvisor.cli green report sacct.csv --csv carbon_per_user_day.csv

slurm-setup:     ## configure + start a single-node SLURM (needs sudo)
	sudo bash scripts/setup_slurm_single_node.sh
test:            ## full automated test suite
	$(PY) -m pytest -q
test-fast:       ## everything except slow model-training / real-run tests
	$(PY) -m pytest -q -k "not retrain and not end_to_end and not trained"
lint:            ## ruff static checks
	.venv/bin/ruff check src tests
acceptance:      ## acceptance report against the synopsis criteria -> reports/acceptance_report.md
	$(PY) scripts/acceptance_check.py
overhead:        ## latency / size / training-cost measurements -> reports/overhead.json
	$(PY) scripts/measure_overhead.py
backup:          ## copy the SQLite database to database/backups/
	$(PY) -m hpcadvisor.cli backup-db
clean:
	rm -rf build/bin/matmul_* .pytest_cache .ruff_cache
.PHONY: green-info green-jobs green-report cluster-info cluster-check cluster-check-quick cluster-dataset cluster-dataset-full cluster-pipeline run-cluster help setup build check init-db dataset-smoke dataset-quick dataset-full dataset-slurm dataset train evaluate report retrain run slurm-setup test test-fast lint acceptance overhead backup clean
