# 14 - Deployment and production operation

## 1. Deployment models
| Model | When | How |
|---|---|---|
| **Cluster (recommended)** | real SLURM cluster: 1 master + N workers | `./run_all.sh --subnet ... --workers "..."` (docs/13) then `sudo bash deploy/install.sh` on the master for a permanent service |
| **Single server** | one multi-core machine, no SLURM | `./run_all.sh --local`, scheduler mode `local` |
| **Container (evaluation / demo)** | try the dashboard without installing | `docker compose -f deploy/docker-compose.yml up -d` (mode `local`; SLURM and MPI nodes are not part of the container) |

## 2. Production install on the master (`deploy/install.sh`)
`sudo bash deploy/install.sh` creates the service user `hpcadv`, copies the application to `/opt/hpc-ai-advisor`, builds a virtual environment with the **pinned**
`requirements.txt`, compiles the benchmarks, creates the database, writes `/etc/hpc-ai-advisor/env` (random `HPCADV_SECRET_KEY`, `HPCADV_SCHEDULER=slurm`) and installs the
hardened systemd unit `hpc-advisor.service` (NoNewPrivileges, PrivateTmp, ProtectSystem, write access only to jobs/logs/database/artifacts/data).

Publish it with TLS: copy `deploy/nginx-hpc-advisor.conf`, set your host name, run `certbot --nginx`. The dashboard itself listens on `127.0.0.1:5000` only.

## 3. Operation checklist
| Task | Command |
|---|---|
| Health of everything | `hpcadv doctor --cluster` (exit code 1 on a failed check - usable from a monitoring system) |
| Cluster state | `hpcadv status`, dashboard *Cluster nodes*, `GET /api/cluster/summary` |
| Identical software on all nodes | `bash scripts/sync_versions.sh [--check-only]` |
| Backup | `deploy/backup.sh /backup` from cron (`0 2 * * *`), keeps 30 days |
| Retrain after new data | `make retrain` (gated: a new model is accepted only if it is not worse) |
| Upgrade | unzip the new release, `sudo bash deploy/install.sh` again (database and models are kept, schema migrations run automatically) |
| Logs | `journalctl -u hpc-advisor`, `logs/`, `/var/log/slurm/` |

## 4. Security
* Per-process random secret key unless `HPCADV_SECRET_KEY` is set; CSRF protection on all form posts; strict Content-Security-Policy (no inline scripts or styles).
* No shell is used for scheduler calls: only the allow-listed commands `sbatch squeue sacct scancel scontrol sinfo srun` with validated arguments and time-outs.
* User input is validated server-side (ranges, types, node counts) before anything is generated; job scripts come from a fixed template.
* Expose the dashboard only inside the institute network or behind nginx with TLS; add authentication at nginx (`auth_basic` / SSO) if users must be distinguished.
* The NFS export should be limited to the cluster subnet; the munge key must be identical on all nodes and readable by `munge` only.

## 5. Sizing
The application needs ~200 MB RAM and one core on the master; a prediction takes ~35 ms, a recommendation ~75 ms (measured). The database is SQLite (single file, WAL): comfortable for hundreds of thousands of jobs; use the backup script before upgrades.

## 6. Limits that are stated openly
Measurements shipped in `legacy_1vcpu_results/` come from a 1-vCPU build machine; the models trained on them are reference models. For decisions on your cluster run the pipeline on it
(`run_all.sh` does it) so the models learn your hardware, including the network cost between nodes. Container mode cannot reach SLURM. CUDA support is code-complete but was never compiled here.
