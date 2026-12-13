# 12 - Green computing (energy and carbon footprint)

Method: Green Algorithms (see `NOTICE`). Operational emissions only; **estimates**, not measurements.

    energy [kWh]   = runtime[h] x (cores x TDP_per_core x usage + memory_GB x 0.3725 W) x PUE / 1000
    carbon [gCO2e] = energy x carbon_intensity [g/kWh]

## 1. Configure (`config/config.toml`, section `[green]`)
| Key | Meaning |
|---|---|
| `tdp_per_core_w` | CPU TDP / physical cores. Run `hpcadv green info` to see the CPU model, look up its TDP. 12 = default for unknown CPU |
| `pue` | facility overhead, >= 1 (default 1.67) |
| `carbon_intensity_g_per_kwh` | **placeholder 700: set your location's grid value** (e.g. electricitymaps.com) |
| `cpu_usage` | `full` (cores 100 % busy) or `measured` (TotalCPU from sacct) |
| `[green.partitions.<name>]` | different profile for one SLURM partition |
Invalid values stop the program with a clear error. If your 4 PCs have different CPUs, use the average TDP per core, or one partition per CPU type.

## 2. Use
* `hpcadv app recommend APP k=v --goal greenest [--all]`; matmul: `hpcadv recommend --goal greenest ...`; dashboard goal drop-down.
* Job pages and `Jobs (any app)` show predicted and actual CO2e; timed-out jobs count the full time limit; jobs without a measured runtime (e.g. OOM) are listed in a note, not counted.
* `hpcadv green estimate --runtime 3600 --cores 8 --mem 16`, `hpcadv green jobs`, dashboard **Green** tab (calculator, charts).
* API: `GET /api/v2/green/profile|summary`, `POST /api/v2/green/estimate` {runtime_sec,cores,memory_gb}, `POST /api/v2/green/report` {sacct}.

## 3. Carbon report from SLURM history (per user / day / application)
Needs `sacct`, i.e. `slurmdbd` + MariaDB on the master (`AccountingStorageType=accounting_storage/slurmdbd`, see `05_SLURM_GUIDE.md`, section B; untested in the delivery sandbox).
```bash
make green-report SINCE=2026-10-01      # or: hpcadv green fetch ... && hpcadv green report sacct.csv --csv out.csv
```
or upload the file on the dashboard (**Green > Carbon report**). Failed/timeout/cancelled jobs are included and shown separately.

## 4. Optional: the original Grafana dashboard
It additionally needs PostgreSQL + Grafana + slurmdbd and is GPL-3.0 (install guide in its README; config templates `config.yaml`, `cluster_info.yaml`, `user_list.csv`). It is NOT bundled; this module covers the same estimates natively. Use the same TDP / PUE / carbon-intensity values in both so results agree.

## 5. Limits
TDP is a maximum, not measured power; no embodied carbon, storage or network; memory counted as requested; runtime of advisor jobs is the program's own timer. Use results to compare configurations.
