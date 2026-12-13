# 06 - REST API (JSON only, `Content-Type: application/json`)
Start: `make run` then use `http://127.0.0.1:5000`. Errors: `400 {"error": "validation failed", "details": [...]}`, `404`, `409` (scheduler disabled), `503` (SLURM missing).

| Method & path | Purpose | Body / output |
|---|---|---|
| GET `/api/health` | liveness, scheduler mode, active model versions, cluster topology (`nodes`, `cores_per_node`, `node_memory_gb`) | - |
| POST `/api/predict` | runtime + risk | `{"application":"matmul_omp","input_size":1024,"cpu_cores":2,"memory_gb":1,"time_limit_sec":60?}` -> `runtime_sec, runtime_upper_sec, source (trained_model/baseline/fallback), risk_prob, risk_level, risk_source, warnings, prediction_id` |
| POST `/api/recommend` | best configuration + all candidates + script | (each candidate also returns `nodes` and `mem_per_node_gb`) `{"application":"matmul_mpi","input_size":4000,"deadline_sec":?,"goal":"balanced|fastest|cheapest","search_implementations":false}` |
| POST `/api/submit` | store prediction, generate script, submit (mode from config) | same fields as predict (+ `recommendation_id`) -> `201 {"job_id", "mode", "script_path", "prediction"}` |
| GET `/api/jobs`, `/api/jobs/<id>` | list / details incl. predicted-vs-actual `comparison` | - |
| POST `/api/jobs/<id>/refresh`, `/cancel` | poll scheduler and finalise / cancel | `{}` |
| GET `/api/history?limit&status&application` | benchmark history | - |
| GET `/api/metrics` | model registry, active model metadata, comparisons | - |
| POST `/api/retrain` | gated retraining | `{"force": false}` |
| GET `/report/<id>` | HTML per-job report | - |

```bash
curl -s localhost:5000/api/predict -H 'Content-Type: application/json' \
  -d '{"application":"matmul_omp","input_size":1024,"cpu_cores":1,"memory_gb":1}'
curl -s localhost:5000/api/recommend -H 'Content-Type: application/json' -d '{"application":"matmul_mpi","input_size":4000}'
```
CSRF: HTML forms carry a session token; `/api/*` accepts only JSON, which browsers cannot send cross-site without a CORS pre-flight (never enabled).


## Green computing (v1.1)
`GET /api/v2/green/profile`, `GET /api/v2/green/summary`, `POST /api/v2/green/estimate` (JSON `runtime_sec`, `cores`, `memory_gb`), `POST /api/v2/green/report` (JSON `sacct`). Predict responses now contain `carbon_g`, `energy_kwh` per candidate and a `green` summary; goal `greenest` is accepted. See `12_GREEN_COMPUTING.md`.
