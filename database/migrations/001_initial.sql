-- HPC AI Advisor schema v1 (SQLite). Applied by hpcadvisor.database (controlled schema_version).
CREATE TABLE IF NOT EXISTS schema_version (
  version    INTEGER PRIMARY KEY,
  name       TEXT NOT NULL,
  applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);

CREATE TABLE workloads (                       -- one row per distinct submitted/benchmarked configuration
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  application    TEXT    NOT NULL CHECK (application IN ('matmul_seq','matmul_omp','matmul_mpi','matmul_cuda')),
  input_size     INTEGER NOT NULL CHECK (input_size > 0),
  cpu_cores      INTEGER NOT NULL CHECK (cpu_cores > 0),
  threads        INTEGER NOT NULL CHECK (threads > 0),
  mpi_processes  INTEGER NOT NULL CHECK (mpi_processes > 0),
  memory_gb      REAL    NOT NULL CHECK (memory_gb > 0),
  gpu            INTEGER NOT NULL DEFAULT 0 CHECK (gpu IN (0,1)),
  time_limit_sec REAL    CHECK (time_limit_sec IS NULL OR time_limit_sec > 0),
  created_at     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX idx_workloads_app_size ON workloads(application, input_size);

CREATE TABLE model_versions (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  kind          TEXT NOT NULL CHECK (kind IN ('runtime','risk')),
  version       TEXT NOT NULL,
  algorithm     TEXT NOT NULL,
  trained_at    TEXT NOT NULL,
  n_records     INTEGER NOT NULL CHECK (n_records >= 0),
  data_hash     TEXT,
  metrics_json  TEXT NOT NULL DEFAULT '{}',
  artifact_path TEXT,
  status        TEXT NOT NULL CHECK (status IN ('active','archived','rejected','failed')),
  notes         TEXT,
  UNIQUE (kind, version)
);

CREATE TABLE evaluations (
  id               INTEGER PRIMARY KEY AUTOINCREMENT,
  model_version_id INTEGER NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
  split            TEXT NOT NULL,
  metric           TEXT NOT NULL,
  value            REAL,
  created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX idx_eval_model ON evaluations(model_version_id);

CREATE TABLE predictions (                     -- IMMUTABLE: never overwritten when a new model is trained
  id                    INTEGER PRIMARY KEY AUTOINCREMENT,
  workload_id           INTEGER NOT NULL REFERENCES workloads(id),
  runtime_model_version TEXT,
  risk_model_version    TEXT,
  source                TEXT NOT NULL CHECK (source IN ('trained_model','baseline','fallback')),
  predicted_runtime_sec REAL NOT NULL CHECK (predicted_runtime_sec >= 0),
  runtime_upper_sec     REAL,
  risk_prob             REAL CHECK (risk_prob IS NULL OR (risk_prob >= 0 AND risk_prob <= 1)),
  risk_level            TEXT CHECK (risk_level IN ('LOW','MEDIUM','HIGH')),
  risk_source           TEXT CHECK (risk_source IN ('trained_model','heuristic')),
  warnings_json         TEXT NOT NULL DEFAULT '[]',
  created_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX idx_pred_workload ON predictions(workload_id);
CREATE TRIGGER predictions_no_update BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions are immutable'); END;
CREATE TRIGGER predictions_no_delete BEFORE DELETE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions are immutable'); END;

CREATE TABLE recommendations (
  id                   INTEGER PRIMARY KEY AUTOINCREMENT,
  prediction_id        INTEGER REFERENCES predictions(id),
  application          TEXT,
  valid                INTEGER NOT NULL CHECK (valid IN (0,1)),
  cores                INTEGER,
  threads              INTEGER,
  mpi_processes        INTEGER,
  memory_gb            REAL,
  time_limit_sec       REAL,
  expected_runtime_sec REAL,
  expected_risk        REAL,
  goal                 TEXT NOT NULL,
  explanation_json     TEXT NOT NULL,
  created_at           TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX idx_rec_pred ON recommendations(prediction_id);

CREATE TABLE job_submissions (
  id                INTEGER PRIMARY KEY AUTOINCREMENT,
  workload_id       INTEGER NOT NULL REFERENCES workloads(id),
  prediction_id     INTEGER REFERENCES predictions(id),
  recommendation_id INTEGER REFERENCES recommendations(id),
  execution_mode    TEXT NOT NULL CHECK (execution_mode IN ('slurm','local','mock')),
  scheduler_job_id  TEXT,
  script_path       TEXT,
  script_text       TEXT,
  output_path       TEXT,
  state             TEXT NOT NULL,
  error_message     TEXT,
  submitted_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  finished_at       TEXT,
  last_checked_at   TEXT
);
CREATE INDEX idx_jobs_state ON job_submissions(state);
CREATE INDEX idx_jobs_workload ON job_submissions(workload_id);

CREATE TABLE results (                         -- actual measurements for a submitted job
  id                  INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id              INTEGER NOT NULL UNIQUE REFERENCES job_submissions(id) ON DELETE CASCADE,
  state               TEXT NOT NULL,
  status              TEXT NOT NULL,
  elapsed_sec         REAL,
  cpu_time_sec        REAL,
  max_rss_gb          REAL,
  exit_code           TEXT,
  actual_runtime_sec  REAL,
  abs_error_sec       REAL,
  pct_error           REAL,
  measurement_source  TEXT NOT NULL,
  collected_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);

CREATE TABLE benchmark_runs (                  -- controlled benchmark experiments (dataset rows)
  id                 INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id             TEXT NOT NULL UNIQUE,
  workload_id        INTEGER NOT NULL REFERENCES workloads(id),
  data_origin        TEXT NOT NULL CHECK (data_origin IN ('measured','synthetic_sample')),
  execution_mode     TEXT NOT NULL,
  profile            TEXT,
  repetition         INTEGER,
  runtime_sec        REAL,
  elapsed_sec        REAL,
  status             TEXT NOT NULL,
  exit_code          TEXT,
  max_rss_gb         REAL,
  cpu_time_sec       REAL,
  cpu_utilization    REAL,
  memory_enforcement TEXT,
  oversubscribed     INTEGER NOT NULL DEFAULT 0,
  created_at         TEXT NOT NULL
);
CREATE INDEX idx_runs_workload ON benchmark_runs(workload_id);
CREATE INDEX idx_runs_status ON benchmark_runs(status);
