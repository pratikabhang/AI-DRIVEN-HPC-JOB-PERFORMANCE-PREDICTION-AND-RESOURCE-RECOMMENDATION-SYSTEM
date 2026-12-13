"""SQLite persistence: schema migrations, parameterised queries, transactions, backup."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "database" / "migrations"
JOB_UPDATABLE = {"scheduler_job_id", "script_path", "script_text", "output_path", "state", "error_message",
                 "finished_at", "last_checked_at", "node_list", "pending_reason"}


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DatabaseError(RuntimeError):
    pass


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    # ---- connection / transaction -------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(str(exc)) from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def query(self, sql: str, params: tuple | dict = ()) -> list[dict]:
        with self.tx() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    # ---- migrations -----------------------------------------------------------------
    def schema_version(self) -> int:
        with self.tx() as c:
            ok = c.execute("SELECT name FROM sqlite_master WHERE name='schema_version'").fetchone()
            if not ok:
                return 0
            return c.execute("SELECT COALESCE(MAX(version),0) FROM schema_version").fetchone()[0]

    def init(self) -> int:
        """Apply all pending migrations in order. Idempotent. Returns the schema version."""
        current = self.schema_version()
        for f in sorted(MIGRATIONS_DIR.glob("[0-9][0-9][0-9]_*.sql")):
            ver = int(f.name[:3])
            if ver <= current:
                continue
            conn = self._connect()
            try:
                conn.executescript("BEGIN;\n" + f.read_text() + "\nCOMMIT;")
                conn.execute("INSERT INTO schema_version(version,name) VALUES (?,?)", (ver, f.name))
                conn.commit()
            except sqlite3.Error as exc:
                conn.rollback()
                raise DatabaseError(f"migration {f.name} failed: {exc}") from exc
            finally:
                conn.close()
        return self.schema_version()

    def integrity_check(self) -> str:
        with self.tx() as c:
            return c.execute("PRAGMA integrity_check").fetchone()[0]

    def backup(self, dest: str | Path) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = self._connect()
        try:
            dst = sqlite3.connect(dest)
            with dst:
                src.backup(dst)
            dst.close()
        finally:
            src.close()
        return dest

    # ---- workloads / predictions / recommendations ----------------------------------
    @staticmethod
    def _workload(c: sqlite3.Connection, w: dict) -> int:
        cur = c.execute(
            "INSERT INTO workloads(application,input_size,cpu_cores,threads,mpi_processes,memory_gb,gpu,"
            "time_limit_sec) VALUES (?,?,?,?,?,?,?,?)",
            (w["application"], int(w["input_size"]), int(w["cpu_cores"]), int(w["threads"]),
             int(w["mpi_processes"]), float(w["memory_gb"]), int(w.get("gpu") or 0), w.get("time_limit_sec")))
        return cur.lastrowid

    def add_workload(self, w: dict) -> int:
        with self.tx() as c:
            return self._workload(c, w)

    def add_prediction(self, workload_id: int, p: dict) -> int:
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO predictions(workload_id,runtime_model_version,risk_model_version,source,"
                "predicted_runtime_sec,runtime_upper_sec,risk_prob,risk_level,risk_source,warnings_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (workload_id, p.get("runtime_model_version"), p.get("risk_model_version"), p["source"],
                 p["runtime_sec"], p.get("runtime_upper_sec"), p.get("risk_prob"), p.get("risk_level"),
                 p.get("risk_source"), json.dumps(p.get("warnings", []))))
            return cur.lastrowid

    def add_recommendation(self, prediction_id: int | None, rec: dict) -> int:
        best = rec.get("best") or {}
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO recommendations(prediction_id,application,valid,cores,threads,mpi_processes,"
                "memory_gb,time_limit_sec,expected_runtime_sec,expected_risk,goal,explanation_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (prediction_id, best.get("application"), int(bool(rec.get("valid"))), best.get("cores"),
                 best.get("threads"), best.get("mpi_processes"), best.get("memory_gb"),
                 best.get("time_limit_sec"), best.get("runtime_sec"), best.get("risk_prob"),
                 rec.get("goal", "balanced"), json.dumps(rec, default=str)))
            return cur.lastrowid

    # ---- jobs / results ---------------------------------------------------------------
    def create_job(self, workload_id: int, prediction_id: int | None, recommendation_id: int | None,
                   mode: str, script_text: str, script_path: str | None) -> int:
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO job_submissions(workload_id,prediction_id,recommendation_id,execution_mode,"
                "script_text,script_path,state) VALUES (?,?,?,?,?,?,?)",
                (workload_id, prediction_id, recommendation_id, mode, script_text, script_path, "CREATED"))
            return cur.lastrowid

    def update_job(self, job_id: int, **fields) -> None:
        bad = set(fields) - JOB_UPDATABLE
        if bad:
            raise DatabaseError(f"cannot update fields: {sorted(bad)}")
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.tx() as c:
            c.execute(f"UPDATE job_submissions SET {sets} WHERE id = ?", (*fields.values(), job_id))

    def get_job(self, job_id: int) -> dict | None:
        rows = self.query(
            "SELECT j.*, w.application, w.input_size, w.cpu_cores, w.threads, w.mpi_processes, w.memory_gb,"
            " w.gpu, w.time_limit_sec FROM job_submissions j JOIN workloads w ON w.id=j.workload_id"
            " WHERE j.id = ?", (job_id,))
        return rows[0] if rows else None

    def list_jobs(self, limit: int = 100) -> list[dict]:
        return self.query(
            "SELECT j.id, j.state, j.execution_mode, j.scheduler_job_id, j.submitted_at, j.finished_at, j.node_list,"
            " w.application, w.input_size, w.cpu_cores, w.memory_gb, p.predicted_runtime_sec, p.source,"
            " r.actual_runtime_sec, r.pct_error FROM job_submissions j"
            " JOIN workloads w ON w.id=j.workload_id"
            " LEFT JOIN predictions p ON p.id=j.prediction_id LEFT JOIN results r ON r.job_id=j.id"
            " ORDER BY j.id DESC LIMIT ?", (int(limit),))

    def save_result(self, job_id: int, r: dict) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO results(job_id,state,status,elapsed_sec,cpu_time_sec,max_rss_gb,exit_code,"
                "actual_runtime_sec,abs_error_sec,pct_error,measurement_source) VALUES (?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(job_id) DO UPDATE SET state=excluded.state, status=excluded.status,"
                " elapsed_sec=excluded.elapsed_sec, cpu_time_sec=excluded.cpu_time_sec,"
                " max_rss_gb=excluded.max_rss_gb, exit_code=excluded.exit_code,"
                " actual_runtime_sec=excluded.actual_runtime_sec, abs_error_sec=excluded.abs_error_sec,"
                " pct_error=excluded.pct_error, measurement_source=excluded.measurement_source,"
                " collected_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')",
                (job_id, r["state"], r["status"], r.get("elapsed_sec"), r.get("cpu_time_sec"),
                 r.get("max_rss_gb"), r.get("exit_code"), r.get("actual_runtime_sec"),
                 r.get("abs_error_sec"), r.get("pct_error"), r["measurement_source"]))

    def get_prediction(self, prediction_id: int) -> dict | None:
        rows = self.query("SELECT * FROM predictions WHERE id=?", (prediction_id,))
        return rows[0] if rows else None

    def get_result(self, job_id: int) -> dict | None:
        rows = self.query("SELECT * FROM results WHERE job_id=?", (job_id,))
        return rows[0] if rows else None

    def get_recommendation(self, rec_id: int) -> dict | None:
        rows = self.query("SELECT * FROM recommendations WHERE id=?", (rec_id,))
        return rows[0] if rows else None

    def comparison_rows(self) -> list[dict]:
        return self.query(
            "SELECT j.id AS job_id, w.application, w.input_size, w.cpu_cores, p.source,"
            " p.runtime_model_version, p.predicted_runtime_sec, r.actual_runtime_sec, r.abs_error_sec,"
            " r.pct_error, r.status FROM job_submissions j JOIN workloads w ON w.id=j.workload_id"
            " JOIN predictions p ON p.id=j.prediction_id JOIN results r ON r.job_id=j.id ORDER BY j.id")

    # ---- benchmark history -------------------------------------------------------------
    def import_runs(self, df: pd.DataFrame) -> int:
        """Idempotently import dataset rows (by run_id) into benchmark_runs. Returns rows inserted."""
        n = 0
        with self.tx() as c:
            known = {r[0] for r in c.execute("SELECT run_id FROM benchmark_runs")}
            for r in df.itertuples(index=False):
                if r.run_id in known or bool(getattr(r, "is_warmup", 0)):
                    continue
                wid = self._workload(c, {
                    "application": r.application, "input_size": r.input_size, "cpu_cores": r.cpu_cores,
                    "threads": r.threads, "mpi_processes": r.mpi_processes, "memory_gb": r.memory_gb,
                    "gpu": r.gpu, "time_limit_sec": None if pd.isna(r.time_limit_sec) else r.time_limit_sec})
                nz = lambda v: None if pd.isna(v) else float(v)  # noqa: E731
                c.execute(
                    "INSERT INTO benchmark_runs(run_id,workload_id,data_origin,execution_mode,profile,"
                    "repetition,runtime_sec,elapsed_sec,status,exit_code,max_rss_gb,cpu_time_sec,"
                    "cpu_utilization,memory_enforcement,oversubscribed,created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (r.run_id, wid, r.data_origin, r.execution_mode, r.profile, int(r.repetition),
                     nz(r.runtime_sec), nz(r.elapsed_sec), r.status, str(r.exit_code), nz(r.max_rss_gb),
                     nz(r.cpu_time_sec), nz(r.cpu_utilization), r.memory_enforcement,
                     int(r.oversubscribed), str(r.timestamp)))
                n += 1
        return n

    def history(self, limit: int = 500, status: str | None = None, application: str | None = None) -> list[dict]:
        sql = ("SELECT b.run_id, b.data_origin, b.execution_mode, b.repetition, w.application, w.input_size,"
               " w.cpu_cores, w.threads, w.mpi_processes, w.memory_gb, b.runtime_sec, b.status, b.max_rss_gb,"
               " b.oversubscribed, b.created_at FROM benchmark_runs b JOIN workloads w ON w.id=b.workload_id")
        cond, params = [], []
        if status:
            cond.append("b.status = ?"); params.append(status)
        if application:
            cond.append("w.application = ?"); params.append(application)
        if cond:
            sql += " WHERE " + " AND ".join(cond)
        sql += " ORDER BY b.id DESC LIMIT ?"
        return self.query(sql, (*params, int(limit)))

    # ---- model registry ---------------------------------------------------------------
    def register_model(self, kind: str, version: str, algorithm: str, n_records: int, data_hash: str,
                       metrics: dict, artifact_path: str, status: str = "archived", notes: str = "") -> int:
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO model_versions(kind,version,algorithm,trained_at,n_records,data_hash,metrics_json,"
                "artifact_path,status,notes) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (kind, version, algorithm, now_iso(), n_records, data_hash,
                 json.dumps(metrics, default=str), artifact_path, status, notes))
            mid = cur.lastrowid
            for split, vals in metrics.items():
                if isinstance(vals, dict):
                    for k, v in vals.items():
                        if isinstance(v, (int, float)):
                            c.execute("INSERT INTO evaluations(model_version_id,split,metric,value) "
                                      "VALUES (?,?,?,?)", (mid, split, k, float(v)))
            if status == "active":
                c.execute("UPDATE model_versions SET status='archived' WHERE kind=? AND status='active' AND id<>?",
                          (kind, mid))
            return mid

    def set_model_status(self, kind: str, version: str, status: str) -> None:
        with self.tx() as c:
            if status == "active":
                c.execute("UPDATE model_versions SET status='archived' WHERE kind=? AND status='active'", (kind,))
            c.execute("UPDATE model_versions SET status=? WHERE kind=? AND version=?", (status, kind, version))

    def list_models(self) -> list[dict]:
        rows = self.query("SELECT * FROM model_versions ORDER BY id DESC")
        for r in rows:
            r["metrics"] = json.loads(r.pop("metrics_json") or "{}")
        return rows
