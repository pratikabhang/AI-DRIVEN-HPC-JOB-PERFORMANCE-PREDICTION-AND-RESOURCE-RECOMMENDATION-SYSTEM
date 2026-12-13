"""SQLite store for the generic subsystem (runs, jobs, predictions, models, campaigns)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, app TEXT NOT NULL, spec_version INTEGER DEFAULT 1, ts TEXT NOT NULL,
  origin TEXT NOT NULL CHECK(origin IN ('profile','job','import')), mode TEXT, params TEXT NOT NULL,
  ranks INTEGER NOT NULL CHECK(ranks>=1), threads INTEGER NOT NULL CHECK(threads>=1), nodes INTEGER DEFAULT 1,
  host_cores INTEGER, mem_gb_req REAL, time_limit_sec REAL, runtime_sec REAL, peak_rss_gb REAL,
  status TEXT NOT NULL, exit_code INTEGER, scheduler_job_id TEXT, campaign_id INTEGER, rep INTEGER DEFAULT 0,
  note TEXT);
CREATE INDEX IF NOT EXISTS ix_runs_app ON runs(app);
CREATE TABLE IF NOT EXISTS predictions(
  id INTEGER PRIMARY KEY, app TEXT NOT NULL, ts TEXT NOT NULL, params TEXT NOT NULL, ranks INTEGER, threads INTEGER,
  model_version INTEGER, source TEXT, runtime_pred REAL, runtime_lower REAL, runtime_upper REAL, rss_pred REAL,
  risk REAL, confidence TEXT, detail TEXT);
CREATE TRIGGER IF NOT EXISTS predictions_immutable BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions are immutable'); END;
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY, app TEXT NOT NULL, ts TEXT NOT NULL, params TEXT NOT NULL, ranks INTEGER, threads INTEGER,
  nodes INTEGER, mem_gb REAL, time_limit_sec REAL, mode TEXT, scheduler_job_id TEXT, state TEXT, script_path TEXT,
  output_path TEXT, prediction_id INTEGER REFERENCES predictions(id), run_id INTEGER, actual_runtime REAL,
  actual_rss REAL, status TEXT, error_pct REAL, finished INTEGER DEFAULT 0, message TEXT);
CREATE TABLE IF NOT EXISTS models(
  id INTEGER PRIMARY KEY, app TEXT NOT NULL, version INTEGER NOT NULL, ts TEXT NOT NULL, kind TEXT NOT NULL,
  algo TEXT, n_rows INTEGER, metrics TEXT, path TEXT, status TEXT NOT NULL, note TEXT, UNIQUE(app, kind, version));
CREATE TABLE IF NOT EXISTS campaigns(
  id INTEGER PRIMARY KEY, app TEXT NOT NULL, ts TEXT NOT NULL, state TEXT NOT NULL, mode TEXT, target_mape REAL,
  max_runs INTEGER, done_runs INTEGER DEFAULT 0, cv_mape REAL, message TEXT, log TEXT DEFAULT '', finished TEXT);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA journal_mode=WAL")
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    # ------------------------------------------------------------------ runs
    def add_run(self, app: str, origin: str, params: dict, ranks: int, threads: int, status: str, **kw) -> int:
        cols = {"spec_version": 1, "mode": None, "nodes": 1, "host_cores": None, "mem_gb_req": None,
                "time_limit_sec": None, "runtime_sec": None, "peak_rss_gb": None, "exit_code": None,
                "scheduler_job_id": None, "campaign_id": None, "rep": 0, "note": None}
        cols.update({k: v for k, v in kw.items() if k in cols})
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO runs(app,ts,origin,params,ranks,threads,status," + ",".join(cols) + ") VALUES(?,?,?,?,?,?,?," +
                ",".join("?" * len(cols)) + ")",
                (app, now(), origin, json.dumps(params, sort_keys=True), ranks, threads, status, *cols.values()))
            return cur.lastrowid

    def runs(self, app: str, status: str | None = None, limit: int | None = None) -> list[dict]:
        q, a = "SELECT * FROM runs WHERE app=?", [app]
        if status:
            q += " AND status=?"
            a.append(status)
        q += " ORDER BY id" + (f" DESC LIMIT {int(limit)}" if limit else "")
        with self.conn() as c:
            rows = [dict(r) for r in c.execute(q, a)]
        for r in rows:
            r["params"] = json.loads(r["params"])
        return rows

    def count_runs(self, app: str) -> dict:
        with self.conn() as c:
            rows = c.execute("SELECT status, COUNT(*) n FROM runs WHERE app=? GROUP BY status", (app,)).fetchall()
        d = {r["status"]: r["n"] for r in rows}
        d["total"] = sum(d.values())
        return d

    def delete_runs(self, app: str) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM runs WHERE app=?", (app,))

    # ------------------------------------------------------------------ predictions / jobs
    def add_prediction(self, app: str, params: dict, ranks: int, threads: int, p: dict) -> int:
        with self.conn() as c:
            return c.execute(
                "INSERT INTO predictions(app,ts,params,ranks,threads,model_version,source,runtime_pred,runtime_lower,"
                "runtime_upper,rss_pred,risk,confidence,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (app, now(), json.dumps(params, sort_keys=True), ranks, threads, p.get("model_version"), p.get("source"),
                 p.get("runtime"), p.get("lower"), p.get("upper"), p.get("rss_gb"), p.get("risk"),
                 p.get("confidence"), json.dumps(p.get("warnings", [])))).lastrowid

    def get_prediction(self, pid: int) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM predictions WHERE id=?", (pid,)).fetchone()
        return dict(r) if r else None

    def add_job(self, app: str, params: dict, **kw) -> int:
        cols = ("ranks", "threads", "nodes", "mem_gb", "time_limit_sec", "mode", "scheduler_job_id", "state",
                "script_path", "output_path", "prediction_id")
        with self.conn() as c:
            return c.execute("INSERT INTO jobs(app,ts,params," + ",".join(cols) + ") VALUES(?,?,?," +
                             ",".join("?" * len(cols)) + ")",
                             (app, now(), json.dumps(params, sort_keys=True), *[kw.get(k) for k in cols])).lastrowid

    def update_job(self, job_id: int, **kw) -> None:
        allowed = {"scheduler_job_id", "state", "run_id", "actual_runtime", "actual_rss", "status", "error_pct",
                   "finished", "message", "output_path"}
        kw = {k: v for k, v in kw.items() if k in allowed}
        if kw:
            with self.conn() as c:
                c.execute("UPDATE jobs SET " + ",".join(f"{k}=?" for k in kw) + " WHERE id=?", (*kw.values(), job_id))

    def get_job(self, job_id: int) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["params"] = json.loads(d["params"])
        return d

    def jobs(self, app: str | None = None, limit: int = 50) -> list[dict]:
        q, a = "SELECT j.*, p.runtime_pred, p.runtime_lower, p.runtime_upper, p.confidence FROM jobs j " \
               "LEFT JOIN predictions p ON p.id=j.prediction_id", []
        if app:
            q += " WHERE j.app=?"
            a.append(app)
        q += f" ORDER BY j.id DESC LIMIT {int(limit)}"
        with self.conn() as c:
            rows = [dict(r) for r in c.execute(q, a)]
        for r in rows:
            r["params"] = json.loads(r["params"])
        return rows

    # ------------------------------------------------------------------ models
    def add_model(self, app: str, kind: str, algo: str, n_rows: int, metrics: dict, path: str, status: str,
                  note: str = "") -> int:
        with self.conn() as c:
            v = (c.execute("SELECT COALESCE(MAX(version),0) FROM models WHERE app=? AND kind=?", (app, kind)).fetchone()[0]) + 1
            if status == "active":
                c.execute("UPDATE models SET status='retired' WHERE app=? AND kind=? AND status='active'", (app, kind))
            c.execute("INSERT INTO models(app,version,ts,kind,algo,n_rows,metrics,path,status,note) VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (app, v, now(), kind, algo, n_rows, json.dumps(metrics), path, status, note))
            return v

    def models(self, app: str) -> list[dict]:
        with self.conn() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM models WHERE app=? ORDER BY id DESC", (app,))]
        for r in rows:
            r["metrics"] = json.loads(r["metrics"] or "{}")
        return rows

    def active_model(self, app: str, kind: str = "runtime") -> dict | None:
        return next((m for m in self.models(app) if m["kind"] == kind and m["status"] == "active"), None)

    # ------------------------------------------------------------------ campaigns
    def new_campaign(self, app: str, mode: str, target: float, max_runs: int) -> int:
        with self.conn() as c:
            return c.execute("INSERT INTO campaigns(app,ts,state,mode,target_mape,max_runs) VALUES(?,?,?,?,?,?)",
                             (app, now(), "running", mode, target, max_runs)).lastrowid

    def update_campaign(self, cid: int, message: str | None = None, **kw) -> None:
        allowed = {"state", "done_runs", "cv_mape", "finished"}
        kw = {k: v for k, v in kw.items() if k in allowed}
        with self.conn() as c:
            if message:
                c.execute("UPDATE campaigns SET log = substr(log || ? || char(10), -6000), message=? WHERE id=?",
                          (f"[{now()}] {message}", message, cid))
            if kw:
                c.execute("UPDATE campaigns SET " + ",".join(f"{k}=?" for k in kw) + " WHERE id=?", (*kw.values(), cid))

    def campaign(self, cid: int) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM campaigns WHERE id=?", (cid,)).fetchone()
        return dict(r) if r else None

    def last_campaign(self, app: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM campaigns WHERE app=? ORDER BY id DESC LIMIT 1", (app,)).fetchone()
        return dict(r) if r else None
