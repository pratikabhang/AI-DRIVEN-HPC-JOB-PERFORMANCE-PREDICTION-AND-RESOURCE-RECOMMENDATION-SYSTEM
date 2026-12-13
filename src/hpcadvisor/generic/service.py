"""Orchestration for the generic subsystem: registry, profiling campaigns, training, advice, job submission,
result tracking (prediction vs actual) and gated retraining. Used by the CLI, the dashboard and the tests."""
from __future__ import annotations

import os
import threading

from ..config import Config, Hardware
from ..green.jobs import job_green, summarize
from ..scheduler import SlurmScheduler
from ..slurm import SlurmError
from ..validation import ValidationError
from .advisor import GenericAdvisor
from .appspec import AppRegistry, AppSpec
from .doe import run_campaign
from .executor import LocalExecutor, RunResult, SlurmExecutor, outcome_to_result
from .modeling import AppModel, ModelError, train_app
from .scriptgen import GenericJob, render_generic_script
from .store import Store

TERMINAL = ("COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE")


class GenericService:
    def __init__(self, cfg: Config, hw: Hardware, executor=None, scheduler=None, sync: bool = False):
        self.cfg, self.hw, self.sync = cfg, hw, sync
        self.registry = AppRegistry(cfg)
        self.store = Store(cfg.path("generic_db"))
        self.advisor = GenericAdvisor(cfg, hw)
        self.green = self.advisor.green
        mode = cfg["scheduler"]["mode"]
        self.mode = mode
        self.executor = executor or (SlurmExecutor(cfg, hw) if mode == "slurm" else LocalExecutor(cfg, hw))
        self.scheduler = scheduler or (SlurmScheduler(cfg) if mode == "slurm" else None)
        self._threads: dict[str, threading.Thread] = {}
        self._stop: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ registry
    def register(self, data: dict, from_web: bool = False) -> AppSpec:
        if from_web and not self.cfg["generic"].get("allow_web_registration", False):
            raise ValidationError(["registering applications from the web UI is disabled "
                                   "([generic].allow_web_registration = false); use `hpcadv app add FILE.json`"])
        spec = AppSpec.from_dict(data, self.cfg)
        self.registry.save(spec)
        return spec

    def spec(self, name: str) -> AppSpec:
        return self.registry.get(name)

    def model(self, name: str) -> AppModel | None:
        return AppModel.load(self.store, self.spec(name))

    def overview(self, name: str) -> dict:
        spec = self.spec(name)
        m = self.store.active_model(name, "runtime")
        return {"spec": spec, "counts": self.store.count_runs(name), "model": m, "campaign": self.store.last_campaign(name),
                "running": self.campaign_running(name)}

    # ------------------------------------------------------------------ profiling / training
    def campaign_running(self, name: str) -> bool:
        t = self._threads.get(name)
        return bool(t and t.is_alive())

    def profile(self, name: str, **kw) -> int:
        spec = self.spec(name)
        with self._lock:
            if self.campaign_running(name):
                raise ValidationError([f"a profiling campaign for '{name}' is already running"])
            g = self.cfg["generic"]
            cid = self.store.new_campaign(name, getattr(self.executor, "mode", self.mode),
                                          float(kw.get("target_mape") or g["target_mape"]), int(kw.get("max_runs") or g["profile_max_runs"]))
            ev = threading.Event()
            self._stop[name] = ev

            def work():
                try:
                    res = run_campaign(spec, self.store, self.cfg, self.hw, self.executor, cid, should_stop=ev.is_set, **kw)
                    msg = (f"finished: {res.stop_reason}; {res.runs} runs ({res.failures} failed) in {res.minutes:.1f} min; "
                           + (f"cv MAPE {res.cv_mape:.1f}%" if res.cv_mape is not None else "no model yet"))
                    self.store.update_campaign(cid, msg, state="done" if res.successes else "failed", finished="yes")
                except Exception as exc:                          # keep the dashboard alive, report the reason
                    self.store.update_campaign(cid, f"campaign aborted: {type(exc).__name__}: {str(exc)[:200]}",
                                               state="failed", finished="yes")
            t = threading.Thread(target=work, daemon=True, name=f"campaign-{name}")
            self._threads[name] = t
            t.start()
        if self.sync:
            t.join()
        return cid

    def stop_profile(self, name: str) -> None:
        if name in self._stop:
            self._stop[name].set()

    def train(self, name: str, promote: str = "auto") -> dict:
        return train_app(self.spec(name), self.store, self.cfg, self.hw, promote)

    # ------------------------------------------------------------------ advice
    def advise(self, name: str, values: dict, goal: str = "balanced", deadline_sec: float | None = None,
               risk_threshold: float | None = None) -> dict:
        spec = self.spec(name)
        model = AppModel.load(self.store, spec)
        if model is None:
            raise ModelError(f"no trained model for '{name}'. Profile the application first "
                             f"(dashboard: Applications -> {name} -> Profile, or `hpcadv app profile {name}`).")
        return self.advisor.recommend(spec, model, values, goal, deadline_sec, risk_threshold)

    def predict_one(self, name: str, values: dict, ranks: int, threads: int) -> dict:
        spec = self.spec(name)
        model = AppModel.load(self.store, spec)
        if model is None:
            raise ModelError(f"no trained model for '{name}'")
        return self.advisor.evaluate(spec, model, spec.validate_values(values), ranks, threads)

    # ------------------------------------------------------------------ carbon footprint
    def job_green(self, job: dict, pred: dict | None = None) -> dict:
        return job_green(job, pred, self.green)

    def green_summary(self, limit: int = 5000) -> dict:
        return summarize(self.store.jobs(None, limit), self.green)

    # ------------------------------------------------------------------ jobs
    def submit(self, name: str, values: dict, ranks: int, threads: int, mem_per_node_gb: float | None = None,
               time_limit_sec: float | None = None) -> dict:
        """Run a real job with a chosen configuration; the prediction is stored BEFORE the run (immutable)."""
        spec = self.spec(name)
        values = spec.validate_values(values)
        model = AppModel.load(self.store, spec)
        ev = self.advisor.evaluate(spec, model, values, ranks, threads) if model else None
        if ev and not ev["memory_fits"]:
            raise ValidationError(["the predicted memory does not fit one node"])
        if ranks * threads > self.hw.max_cores and not self.hw.allow_oversubscribe:
            raise ValidationError([f"{ranks * threads} cores requested, {self.hw.max_cores} are allocatable"])
        mem = mem_per_node_gb or (ev["mem_per_node_gb"] if ev else max(1.0, self.hw.max_node_memory_gb * 0.25))
        wall = time_limit_sec or (ev["wall_sec"] if ev else 3600.0)
        pid = self.store.add_prediction(name, values, ranks, threads, ev or {"source": "none"}) if ev else None
        mpi = spec.parallelism in ("mpi", "hybrid")
        nodes = self.hw.nodes_for("matmul_mpi", ranks * threads) if mpi else 1
        job = GenericJob(ranks, threads, nodes, mem, wall,
                         max(1, self.hw.cores_per_node // max(1, threads)) if nodes > 1 else 0)
        script = render_generic_script(spec, values, job, self.cfg)
        d = self.cfg.path("jobs_dir")
        d.mkdir(parents=True, exist_ok=True)
        jid = self.store.add_job(name, values, ranks=ranks, threads=threads, nodes=nodes, mem_gb=mem, time_limit_sec=wall,
                                 mode=self.mode, state="PENDING", prediction_id=pid)
        path = d / f"{name}_job{jid}.sh"
        path.write_text(script)
        os.chmod(path, 0o750)
        with self.store.conn() as c:
            c.execute("UPDATE jobs SET script_path=? WHERE id=?", (str(path), jid))
        if self.mode == "slurm":
            try:
                sid = self.scheduler.submit(path)
            except SlurmError as exc:
                self.store.update_job(jid, state="SUBMIT_FAILED", message=str(exc)[:200], finished=1, status="FAILED")
                raise
            self.store.update_job(jid, scheduler_job_id=sid, state="PENDING")
        else:
            self.store.update_job(jid, state="RUNNING")
            t = threading.Thread(target=self._run_local, args=(jid, spec, values, ranks, threads, wall), daemon=True)
            t.start()
            if self.sync:
                t.join()
        return self.store.get_job(jid)

    def _run_local(self, jid, spec, values, ranks, threads, wall):
        try:
            res = self.executor.run(spec, values, ranks, threads, time_limit_sec=wall)
        except Exception as exc:                                  # executor problems become a failed job, not a crash
            res = RunResult("FAILED", note=str(exc)[:200])
        self._finalize(jid, res)

    def refresh(self, jid: int) -> dict:
        job = self.store.get_job(jid)
        if not job or job["finished"] or self.mode != "slurm" or not job["scheduler_job_id"]:
            return job
        sid = job["scheduler_job_id"]
        st = self.scheduler.state(sid)
        if st:
            self.store.update_job(jid, state=st)
            return self.store.get_job(jid)
        acc = self.scheduler.accounting(sid)
        if not acc or str(acc.get("state", "")).split()[0] not in TERMINAL:
            return self.store.get_job(jid)
        self._finalize(jid, outcome_to_result(self.cfg, self.spec(job["app"]), self.scheduler, sid))
        return self.store.get_job(jid)

    def _finalize(self, jid: int, res: RunResult) -> None:
        job = self.store.get_job(jid)
        if not job or job["finished"]:
            return
        rid = self.store.add_run(job["app"], "job", job["params"], job["ranks"], job["threads"], res.status,
                                 mode=self.mode, nodes=job["nodes"], host_cores=self.hw.cores_per_node,
                                 mem_gb_req=job["mem_gb"], time_limit_sec=job["time_limit_sec"], runtime_sec=res.runtime_sec,
                                 peak_rss_gb=res.peak_rss_gb, exit_code=res.exit_code, scheduler_job_id=res.scheduler_job_id,
                                 note=res.note[:200])
        err = None
        if job["prediction_id"] and res.status == "SUCCESS" and res.runtime_sec:
            pr = self.store.get_prediction(job["prediction_id"])
            if pr and pr["runtime_pred"]:
                err = abs(res.runtime_sec - pr["runtime_pred"]) / res.runtime_sec * 100
        self.store.update_job(jid, state=res.status if res.status != "SUCCESS" else "COMPLETED", run_id=rid,
                              actual_runtime=res.runtime_sec, actual_rss=res.peak_rss_gb, status=res.status,
                              error_pct=err, finished=1, message=res.note[:200])
        self._maybe_retrain(job["app"])

    def _maybe_retrain(self, name: str) -> None:
        n = int(self.cfg["generic"]["auto_retrain_after"])
        m = self.store.active_model(name, "runtime")
        if not m:
            return
        new = [r for r in self.store.runs(name, "SUCCESS") if r["origin"] == "job" and r["ts"] > m["ts"]]
        if n and len(new) >= n:
            try:
                self.train(name, "auto")
            except ModelError:
                pass
