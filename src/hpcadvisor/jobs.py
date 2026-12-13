"""Job service: validate -> predict -> script -> submit (SLURM | local | mock) -> monitor -> record."""
from __future__ import annotations

import threading
from pathlib import Path

from .config import Config, Hardware
from .database import Database, now_iso
from .feedback import record_result
from .live import expand_nodelist
from .predict import Predictor
from .recommend import wall_time_sec
from .runner import run_benchmark
from .scheduler import TERMINAL, MockScheduler, SlurmScheduler, outcome_from_slurm
from .slurm import SlurmError, job_name, make_jobspec, render_script, write_script
from .validation import ValidationError, Workload, check_hardware_limits

LOCAL_TERMINAL = TERMINAL | {"COMPLETED"}


class SchedulerDisabled(RuntimeError):
    pass


class JobService:
    def __init__(self, cfg: Config, hw: Hardware, db: Database, predictor: Predictor, scheduler=None,
                 sync_local: bool = False):
        self.cfg, self.hw, self.db, self.predictor = cfg, hw, db, predictor
        self.sync_local = sync_local
        self.mode = cfg["scheduler"]["mode"]
        if scheduler is None and self.mode == "slurm":
            scheduler = SlurmScheduler(cfg)
        if scheduler is None and self.mode == "mock":
            scheduler = MockScheduler()
        self.scheduler = scheduler

    # ---- submission --------------------------------------------------------------
    def submit(self, wl: Workload, recommendation_id: int | None = None) -> dict:
        if self.mode == "disabled":
            raise SchedulerDisabled("job submission is disabled in config ([scheduler].mode = 'disabled')")
        if self.mode == "slurm" and not SlurmScheduler.available():
            raise SlurmError("scheduler mode is 'slurm' but sbatch/squeue are not installed on this machine")
        check_hardware_limits(wl, self.hw)
        if wl.time_limit_sec is None:
            p0 = self.predictor.predict(wl)
            wl = Workload(**{**wl.as_dict(), "time_limit_sec": wall_time_sec(
                p0["runtime_sec"], p0["runtime_upper_sec"], self.cfg)})
        pred = self.predictor.predict(wl)
        wid = self.db.add_workload(wl.as_dict())
        pid = self.db.add_prediction(wid, pred)
        spec = make_jobspec(wl, self.cfg, self.hw)
        script = render_script(spec, self.cfg)
        job_id = self.db.create_job(wid, pid, recommendation_id, self.mode, script, None)
        path = write_script(script, self.cfg, f"job_{job_id}")
        self.db.update_job(job_id, script_path=str(path))
        try:
            if self.mode == "local":
                self.db.update_job(job_id, state="RUNNING")
                t = threading.Thread(target=self._run_local, args=(job_id, wl), daemon=True)
                t.start()
                if self.sync_local:
                    t.join()
            else:
                sid = self.scheduler.submit(path)
                out = str(self.cfg.path("jobs_dir") / f"{job_name(wl.application)}_{sid}.out")
                self.db.update_job(job_id, scheduler_job_id=sid, state="SUBMITTED", output_path=out)
        except Exception as exc:
            self.db.update_job(job_id, state="SUBMIT_FAILED", error_message=str(exc)[:500], finished_at=now_iso())
            raise
        return {"job_id": job_id, "mode": self.mode, "prediction": pred, "script_path": str(path)}

    def _run_local(self, job_id: int, wl: Workload) -> None:
        try:
            res = run_benchmark(wl.application, wl.input_size, wl.threads, wl.mpi_processes, self.cfg, self.hw,
                                memory_limit_gb=wl.memory_gb, time_limit_sec=wl.time_limit_sec)
            state = "COMPLETED" if res["status"] == "SUCCESS" else res["status"]
            oc = {"state": state, "status": res["status"], "runtime_sec": res["runtime_sec"],
                  "elapsed_sec": res["elapsed_sec"], "cpu_time_sec": res["cpu_time_sec"],
                  "max_rss_gb": res["max_rss_gb"], "exit_code": str(res["exit_code"]),
                  "checksum": res["checksum"], "measurement_source": "local_direct(wait4+time)"}
            record_result(self.db, self.cfg, self.hw, job_id, oc)
        except Exception as exc:  # never leave a job stuck in RUNNING
            self.db.update_job(job_id, state="FAILED", error_message=str(exc)[:500], finished_at=now_iso())

    # ---- monitoring -----------------------------------------------------------------
    def refresh(self, job_id: int) -> dict:
        job = self.db.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["state"] in LOCAL_TERMINAL or job["state"] in ("SUBMIT_FAILED",) or job["execution_mode"] == "local":
            return job
        sid = job["scheduler_job_id"]
        try:
            det = self.scheduler.detail(sid) if hasattr(self.scheduler, "detail") else None
            st = det["state"] if det else self.scheduler.state(sid)
            if st is not None:
                extra = {}
                if det:
                    extra = {"pending_reason": det.get("reason") if st == "PENDING" else None}
                    if det.get("nodes"):
                        extra["node_list"] = ",".join(expand_nodelist(det["nodes"])) or det["nodes"]
                self.db.update_job(job_id, state=st, last_checked_at=now_iso(), **extra)
                return self.db.get_job(job_id)
            acc = self.scheduler.accounting(sid)
            text = ""
            if job["output_path"] and Path(job["output_path"]).exists():
                text = Path(job["output_path"]).read_text(errors="replace")
            oc = outcome_from_slurm(acc, text)
            if oc is None:  # sacct has no data yet -> try again later (never crash)
                self.db.update_job(job_id, state="RESULT_PENDING", last_checked_at=now_iso())
            else:
                record_result(self.db, self.cfg, self.hw, job_id, oc)
                if not self.db.get_job(job_id).get("node_list") and hasattr(self.scheduler, "nodes_of"):
                    nl = ",".join(expand_nodelist(self.scheduler.nodes_of(sid)))   # fast jobs end before squeue ever shows RUNNING
                    if nl:
                        self.db.update_job(job_id, node_list=nl)
        except SlurmError as exc:
            self.db.update_job(job_id, error_message=str(exc)[:500], last_checked_at=now_iso())
        return self.db.get_job(job_id)

    def cancel(self, job_id: int) -> dict:
        job = self.db.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["execution_mode"] == "local":
            raise ValidationError("local direct jobs cannot be cancelled once started")
        self.scheduler.cancel(job["scheduler_job_id"])
        self.db.update_job(job_id, state="CANCELLED", finished_at=now_iso())
        return self.db.get_job(job_id)
