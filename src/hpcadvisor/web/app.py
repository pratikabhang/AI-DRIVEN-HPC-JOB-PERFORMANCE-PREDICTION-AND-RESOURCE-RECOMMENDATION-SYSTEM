"""Flask dashboard + REST API. Server-side validation, CSRF-protected forms, no shell, no user-supplied commands."""
from __future__ import annotations

import json
import logging
import os
import platform
import secrets
import shutil
from types import SimpleNamespace

from flask import Flask, abort, jsonify, redirect, render_template, request, session, url_for

from .. import __version__
from ..analysis import generate_all
from ..config import Config, Hardware, detect_hardware, load_config
from ..database import Database
from ..dataset import DatasetError, load_clean
from ..feedback import retrain
from ..jobs import LOCAL_TERMINAL, JobService, SchedulerDisabled
from ..predict import Predictor
from ..recommend import recommend
from ..scheduler import SlurmScheduler
from ..slurm import SlurmError, make_jobspec, render_script
from ..validation import APPLICATIONS, ValidationError, Workload, validate_workload

log = logging.getLogger("hpcadvisor.web")
WL_FIELDS = ("application", "input_size", "cpu_cores", "memory_gb", "time_limit_sec", "gpu")


def create_app(cfg: Config | None = None, scheduler=None, sync_local: bool = False,
               hw: Hardware | None = None, generic_executor=None) -> Flask:
    cfg = cfg or load_config()
    hw = hw or detect_hardware(cfg)
    app = Flask(__name__, template_folder=str(cfg.root / "templates"), static_folder=str(cfg.root / "static"))
    secret = os.environ.get("HPCADV_SECRET_KEY")
    if not secret:
        secret = secrets.token_hex(32)
        log.warning("HPCADV_SECRET_KEY not set: using a random per-process key (sessions reset on restart)")
    app.config.update(SECRET_KEY=secret, MAX_CONTENT_LENGTH=64 * 1024, SESSION_COOKIE_HTTPONLY=True,
                      SESSION_COOKIE_SAMESITE="Lax")
    db = Database(cfg.path("db"))
    db.init()
    predictor = Predictor(cfg, hw)
    jobs = JobService(cfg, hw, db, predictor, scheduler, sync_local)
    S = SimpleNamespace(cfg=cfg, hw=hw, db=db, predictor=predictor, jobs=jobs)
    app.extensions["hpcadv"] = S

    # ------------------------------------------------------------------ security helpers
    def csrf_token() -> str:
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    @app.before_request
    def _csrf_protect():
        # HTML forms need the token. /api/* accepts only application/json (browsers cannot send that
        # cross-site without a CORS pre-flight, which this app never allows) - documented in docs/API.md.
        if request.method == "POST" and not request.path.startswith("/api/"):
            if not secrets.compare_digest(request.form.get("csrf_token", ""), session.get("csrf", "x")):
                abort(400, "invalid or missing CSRF token")

    @app.after_request
    def _headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'"
        return resp

    from .generic_views import register_generic
    register_generic(app, S, sync_local, generic_executor)
    from .green_views import register_green
    register_green(app, S)

    app.jinja_env.globals.update(csrf_token=csrf_token, version=__version__, APPLICATIONS=APPLICATIONS)

    @app.context_processor
    def _banner():
        st = predictor.status
        synth = any(m and m.get("trained_on_synthetic") for m in st.values())
        return {"mode": cfg["scheduler"]["mode"], "synthetic_models": synth,
                "no_models": st["runtime"] is None, "hw": hw}

    # ------------------------------------------------------------------ helpers
    def _json_body() -> dict:
        if not request.is_json:
            raise ValidationError("Content-Type must be application/json")
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValidationError("request body must be a JSON object")
        return data

    def _script_for(app_name: str, n: int, cores: int, th: int, pr: int, mem: float, tl: float) -> str:
        wl_ = Workload(app_name, n, cores, th, pr, mem, 0, tl)
        return render_script(make_jobspec(wl_, cfg, hw), cfg)

    def _do_predict(data: dict) -> tuple[Workload, dict, list[str]]:
        wl, warns = validate_workload(data, cfg, hw)
        pred = predictor.predict(wl)
        return wl, pred, warns

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        st = predictor.status
        hist = db.history(1000)
        return render_template("index.html", st=st, n_runs=len(hist), jobs=db.list_jobs(5),
                               slurm_ok=SlurmScheduler.available())

    @app.route("/advisor", methods=["GET", "POST"])
    def advisor():
        form = {"application": "matmul_omp", "input_size": "1024", "cpu_cores": "1", "memory_gb": "1",
                "time_limit_sec": "", "deadline_sec": "", "goal": "balanced", "gpu": "0", "auto_impl": ""}
        ctx: dict = {"form": form, "errors": [], "result": None}
        if request.method == "POST":
            form.update({k: request.form.get(k, "").strip() for k in form})
            try:
                wl, pred, warns = _do_predict({k: form[k] for k in WL_FIELDS})
                deadline = float(form["deadline_sec"]) if form["deadline_sec"] else None
                rec = recommend(predictor, wl.application, wl.input_size, cfg, hw, deadline, form["goal"],
                                wl.gpu, search_implementations=bool(form["auto_impl"]))
                wid = db.add_workload(wl.as_dict())
                pid = db.add_prediction(wid, pred)
                rid = db.add_recommendation(pid, rec)
                script = None
                if rec["valid"]:
                    b = rec["best"]
                    script = _script_for(b["application"], wl.input_size, b["cores"], b["threads"],
                                         b["mpi_processes"], b["memory_gb"], b["time_limit_sec"])
                ctx["result"] = {"wl": wl, "pred": pred, "warns": warns, "rec": rec, "rec_id": rid, "script": script}
            except (ValidationError, ValueError) as exc:
                ctx["errors"] = exc.messages if isinstance(exc, ValidationError) else [str(exc)]
        return render_template("advisor.html", **ctx)

    @app.post("/jobs/submit")
    def jobs_submit():
        try:
            data = {k: request.form.get(k, "") for k in ("application", "input_size", "cpu_cores", "memory_gb", "time_limit_sec")}
            wl, _ = validate_workload(data, cfg, hw)
            rec_id = int(request.form["rec_id"]) if request.form.get("rec_id", "").isdigit() else None
            out = jobs.submit(wl, rec_id)
        except (ValidationError, SchedulerDisabled, SlurmError) as exc:
            msgs = exc.messages if isinstance(exc, ValidationError) else [str(exc)]
            return render_template("error.html", title="Submission rejected", messages=msgs), 400
        return redirect(url_for("job_detail", job_id=out["job_id"]))

    @app.get("/jobs")
    def jobs_page():
        return render_template("jobs.html", jobs=db.list_jobs(100), terminal=LOCAL_TERMINAL)

    @app.get("/jobs/<int:job_id>")
    def job_detail(job_id: int):
        job = db.get_job(job_id)
        if not job:
            abort(404)
        pred = db.get_prediction(job["prediction_id"]) if job["prediction_id"] else None
        res = db.get_result(job_id)
        outtxt = ""
        if job.get("output_path") and os.path.exists(job["output_path"]):
            outtxt = open(job["output_path"], errors="replace").read()[-2000:]
        return render_template("job.html", job=job, pred=pred, res=res, outtxt=outtxt,
                               warnings=json.loads(pred["warnings_json"]) if pred else [],
                               active=job["state"] not in LOCAL_TERMINAL and job["state"] != "SUBMIT_FAILED")

    @app.post("/jobs/<int:job_id>/cancel")
    def job_cancel(job_id: int):
        try:
            jobs.cancel(job_id)
        except (KeyError, ValidationError, SlurmError) as exc:
            return render_template("error.html", title="Cannot cancel", messages=[str(exc)]), 400
        return redirect(url_for("job_detail", job_id=job_id))

    @app.get("/report/<int:job_id>")
    def report(job_id: int):
        job = db.get_job(job_id)
        if not job:
            abort(404)
        pred = db.get_prediction(job["prediction_id"]) if job["prediction_id"] else None
        rec = db.get_recommendation(job["recommendation_id"]) if job["recommendation_id"] else None
        return render_template("report.html", job=job, pred=pred, res=db.get_result(job_id),
                               rec=json.loads(rec["explanation_json"]) if rec else None)

    @app.get("/history")
    def history():
        rows = db.history(300, request.args.get("status") or None, request.args.get("application") or None)
        return render_template("history.html", rows=rows, statuses=["SUCCESS", "OUT_OF_MEMORY", "TIMEOUT", "FAILED"])

    @app.get("/compare")
    def compare():
        rows = db.comparison_rows()
        return render_template("compare.html", rows=rows)

    @app.get("/models")
    def models_page():
        return render_template("models.html", models=db.list_models(), active=predictor.status)

    @app.get("/performance")
    def performance():
        figs = sorted(p.name for p in cfg.path("static_plots_dir").glob("*.png")) if cfg.path("static_plots_dir").exists() else []
        if not figs:
            try:
                figs = generate_all(cfg, load_clean(cfg), cfg.path("models_dir"), db)["figures"]
            except DatasetError:
                figs = []
        return render_template("performance.html", figs=figs)

    @app.get("/status")
    def status():
        tools = {t: bool(shutil.which(t)) for t in ("gcc", "mpicc", "mpirun", "sbatch", "squeue", "sacct")}
        bins = {b: (cfg.path("bin_dir") / b).exists() for b in ("matmul_seq", "matmul_omp", "matmul_mpi")}
        return render_template("status.html", hw=hw, tools=tools, bins=bins, py=platform.python_version(),
                               os_name=platform.platform(), db_ver=db.schema_version(), integrity=db.integrity_check(),
                               slurm_ok=SlurmScheduler.available(), st=predictor.status)

    # ------------------------------------------------------------------ REST API (JSON only)
    @app.get("/api/health")
    def api_health():
        return jsonify(status="ok", version=__version__, scheduler_mode=cfg["scheduler"]["mode"],
                       runtime_model=(predictor.status["runtime"] or {}).get("version"),
                       risk_model=(predictor.status["risk"] or {}).get("version"),
                       cluster={"is_cluster": hw.cluster, "nodes": hw.nodes, "cores_per_node": hw.cores_per_node,
                                "node_memory_gb": hw.node_memory_gb, "placement": hw.placement})

    @app.post("/api/predict")
    def api_predict():
        wl, pred, warns = _do_predict(_json_body())
        wid = db.add_workload(wl.as_dict())
        pid = db.add_prediction(wid, pred)
        return jsonify(prediction_id=pid, validation_warnings=warns, **{k: v for k, v in pred.items() if k != "workload"},
                       workload=wl.as_dict())

    @app.post("/api/recommend")
    def api_recommend():
        d = _json_body()
        wl, _ = validate_workload({**d, "memory_gb": d.get("memory_gb", 1), "cpu_cores": d.get("cpu_cores", 1)}, cfg, hw)
        rec = recommend(predictor, wl.application, wl.input_size, cfg, hw, d.get("deadline_sec"),
                        d.get("goal", "balanced"), wl.gpu, bool(d.get("search_implementations")))
        rec["recommendation_id"] = db.add_recommendation(None, rec)
        if rec["valid"]:
            b = rec["best"]
            rec["script"] = _script_for(b["application"], wl.input_size, b["cores"], b["threads"],
                                        b["mpi_processes"], b["memory_gb"], b["time_limit_sec"])
        return jsonify(rec)

    @app.post("/api/submit")
    def api_submit():
        d = _json_body()
        wl, _ = validate_workload(d, cfg, hw)
        out = jobs.submit(wl, d.get("recommendation_id"))
        return jsonify(job_id=out["job_id"], mode=out["mode"], script_path=out["script_path"],
                       prediction={k: v for k, v in out["prediction"].items() if k != "workload"}), 201

    @app.get("/api/jobs")
    def api_jobs():
        return jsonify(jobs.db.list_jobs(int(request.args.get("limit", 100))))

    @app.get("/api/jobs/<int:job_id>")
    def api_job(job_id: int):
        job = db.get_job(job_id)
        if not job:
            abort(404)
        pred = db.get_prediction(job["prediction_id"]) if job["prediction_id"] else None
        res = db.get_result(job_id)
        job.pop("script_text", None)
        return jsonify(job=job, prediction=pred, result=res,
                       comparison=None if not (pred and res and res["pct_error"] is not None) else
                       {"predicted_sec": pred["predicted_runtime_sec"], "actual_sec": res["actual_runtime_sec"],
                        "abs_error_sec": res["abs_error_sec"], "pct_error": res["pct_error"],
                        "prediction_source": pred["source"], "model_version": pred["runtime_model_version"]})

    @app.post("/api/jobs/<int:job_id>/refresh")
    def api_refresh(job_id: int):
        job = jobs.refresh(job_id)
        return jsonify(id=job_id, state=job["state"], finished_at=job["finished_at"])

    @app.post("/api/jobs/<int:job_id>/cancel")
    def api_cancel(job_id: int):
        return jsonify(state=jobs.cancel(job_id)["state"])

    @app.get("/api/history")
    def api_history():
        return jsonify(db.history(min(int(request.args.get("limit", 200)), 2000), request.args.get("status"),
                                  request.args.get("application")))

    @app.get("/api/metrics")
    def api_metrics():
        return jsonify(models=db.list_models(), active=predictor.status, comparisons=db.comparison_rows())

    @app.post("/api/retrain")
    def api_retrain():
        d = request.get_json(silent=True) or {}
        out = retrain(cfg, hw, db, force=bool(d.get("force")))
        predictor.reload()
        return jsonify(out)

    # ------------------------------------------------------------------ errors
    @app.errorhandler(ValidationError)
    def _bad(exc: ValidationError):
        if request.path.startswith("/api/"):
            return jsonify(error="validation failed", details=exc.messages), 400
        return render_template("error.html", title="Invalid input", messages=exc.messages), 400

    @app.errorhandler(SchedulerDisabled)
    def _disabled(exc):
        return jsonify(error=str(exc)), 409

    @app.errorhandler(SlurmError)
    def _slurm(exc):
        return jsonify(error=str(exc)), 503

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(405)
    def _http(exc):
        if request.path.startswith("/api/"):
            return jsonify(error=exc.description if hasattr(exc, "description") else str(exc)), exc.code
        return render_template("error.html", title=f"Error {exc.code}", messages=[exc.description]), exc.code

    @app.errorhandler(500)
    def _err(exc):
        log.exception("unhandled error")
        if request.path.startswith("/api/"):
            return jsonify(error="internal server error"), 500
        return render_template("error.html", title="Server error", messages=["Something went wrong; see logs/."]), 500

    from .extras import register_extras
    register_extras(app, S)  # modern UI, live cluster, downloads (overrides index/job_detail/api_refresh views)
    return app
