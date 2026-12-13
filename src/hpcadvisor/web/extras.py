"""Modern-UI extras on top of the base web app: dashboard, live cluster page, SLURM ON/OFF + node connection chips, job diagnosis,
downloads, software-version consistency page. Registered by create_app via register_extras()."""
from __future__ import annotations

import csv
import io
import json
import os
import zipfile

from flask import Response, abort, jsonify, render_template, request

from .. import __version__, live
from .. import versions as V
from ..diagnostics import diagnose_job
from ..jobs import LOCAL_TERMINAL
from ..scheduler import SlurmScheduler
from ..slurm import SlurmError
from . import charts


def register_extras(app, S) -> None:
    cfg, hw, db, predictor, jobs = S.cfg, S.hw, S.db, S.predictor, S.jobs
    root = cfg.root

    @app.context_processor
    def _extras():
        st = predictor.status
        cl = cfg.data.get("cluster", {})
        synth = any(m and m.get("trained_on_synthetic") for m in st.values())
        return {"ep": request.endpoint, "cs": live.summary(cfg, hw), "st_rt": st.get("runtime"), "version": __version__, "hw": hw,
                "mode": cfg["scheduler"]["mode"], "synthetic_models": synth, "no_models": st.get("runtime") is None,
                "cluster_master": cl.get("master_node") or cl.get("master") or "masternode",
                "cluster_workers": ", ".join(cl.get("worker_nodes", []) or cl.get("workers", [])) or "worknode1, worknode2, worknode3"}

    def offline_status() -> dict:
        return live.cluster_status(cfg, hw) if cfg["scheduler"]["mode"] == "slurm" and SlurmScheduler.available() else live.cluster_status(cfg, hw)

    # ---------------------------------------------------------------- dashboard (replaces the base index view)
    def index():
        jobs_all = db.list_jobs(500)
        rows = [r for r in db.comparison_rows() if r.get("actual_runtime_sec")]
        errs = [r["pct_error"] for r in rows if r.get("pct_error") is not None]
        counts: dict[str, int] = {}
        for j in jobs_all:
            counts[j["state"]] = counts.get(j["state"], 0) + 1
        stats = {"total": len(jobs_all), "completed": counts.get("COMPLETED", 0), "running": sum(counts.get(k, 0) for k in ("RUNNING", "PENDING", "SUBMITTED")),
                 "failed": sum(counts.get(k, 0) for k in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "SUBMIT_FAILED")),
                 "mape": sum(errs) / len(errs) if errs else None, "runs": db.query("SELECT COUNT(*) AS n FROM benchmark_runs")[0]["n"]}
        return render_template("index.html", st=predictor.status, stats=stats, jobs=jobs_all[:6], slurm_ok=SlurmScheduler.available(),
                               scatter=charts.scatter_loglog([(r["actual_runtime_sec"], r["predicted_runtime_sec"]) for r in rows]), donut=charts.donut(counts))
    app.view_functions["index"] = index

    # ---------------------------------------------------------------- job page with live diagnosis (replaces job_detail)
    def job_detail(job_id: int):
        job = db.get_job(job_id)
        if not job:
            abort(404)
        pred = db.get_prediction(job["prediction_id"]) if job.get("prediction_id") else None
        res = db.get_result(job_id)
        out_path = job.get("output_path")
        outtxt = open(out_path, errors="replace").read()[-2000:] if out_path and os.path.exists(out_path) else ""
        st = job["state"]
        failed = st in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "SUBMIT_FAILED", "CANCELLED")
        reached = 2 if st in ("CREATED", "SUBMITTED") else 3 if st in ("PENDING", "RUNNING") else 4
        if res is not None:
            reached = 5 if res.get("pct_error") is not None else 4
        steps = [{"label": lab, "cls": ("bad" if failed and i == reached - 1 and i >= 3 else "done" if i < reached else "now" if i == reached else "")}
                 for i, lab in enumerate(["Predicted", "Submitted", "Running", "Finished", "Compared"])]
        cl = live.cluster_status(cfg, hw) if cfg["scheduler"]["mode"] == "slurm" else None
        return render_template("job.html", job=job, pred=pred, res=res, outtxt=outtxt, steps=steps, findings=diagnose_job(job, pred, res, cl),
                               bars=charts.pair_bars(pred["predicted_runtime_sec"] if pred else None, res["actual_runtime_sec"] if res else None),
                               job_nodes=[n for n in (job.get("node_list") or "").split(",") if n],
                               warnings=json.loads(pred["warnings_json"]) if pred and pred.get("warnings_json") else [],
                               active=st not in LOCAL_TERMINAL and st != "SUBMIT_FAILED")
    app.view_functions["job_detail"] = job_detail

    def api_refresh(job_id: int):
        job = jobs.refresh(job_id)
        return jsonify(id=job_id, state=job["state"], finished_at=job.get("finished_at"), node_list=job.get("node_list"), pending_reason=job.get("pending_reason"))
    app.view_functions["api_refresh"] = api_refresh

    # ---------------------------------------------------------------- cluster
    @app.get("/cluster")
    def cluster_page():
        c = live.cluster_status(cfg, hw)
        return render_template("cluster.html", c=c, topo=charts.topology(c["master"]["name"], c["nodes"]))

    @app.get("/api/cluster")
    def api_cluster():
        return jsonify(live.cluster_status(cfg, hw))

    @app.get("/api/cluster/summary")
    def api_cluster_summary():
        return jsonify(live.summary(cfg, hw))

    @app.post("/api/cluster/check")
    def api_cluster_check():
        if cfg["scheduler"]["mode"] != "slurm":
            return jsonify(ok=False, message="scheduler mode is not 'slurm' - nothing to test", answered=[], missing=[]), 409
        try:
            return jsonify(live.connectivity_test(cfg, hw))
        except SlurmError as exc:
            return jsonify(ok=False, message=str(exc), answered=[], missing=[]), 503

    @app.get("/api/jobs/<int:job_id>/diagnose")
    def api_diagnose(job_id: int):
        job = db.get_job(job_id)
        if not job:
            abort(404)
        pred = db.get_prediction(job["prediction_id"]) if job.get("prediction_id") else None
        cl = live.cluster_status(cfg, hw) if cfg["scheduler"]["mode"] == "slurm" else None
        return jsonify(state=job["state"], node_list=job.get("node_list"), pending_reason=job.get("pending_reason"), findings=diagnose_job(job, pred, db.get_result(job_id), cl))

    # ---------------------------------------------------------------- versions (same toolchain on every node)
    def versions_payload(cluster: bool) -> dict:
        out = {"local": V.local_versions(), "python_packages": V.python_packages(), "requirement_mismatches": V.requirement_mismatches(root / "requirements.txt")}
        if cluster and cfg["scheduler"]["mode"] == "slurm":
            try:
                per = V.cluster_versions(cfg, max(1, int(live.summary(cfg, hw)["nodes_total"])))
                out["cluster"] = {"per_node": per, "comparison": V.compare(per)}
            except SlurmError as exc:
                out["cluster_error"] = str(exc)
        return out

    @app.get("/versions")
    def versions_page():
        return render_template("versions.html", v=versions_payload(request.args.get("cluster") == "1"), want_cluster=request.args.get("cluster") == "1")

    @app.get("/api/versions")
    def api_versions():
        return jsonify(versions_payload(request.args.get("cluster") == "1"))

    @app.get("/help")
    def help_page():
        return render_template("help.html")

    # ---------------------------------------------------------------- downloads (allow-listed names only)
    def attach(name: str, data, mimetype: str) -> Response:
        return Response(data, mimetype=mimetype, headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})

    def to_csv(rows: list[dict], default_header: list[str]) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        head = list(rows[0]) if rows else default_header
        w.writerow(head)
        for r in rows:
            w.writerow(["" if r.get(h) is None else r.get(h) for h in head])
        return buf.getvalue()

    def bundle() -> dict[str, str]:
        return {"benchmark_history.csv": to_csv(db.history(100000), ["run_id"]), "jobs.csv": to_csv(db.list_jobs(100000), ["id"]),
                "actual_vs_predicted.csv": to_csv(db.comparison_rows(), ["job_id"]),
                "models.json": json.dumps({"registry": db.list_models(), "active": predictor.status}, indent=2, default=str)}

    @app.get("/downloads")
    def downloads_page():
        return render_template("downloads.html", jobs=db.list_jobs(15), has_dataset=(cfg.path("processed_dir") / "runs_clean.csv").exists())

    @app.get("/download/<name>")
    def download(name: str):
        files = bundle()
        if name in files:
            return attach(name, files[name], "application/json" if name.endswith(".json") else "text/csv")
        if name == "dataset.csv":
            p = cfg.path("processed_dir") / "runs_clean.csv"
            if not p.exists():
                abort(404, "dataset not built yet: run make dataset")
            return attach("runs_clean.csv", p.read_bytes(), "text/csv")
        if name == "cluster.json":
            return attach(name, json.dumps(live.cluster_status(cfg, hw), indent=2, default=str), "application/json")
        if name == "all.zip":
            mem = io.BytesIO()
            with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
                for fn, content in files.items():
                    z.writestr(fn, content)
            return attach("hpc_advisor_export.zip", mem.getvalue(), "application/zip")
        abort(404)

    @app.get("/download/job/<int:job_id>/<what>")
    def download_job(job_id: int, what: str):
        job = db.get_job(job_id)
        if not job:
            abort(404)
        if what == "script.sh":
            return attach(f"job_{job_id}.sh", job.get("script_text") or "", "text/x-shellscript")
        if what == "output.txt":
            p = job.get("output_path")
            return attach(f"job_{job_id}_output.txt", open(p, errors="replace").read() if p and os.path.exists(p) else "(no output file yet)\n", "text/plain")
        if what == "report.json":
            pred, res = (db.get_prediction(job["prediction_id"]) if job.get("prediction_id") else None), db.get_result(job_id)
            job.pop("script_text", None)
            return attach(f"job_{job_id}_report.json", json.dumps({"job": job, "prediction": pred, "result": res, "diagnosis": diagnose_job(job, pred, res, None)}, indent=2, default=str), "application/json")
        abort(404)
