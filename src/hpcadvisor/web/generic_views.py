"""Dashboard pages and JSON API for the application-agnostic advisor (blueprint 'gen')."""
from __future__ import annotations


from flask import Blueprint, abort, jsonify, redirect, render_template, request, url_for

from ..validation import ValidationError
from ..generic.advisor import ceil_minutes  # noqa: F401
from ..generic.appspec import AppSpec
from ..generic.history import FORMAT, analyse, parse_sacct
from ..generic.modeling import ModelError
from ..generic.scriptgen import GenericJob, render_generic_script
from ..generic.service import GenericService
from ..generic import svgplot

HISTORY_MAX_BYTES = 8 * 1024 * 1024
PARAM_ROWS = 6


def register_generic(app, S, sync: bool = False, executor=None) -> GenericService:
    svc = GenericService(S.cfg, S.hw, executor=executor, sync=sync)
    S.generic = svc
    bp = Blueprint("gen", __name__)
    cfg, hw = S.cfg, S.hw

    # the SLURM-history upload may be larger than the global request limit: raise it for that one route BEFORE the
    # CSRF hook parses the form (inserted at the front of the before-request chain)
    def _limit():
        if request.path == "/history-report" and request.method == "POST":
            request.max_content_length = HISTORY_MAX_BYTES
    app.before_request_funcs.setdefault(None, []).insert(0, _limit)

    def spec_or_404(name: str) -> AppSpec:
        try:
            return svc.spec(name)
        except (KeyError, ValidationError):
            abort(404, "unknown application")

    def card(name: str) -> dict:
        try:
            ov = svc.overview(name)
        except (KeyError, ValidationError):
            abort(404, "unknown application")
        m = ov["model"]
        ov["metrics"] = (m or {}).get("metrics", {}).get("runtime") if m else None
        return ov

    # ------------------------------------------------------------------ pages
    @bp.get("/apps")
    def apps_page():
        rows = []
        for sp in svc.registry.all():
            ov = svc.overview(sp.name)
            m = ov["model"]
            rows.append({**ov, "metrics": (m["metrics"].get("runtime") if m else None)})
        return render_template("apps.html", apps=rows, can_register=cfg["generic"]["allow_web_registration"])

    @bp.route("/apps/new", methods=["GET", "POST"])
    def app_new():
        allowed = cfg["generic"]["allow_web_registration"]
        form, errors = {}, []
        if request.method == "POST":
            form = request.form.to_dict()
            try:
                params = []
                for i in range(PARAM_ROWS):
                    n = form.get(f"pname{i}", "").strip()
                    if not n:
                        continue
                    kind = form.get(f"pkind{i}", "int")
                    p = {"name": n, "kind": kind, "scale": form.get(f"pscale{i}", "log"), "role": form.get(f"prole{i}", "size")}
                    if kind == "choice":
                        p["choices"] = [c.strip() for c in form.get(f"pchoices{i}", "").split(",") if c.strip()]
                    else:
                        p["min"], p["max"] = form.get(f"pmin{i}", ""), form.get(f"pmax{i}", "")
                    params.append(p)
                data = {"name": form.get("name", "").strip(), "description": form.get("description", ""),
                        "command": [l.strip() for l in form.get("command", "").splitlines() if l.strip()],
                        "parallelism": form.get("parallelism", "serial"), "params": params,
                        "runtime_regex": form.get("runtime_regex", ""), "success_regex": form.get("success_regex", ""),
                        "profile_time_limit_sec": form.get("profile_time_limit_sec") or 300}
                spec = svc.register(data, from_web=True)
                return redirect(url_for("gen.app_detail", name=spec.name))
            except ValidationError as exc:
                errors = exc.messages
        return render_template("app_new.html", form=form, errors=errors, allowed=allowed, rows=range(PARAM_ROWS))

    @bp.get("/apps/<name>")
    def app_detail(name):
        ov = card(name)
        model = svc.model(name)
        plot = svgplot.accuracy_scatter(model.b["runtime"].oof_pairs) if model and model.b["runtime"].oof_pairs else ""
        runs = svc.store.runs(name, limit=15)
        jobs = svc.store.jobs(name, 8)
        return render_template("app_detail.html", ov=ov, model=model, plot=plot, runs=runs, jobs=jobs,
                               models=svc.store.models(name)[:6], hw_space=len(__import__("hpcadvisor.generic.doe", fromlist=["x"]).resource_space(ov["spec"], hw)))

    @bp.post("/apps/<name>/profile")
    def app_profile(name):
        spec_or_404(name)
        kw = {}
        for key, cast in (("target_mape", float), ("max_runs", int), ("max_minutes", float)):
            v = request.form.get(key, "").strip()
            if v:
                try:
                    kw[key] = cast(v)
                except ValueError:
                    raise ValidationError([f"{key}: not a number"]) from None
        svc.profile(name, **kw)
        return redirect(url_for("gen.app_detail", name=name))

    @bp.post("/apps/<name>/stop")
    def app_stop(name):
        spec_or_404(name)
        svc.stop_profile(name)
        return redirect(url_for("gen.app_detail", name=name))

    @bp.post("/apps/<name>/train")
    def app_train(name):
        spec_or_404(name)
        try:
            svc.train(name)
        except ModelError as exc:
            raise ValidationError([str(exc)]) from None
        return redirect(url_for("gen.app_detail", name=name))

    @bp.route("/apps/<name>/advisor", methods=["GET", "POST"])
    def app_advisor(name):
        spec = spec_or_404(name)
        form = {f"v_{p.name}": str(p.default if p.default is not None else "") for p in spec.params}
        form.update(goal="balanced", deadline="", risk="")
        ctx = {"spec": spec, "form": form, "errors": [], "res": None, "svg": "", "script": "", "has_model": svc.model(name) is not None}
        if request.method == "POST":
            form.update({k: v for k, v in request.form.items() if k != "csrf_token"})
            try:
                values = {p.name: form.get(f"v_{p.name}") for p in spec.params}
                dl = float(form["deadline"]) if form.get("deadline", "").strip() else None
                rk = float(form["risk"]) / 100 if form.get("risk", "").strip() else None
                res = svc.advise(name, values, form.get("goal", "balanced"), dl, rk)
                ctx["res"] = res
                best = res["best"]
                ctx["svg"] = svgplot.scaling_chart(res["curve"], best["workers"] if best else None)
                if best:
                    job = GenericJob(best["ranks"], best["threads"], best["nodes"], best["mem_per_node_gb"], best["wall_sec"],
                                     max(1, hw.cores_per_node // max(1, best["threads"])) if best["nodes"] > 1 else 0)
                    ctx["script"] = render_generic_script(spec, res["values"], job, cfg)
            except (ValidationError, ModelError, ValueError) as exc:
                ctx["errors"] = exc.messages if isinstance(exc, ValidationError) else [str(exc)]
        return render_template("app_advisor.html", **ctx)

    @bp.post("/apps/<name>/submit")
    def app_submit(name):
        spec = spec_or_404(name)
        values = {p.name: request.form.get(f"v_{p.name}") for p in spec.params}
        try:
            job = svc.submit(name, values, int(request.form["ranks"]), int(request.form["threads"]))
        except (KeyError, ValueError):
            raise ValidationError(["ranks and threads are required whole numbers"]) from None
        return redirect(url_for("gen.gjob", job_id=job["id"]))

    @bp.get("/gjobs")
    def gjobs():
        jobs = svc.store.jobs(None, 100)
        for j in jobs:
            a = svc.job_green(j, None)["actual"]
            j["carbon_g"] = a["carbon_g"] if a else None
        return render_template("gjobs.html", jobs=jobs)

    @bp.get("/gjobs/<int:job_id>")
    def gjob(job_id):
        job = svc.refresh(job_id)
        if not job:
            abort(404, "unknown job")
        pred = svc.store.get_prediction(job["prediction_id"]) if job["prediction_id"] else None
        script = ""
        if job.get("script_path"):
            try:
                script = open(job["script_path"]).read()
            except OSError:
                pass
        tail = ""
        if job.get("output_path"):
            try:
                tail = open(job["output_path"]).read()[-1500:]
            except OSError:
                pass
        return render_template("gjob.html", job=job, pred=pred, script=script, tail=tail, green=svc.job_green(job, pred))

    @bp.route("/history-report", methods=["GET", "POST"])
    def history_report():
        ctx = {"report": None, "errors": [], "svg": "", "fmt": FORMAT}
        if request.method == "POST":
            f = request.files.get("sacct")
            if not f:
                ctx["errors"] = ["choose a file produced by sacct (see the command above)"]
            else:
                text = f.read(HISTORY_MAX_BYTES + 1).decode("utf-8", "replace")
                if len(text) > HISTORY_MAX_BYTES:
                    ctx["errors"] = ["file is larger than 8 MB: restrict --starttime / --endtime"]
                else:
                    jobs = parse_sacct(text)
                    if not jobs:
                        ctx["errors"] = ["no job rows found: use `sacct -P` output with the columns listed above"]
                    else:
                        rep = analyse(jobs)
                        ctx["report"] = rep
                        ctx["svg"] = svgplot.bars([(a["name"], a["core_hours"]) for a in rep["applications"]], "Core-hours per application", " h")
        return render_template("history_report.html", **ctx)

    # ------------------------------------------------------------------ JSON API (JSON-only POST, like /api/*)
    def body() -> dict:
        if not request.is_json:
            raise ValidationError(["Content-Type must be application/json"])
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            raise ValidationError(["request body must be a JSON object"])
        return d

    def slim(res: dict) -> dict:
        def c(x):
            return {k: v for k, v in x.items() if k not in ("warnings",)} if x else x
        return {**{k: v for k, v in res.items() if k not in ("candidates", "curve", "best", "metrics")}, "best": c(res["best"]),
                "candidates": [c(x) for x in res["candidates"]],
                "metrics": {k: v for k, v in res["metrics"].items() if not isinstance(v, (dict, list))}}

    @bp.get("/api/v2/apps")
    def api_apps():
        out = []
        for sp in svc.registry.all():
            ov = svc.overview(sp.name)
            m = ov["model"]
            out.append({"name": sp.name, "parallelism": sp.parallelism, "params": [p.as_dict() for p in sp.params],
                        "runs": ov["counts"], "model": ({"version": m["version"], "algo": m["algo"], "n_rows": m["n_rows"],
                                                         "cv_mape": m["metrics"]["runtime"]["cv_mape"]} if m else None)})
        return jsonify(apps=out)

    @bp.post("/api/v2/apps/<name>/predict")
    def api_predict(name):
        spec_or_404(name)
        d = body()
        try:
            res = svc.advise(name, d.get("values", {}), d.get("goal", "balanced"), d.get("deadline_sec"), d.get("risk_threshold"))
        except ModelError as exc:
            return jsonify(error=str(exc)), 409
        return jsonify(slim(res))

    @bp.post("/api/v2/apps/<name>/submit")
    def api_submit(name):
        spec_or_404(name)
        d = body()
        try:
            job = svc.submit(name, d.get("values", {}), int(d.get("ranks", 1)), int(d.get("threads", 1)))
        except (TypeError, ValueError):
            raise ValidationError(["ranks and threads must be whole numbers"]) from None
        return jsonify(job=job)

    @bp.post("/api/v2/apps/<name>/profile")
    def api_profile(name):
        spec_or_404(name)
        d = body()
        cid = svc.profile(name, **{k: d[k] for k in ("target_mape", "max_runs", "max_minutes") if k in d})
        return jsonify(campaign_id=cid)

    @bp.get("/api/v2/apps/<name>/campaign")
    def api_campaign(name):
        spec_or_404(name)
        c = svc.store.last_campaign(name)
        return jsonify(campaign=c, running=svc.campaign_running(name))

    @bp.post("/api/v2/jobs/<int:job_id>/refresh")
    def api_refresh(job_id):
        j = svc.refresh(job_id)
        if not j:
            return jsonify(error="unknown job"), 404
        return jsonify(state=j["state"], finished=bool(j["finished"]))

    @bp.post("/api/v2/history/analyse")
    def api_history():
        d = body()
        jobs = parse_sacct(str(d.get("sacct", "")))
        return jsonify(report=analyse(jobs)) if jobs else (jsonify(error="no job rows found"), 400)

    app.register_blueprint(bp)
    return svc
