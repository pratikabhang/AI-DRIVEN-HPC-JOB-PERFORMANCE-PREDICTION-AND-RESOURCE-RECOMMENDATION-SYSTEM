"""Dashboard pages and JSON API for the carbon footprint (blueprint 'green')."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from ..generic import svgplot
from ..generic.history import GREEN_FORMAT, parse_sacct
from ..green import equivalences, estimate, fmt_carbon, fmt_energy
from ..green.accounting import carbon_report, report_csv
from ..green.core import GreenProfile
from ..validation import ValidationError

UPLOAD_MAX_BYTES = 8 * 1024 * 1024


def _num(form, key: str, default: float, lo: float, hi: float) -> float:
    raw = str(form.get(key, "") if hasattr(form, "get") else "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        raise ValidationError([f"{key}: not a number"]) from None
    if not (lo <= v <= hi) or v != v:
        raise ValidationError([f"{key}: must be between {lo:g} and {hi:g}"])
    return v


def register_green(app, S) -> None:
    cfg, svc = S.cfg, S.generic
    bp = Blueprint("green", __name__)
    profile: GreenProfile = svc.green

    def _limit():
        if request.path in ("/green/report", "/green/report.csv") and request.method == "POST":
            request.max_content_length = UPLOAD_MAX_BYTES
    app.before_request_funcs.setdefault(None, []).insert(0, _limit)

    def calc(runtime_sec: float, cores: float, mem_gb: float) -> dict:
        fp = estimate(runtime_sec, cores, mem_gb, profile)
        return {**fp.as_dict(), "equivalents": equivalences(fp.carbon_g, profile),
                "energy_text": fmt_energy(fp.energy_kwh), "carbon_text": fmt_carbon(fp.carbon_g)}

    @bp.route("/green", methods=["GET", "POST"])
    def green_home():
        errors, result = [], None
        form = {"runtime_h": "1", "cores": "8", "memory_gb": "16"}
        if request.method == "POST":
            form.update({k: request.form.get(k, "").strip() for k in form})
            try:
                hours = _num(form, "runtime_h", 1.0, 0.0, 24 * 365)
                cores = _num(form, "cores", 1.0, 0.0, 1e6)
                mem = _num(form, "memory_gb", 0.0, 0.0, 1e7)
                result = calc(hours * 3600.0, cores, mem)
            except ValidationError as exc:
                errors = exc.messages
        summ = svc.green_summary()
        t = summ["totals"]
        charts = {
            "day": svgplot.columns([(d["name"], d["carbon_g"]) for d in summ["by_day"]], "Carbon per day (g CO2e)", " g"),
            "app": svgplot.bars([(a["name"], a["carbon_g"]) for a in summ["by_application"]], "Carbon per application", " g"),
        }
        return render_template("green.html", profile=profile, summ=summ, t=t, charts=charts, form=form, errors=errors,
                               result=result, fmt_energy=fmt_energy, fmt_carbon=fmt_carbon, fmt=GREEN_FORMAT,
                               default_ci=(profile.carbon_intensity_g_per_kwh == 700.0))

    @bp.route("/green/report", methods=["GET", "POST"])
    def green_report():
        ctx = {"report": None, "errors": [], "charts": {}, "fmt": GREEN_FORMAT, "profile": profile,
               "fmt_energy": fmt_energy, "fmt_carbon": fmt_carbon}
        if request.method == "POST":
            f = request.files.get("sacct")
            if not f:
                ctx["errors"] = ["choose a file produced by sacct (see the command above)"]
            else:
                text = f.read(UPLOAD_MAX_BYTES + 1).decode("utf-8", "replace")
                if len(text) > UPLOAD_MAX_BYTES:
                    ctx["errors"] = ["file is larger than 8 MB: restrict --starttime / --endtime"]
                else:
                    jobs = parse_sacct(text)
                    if not jobs:
                        ctx["errors"] = ["no job rows found: use `sacct -P` output with the columns listed above"]
                    else:
                        rep = carbon_report(jobs, cfg)
                        ctx["report"] = rep
                        ctx["charts"] = {
                            "day": svgplot.columns([(d["name"], d["carbon_g"]) for d in rep["by_day"]], "Carbon per day (g CO2e)", " g"),
                            "user": svgplot.bars([(u["name"], u["carbon_g"]) for u in rep["by_user"]], "Carbon per user", " g"),
                            "app": svgplot.bars([(a["name"], a["carbon_g"]) for a in rep["by_application"]], "Carbon per application", " g")}
        return render_template("green_report.html", **ctx)

    @bp.post("/green/report.csv")
    def green_report_csv():
        f = request.files.get("sacct")
        if not f:
            raise ValidationError(["choose a file produced by sacct"])
        text = f.read(UPLOAD_MAX_BYTES + 1).decode("utf-8", "replace")
        jobs = parse_sacct(text[:UPLOAD_MAX_BYTES])
        if not jobs:
            raise ValidationError(["no job rows found"])
        return Response(report_csv(carbon_report(jobs, cfg)), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=carbon_per_user_day.csv"})

    # ------------------------------------------------------------------ JSON API
    def body() -> dict:
        if not request.is_json:
            raise ValidationError(["Content-Type must be application/json"])
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            raise ValidationError(["request body must be a JSON object"])
        return d

    @bp.get("/api/v2/green/profile")
    def api_profile():
        return jsonify(profile=profile.as_dict())

    @bp.post("/api/v2/green/estimate")
    def api_estimate():
        d = body()
        try:
            rt, cores, mem = (float(d.get(k, 0)) for k in ("runtime_sec", "cores", "memory_gb"))
        except (TypeError, ValueError):
            raise ValidationError(["runtime_sec, cores and memory_gb must be numbers"]) from None
        if not all(0 <= v < 1e12 for v in (rt, cores, mem)):
            raise ValidationError(["runtime_sec, cores and memory_gb must be non-negative numbers"])
        return jsonify(calc(rt, cores, mem))

    @bp.get("/api/v2/green/summary")
    def api_summary():
        return jsonify(summary=svc.green_summary())

    @bp.post("/api/v2/green/report")
    def api_report():
        d = body()
        jobs = parse_sacct(str(d.get("sacct", "")))
        if not jobs:
            return jsonify(error="no job rows found"), 400
        rep = carbon_report(jobs, cfg)
        rep.pop("by_user_day", None)
        return jsonify(report=rep)

    app.register_blueprint(bp)

