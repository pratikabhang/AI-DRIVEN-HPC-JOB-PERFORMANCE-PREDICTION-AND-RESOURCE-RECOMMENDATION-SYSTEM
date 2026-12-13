"""Carbon footprint (Green Algorithms method): formula on hand-calculated values, profiles, SLURM-history accounting,
advisor integration (greenest goal), job tracking, CLI and dashboard."""
import csv
import io
import json

import pytest

from hpcadvisor.config import Hardware
from hpcadvisor.generic.appspec import AppSpec
from hpcadvisor.generic.history import GREEN_FORMAT, parse_sacct
from hpcadvisor.generic.service import GenericService
from hpcadvisor.green import (MEM_POWER_W_PER_GB, GreenProfile, equivalences, estimate, fmt_carbon, fmt_energy,
                              profile_for)
from hpcadvisor.green.accounting import carbon_report, report_csv
from hpcadvisor.green.core import GreenConfigError

P = GreenProfile(tdp_per_core_w=10.0, mem_power_w_per_gb=0.5, pue=2.0, carbon_intensity_g_per_kwh=500.0)


# ---------------------------------------------------------------- the formula
def test_formula_matches_hand_calculation():
    # 2 h, 4 cores, 8 GB: (4*10 + 8*0.5) W = 44 W; x2 h = 88 Wh; x PUE 2 = 176 Wh = 0.176 kWh; x 500 g/kWh = 88 g
    f = estimate(7200, 4, 8, P)
    assert f.cores_kwh == pytest.approx(0.160) and f.memory_kwh == pytest.approx(0.016)
    assert f.energy_kwh == pytest.approx(0.176) and f.carbon_g == pytest.approx(88.0)


def test_published_constants_and_usage_factor():
    assert MEM_POWER_W_PER_GB == 0.3725
    full, half = estimate(3600, 8, 0, P, 1.0), estimate(3600, 8, 0, P, 0.5)
    assert half.energy_kwh == pytest.approx(full.energy_kwh / 2)
    assert estimate(3600, 8, 0, P, 5.0).usage == 1.0          # clipped
    assert estimate(0, 8, 8, P).carbon_g == 0.0
    assert estimate(None, None, None, P).energy_kwh == 0.0 and estimate(-5, -1, -1, P).energy_kwh == 0.0


def test_estimate_is_linear_in_runtime_and_cores():
    a, b = estimate(100, 2, 4, P), estimate(300, 2, 4, P)
    assert b.carbon_g == pytest.approx(3 * a.carbon_g)
    assert estimate(100, 6, 0, P).carbon_g == pytest.approx(3 * estimate(100, 2, 0, P).carbon_g)


def test_equivalences_and_formatting():
    eq = equivalences(1700.0, GreenProfile())
    assert eq["car_km"] == pytest.approx(10.0) and eq["tree_months"] == pytest.approx(1700 / 917)
    assert fmt_carbon(0) == "0 g" and fmt_carbon(2500) == "2.5 kg" and fmt_carbon(0.5) == "500 mg" and fmt_carbon(None) == "-"
    assert fmt_energy(0.5) == "500 Wh" and fmt_energy(2.0) == "2 kWh" and fmt_energy(None) == "-"


# ---------------------------------------------------------------- profiles and configuration
def test_default_profile_loads_from_shipped_config(cfg):
    p = profile_for(cfg)
    assert p.tdp_per_core_w == 12.0 and p.mem_power_w_per_gb == 0.3725 and p.pue >= 1.0 and p.cpu_usage == "full"


def test_missing_green_section_uses_defaults(cfg):
    data = {k: v for k, v in cfg.data.items() if k != "green"}
    from hpcadvisor.config import Config
    assert profile_for(Config(data, cfg.root)).tdp_per_core_w == 12.0


def test_partition_profile_overrides_and_inherits(cfg):
    c = cfg.override(green={"pue": 1.5, "partitions": {"gpu": {"tdp_per_core_w": 20.0}}})
    base, gpu = profile_for(c), profile_for(c, "gpu")
    assert base.tdp_per_core_w == 12.0 and gpu.tdp_per_core_w == 20.0 and gpu.pue == 1.5 and gpu.name == "gpu"
    assert profile_for(c, "unknown-partition").tdp_per_core_w == 12.0


@pytest.mark.parametrize("bad", [{"pue": 0.9}, {"tdp_per_core_w": 0}, {"tdp_per_core_w": "abc"},
                                 {"carbon_intensity_g_per_kwh": -1}, {"cpu_usage": "half"}, {"mem_power_w_per_gb": -1},
                                 {"pue": float("nan")}])
def test_invalid_green_settings_are_rejected(cfg, bad):
    with pytest.raises(GreenConfigError):
        profile_for(cfg.override(green=bad))


def test_equivalence_factors_are_configurable(cfg):
    p = profile_for(cfg.override(green={"equivalences": {"car_g_per_km": 100.0}}))
    assert equivalences(1000, p)["car_km"] == pytest.approx(10.0)


# ---------------------------------------------------------------- SLURM history accounting
HEADER = GREEN_FORMAT.replace(",", "|")
SACCT = "\n".join([
    HEADER,
    # JobID|JobName|User|Partition|AllocCPUS|ReqMem|NNodes|Elapsed|Timelimit|State|MaxRSS|TotalCPU|Start
    "1|sim_1|alice|compute|4|2Gn|1|01:00:00|02:00:00|COMPLETED||03:30:00|2026-10-01T08:00:00",
    "1.batch|batch||compute|4||1|01:00:00||COMPLETED|1000000K|03:30:00|2026-10-01T08:00:00",
    "2|sim_2|alice|compute|8|1Gc|2|00:30:00|01:00:00|TIMEOUT|||2026-10-01T10:00:00",
    "3|train|bob|compute|2|4Gn|1|02:00:00|04:00:00|FAILED|||2026-10-02T09:00:00",
    "4|wait|bob|compute|2|4Gn|1|00:00:00|04:00:00|PENDING|||Unknown",
    "5|nodate|carol|compute|1|1Gn|1|00:10:00|01:00:00|COMPLETED|||Unknown",
])


def test_parse_keeps_start_day_and_is_backward_compatible():
    jobs = {j["id"]: j for j in parse_sacct(SACCT)}
    assert jobs["1"]["start_day"] == "2026-10-01" and jobs["5"]["start_day"] is None
    old = "JobID|JobName|User|Partition|AllocCPUS|ReqMem|NNodes|Elapsed|Timelimit|State|MaxRSS|TotalCPU\n" \
          "9|x|u|p|2|1Gn|1|00:01:00|00:10:00|COMPLETED||00:01:00"
    assert parse_sacct(old)[0]["start_day"] is None


def test_report_totals_match_hand_calculation(cfg):
    rep = carbon_report(parse_sacct(SACCT), cfg, P)
    assert rep["n_jobs"] == 4 and rep["n_skipped"] == 1                       # PENDING job skipped
    # job1: 1h, 4c, 2GB            -> (40 + 1) W x 2 = 82 Wh
    # job2: .5h, 8c, 1G/core x 8c / 2 nodes = 4 GB/node x 2 nodes = 8 GB -> (80 + 4) W x .5 x 2 = 84 Wh
    # job3: 2h, 2c, 4GB            -> (20 + 2) W x 2h x 2 = 88 Wh ;  job5: 1/6 h, 1c, 1GB -> (10 + .5) x 1/6 x 2 = 3.5 Wh
    assert rep["totals"]["energy_kwh"] == pytest.approx((82 + 84 + 88 + 3.5) / 1000)
    assert rep["totals"]["carbon_g"] == pytest.approx(257.5 / 1000 * 500)
    assert rep["totals"]["failed_jobs"] == 2 and rep["totals"]["failed_carbon_g"] == pytest.approx((84 + 88) / 1000 * 500)
    assert rep["failed_share_pct"] == pytest.approx(100 * 172 / 257.5)
    users = {u["name"]: u for u in rep["by_user"]}
    assert users["alice"]["carbon_g"] == pytest.approx((82 + 84) / 1000 * 500) and users["bob"]["jobs"] == 1
    assert {a["name"] for a in rep["by_application"]} == {"sim", "train", "nodate"}


def test_per_day_aggregation_and_missing_dates(cfg):
    rep = carbon_report(parse_sacct(SACCT), cfg, P)
    days = {d["name"]: d for d in rep["by_day"]}
    assert set(days) == {"2026-10-01", "2026-10-02"} and days["2026-10-01"]["jobs"] == 2
    assert any("no start date" in n for n in rep["notes"])
    assert sum(d["carbon_g"] for d in rep["by_day"]) == pytest.approx(rep["totals"]["carbon_g"] - 3.5 / 1000 * 500)


def test_measured_cpu_usage_lowers_energy(cfg):
    full = carbon_report(parse_sacct(SACCT), cfg, P)["totals"]["energy_kwh"]
    meas = carbon_report(parse_sacct(SACCT), cfg, GreenProfile(10.0, 0.5, 2.0, 500.0, cpu_usage="measured"))["totals"]["energy_kwh"]
    assert meas < full           # job 1 used 3.5 h of CPU time on 4 cores x 1 h -> usage 87.5 %


def test_partition_profile_used_per_job(cfg):
    c = cfg.override(green={"tdp_per_core_w": 10.0, "mem_power_w_per_gb": 0.5, "pue": 2.0,
                            "carbon_intensity_g_per_kwh": 500.0, "partitions": {"compute": {"carbon_intensity_g_per_kwh": 1000.0}}})
    assert carbon_report(parse_sacct(SACCT), c)["totals"]["carbon_g"] == pytest.approx(257.5 / 1000 * 1000)


def test_empty_and_garbage_input_never_crash(cfg):
    assert carbon_report([], cfg)["totals"]["carbon_g"] == 0.0
    assert carbon_report(parse_sacct("not|a|sacct|file\nfoo"), cfg)["n_jobs"] == 0
    rep = carbon_report([{"state": "COMPLETED", "elapsed": 10.0}], cfg)       # sparse job dict
    assert rep["n_jobs"] == 1 and rep["totals"]["carbon_g"] >= 0


def test_csv_export_is_one_row_per_user_and_day_and_injection_safe(cfg):
    rep = carbon_report(parse_sacct(SACCT), cfg, P)
    rows = list(csv.DictReader(io.StringIO(report_csv(rep))))
    assert {(r["date"], r["user"]) for r in rows} == {("2026-10-01", "alice"), ("2026-10-02", "bob")}
    evil = carbon_report([{"state": "COMPLETED", "elapsed": 60.0, "cpus": 1, "user": "=cmd()", "start_day": "2026-10-03"}], cfg, P)
    assert list(csv.DictReader(io.StringIO(report_csv(evil))))[0]["user"] == "'=cmd()"


# ---------------------------------------------------------------- advisor integration
def _service(tmp_path, cfg_over=None):
    from conftest import make_cfg
    from test_generic import Law, spec_dict
    cfg = make_cfg(tmp_path).override(scheduler={"mode": "local"}, generic={"profile_max_runs": 120, "target_mape": 6.0,
                                                                              "min_runtime_sec": 0.001, "profile_time_limit_sec": 9999},
                                      **(cfg_over or {}))
    hw = Hardware("test-cpu", 8, 8, 16.0, 8, 14.0, False, False, False)
    svc = GenericService(cfg, hw, executor=Law(), sync=True)
    svc.registry.save(AppSpec.from_dict(spec_dict(profile_time_limit_sec=400), cfg, check_files=False))
    svc.profile("demo")
    return svc


@pytest.fixture(scope="module")
def gsvc(tmp_path_factory):
    return _service(tmp_path_factory.mktemp("green"))


def test_candidates_carry_energy_and_carbon(gsvc):
    r = gsvc.advise("demo", {"n": 3000, "steps": 200}, "fastest")
    for c in r["candidates"]:
        assert c["carbon_g"] >= 0 and c["energy_kwh"] >= 0 and c["carbon_lower_g"] <= c["carbon_g"] + 1e-12 <= c["carbon_upper_g"] + 1e-9
    b = r["best"]
    f = estimate(b["runtime"], b["workers"], b["mem_total_gb"], gsvc.green)
    assert b["carbon_g"] == pytest.approx(f.carbon_g) and b["energy_kwh"] == pytest.approx(f.energy_kwh)


def test_greenest_goal_minimises_carbon(gsvc):
    v = {"n": 3000, "steps": 200}
    g, f = gsvc.advise("demo", v, "greenest"), gsvc.advise("demo", v, "fastest")
    valid = [c for c in g["candidates"] if not c["excluded"]]
    assert g["best"]["carbon_g"] == pytest.approx(min(c["carbon_g"] for c in valid))
    assert g["best"]["carbon_g"] <= f["best"]["carbon_g"] + 1e-12 and "lowest estimated carbon" in g["explanation"]
    assert g["green"]["greenest"]["carbon_g"] == pytest.approx(g["best"]["carbon_g"]) and g["green"]["extra_vs_greenest_pct"] == pytest.approx(0.0)
    assert f["green"]["saving_vs_fastest_pct"] == pytest.approx(0.0)


def test_carbon_scales_with_carbon_intensity(gsvc, tmp_path):
    v = {"n": 2000, "steps": 100}
    base = gsvc.advise("demo", v, "balanced")["best"]
    dirty = gsvc.advisor.__class__(gsvc.cfg.override(green={"carbon_intensity_g_per_kwh": 1400.0}), gsvc.hw)
    spec, model = gsvc.spec("demo"), gsvc.model("demo")
    d = dirty.recommend(spec, model, v, "balanced")["best"]
    assert d["energy_kwh"] == pytest.approx(base["energy_kwh"]) and d["carbon_g"] == pytest.approx(2 * base["carbon_g"])


def test_invalid_goal_still_rejected(gsvc):
    with pytest.raises(ValueError, match="greenest"):
        gsvc.advise("demo", {"n": 500, "steps": 20}, "bogus")


def test_job_footprint_predicted_vs_actual_and_summary(gsvc):
    job = gsvc.submit("demo", {"n": 1500, "steps": 100}, 1, 4)
    assert job["finished"]
    g = gsvc.job_green(job, gsvc.store.get_prediction(job["prediction_id"]))
    assert g["actual"]["carbon_g"] > 0 and g["predicted"]["carbon_g"] > 0 and g["error_pct"] is not None
    s = gsvc.green_summary()
    assert s["totals"]["jobs"] >= 1 and s["totals"]["carbon_g"] >= g["actual"]["carbon_g"] - 1e-12
    assert s["by_application"][0]["name"] == "demo"


def test_timeout_job_counts_full_time_limit(gsvc):
    from hpcadvisor.green.jobs import actual_runtime, summarize
    j = {"finished": 1, "status": "TIMEOUT", "state": "TIMEOUT", "time_limit_sec": 600.0, "actual_runtime": None,
         "ranks": 1, "threads": 2, "nodes": 1, "mem_gb": 1.0, "app": "x", "ts": "2026-10-05T10:00:00Z"}
    assert actual_runtime(j) == 600.0
    s = summarize([j, {**j, "status": "OUT_OF_MEMORY", "state": "OUT_OF_MEMORY", "time_limit_sec": None}], gsvc.green)
    assert s["totals"]["jobs"] == 1 and s["totals"]["failed_jobs"] == 1 and s["notes"]


# ---------------------------------------------------------------- legacy matmul advisor
def test_legacy_recommender_reports_carbon(models_cfg, hw):
    from hpcadvisor.predict import Predictor
    from hpcadvisor.recommend import recommend
    pr = Predictor(models_cfg, hw)
    g = recommend(pr, "matmul_omp", 4000, models_cfg, hw, goal="greenest")
    f = recommend(pr, "matmul_omp", 4000, models_cfg, hw, goal="fastest")
    assert g["valid"] and g["best"]["carbon_g"] <= f["best"]["carbon_g"] + 1e-12 and g["green"]["carbon_g"] == g["best"]["carbon_g"]
    assert all("carbon_g" in c for c in g["candidates"])
    json.dumps(g)                      # stays JSON-serialisable (it is stored in the database)


# ---------------------------------------------------------------- dashboard, API, CLI
@pytest.fixture
def client(gsvc):
    from hpcadvisor.web.app import create_app
    app = create_app(gsvc.cfg, hw=gsvc.hw, sync_local=True)
    app.config["TESTING"] = True
    c = app.test_client()
    with c.session_transaction() as s:
        s["csrf"] = "tok"
    return c


def test_green_pages_render(client):
    h = client.get("/green").get_data(as_text=True)
    assert "Green computing" in h and "PLACEHOLDER" not in h and "placeholder value" in h and "Footprint calculator" in h
    r = client.post("/green", data={"csrf_token": "tok", "runtime_h": "2", "cores": "4", "memory_gb": "8"})
    assert r.status_code == 200 and "CO2e" in r.get_data(as_text=True)
    bad = client.post("/green", data={"csrf_token": "tok", "runtime_h": "abc", "cores": "4", "memory_gb": "8"})
    assert bad.status_code == 200 and "not a number" in bad.get_data(as_text=True)
    assert client.post("/green", data={"runtime_h": "1"}).status_code == 400                       # CSRF
    assert client.get("/green/report").status_code == 200
    assert client.get("/gjobs").status_code == 200 and "CO2e g" in client.get("/gjobs").get_data(as_text=True)


def test_green_report_upload_and_csv(client):
    data = {"csrf_token": "tok", "sacct": (io.BytesIO(SACCT.encode()), "sacct.csv")}
    r = client.post("/green/report", data=data, content_type="multipart/form-data")
    h = r.get_data(as_text=True)
    assert r.status_code == 200 and "finished jobs" in h and "alice" in h and "<svg" in h
    c = client.post("/green/report.csv", data={"csrf_token": "tok", "sacct": (io.BytesIO(SACCT.encode()), "s.csv")},
                    content_type="multipart/form-data")
    assert c.status_code == 200 and c.mimetype == "text/csv" and "alice" in c.get_data(as_text=True)
    empty = client.post("/green/report", data={"csrf_token": "tok", "sacct": (io.BytesIO(b"nothing"), "x")},
                        content_type="multipart/form-data")
    assert "no job rows found" in empty.get_data(as_text=True)
    assert client.post("/green/report", data={"csrf_token": "tok"}, content_type="multipart/form-data").status_code == 200


def test_green_api(client):
    e = client.post("/api/v2/green/estimate", json={"runtime_sec": 3600, "cores": 8, "memory_gb": 16})
    j = e.get_json()
    assert e.status_code == 200 and j["energy_kwh"] > 0 and j["carbon_g"] == pytest.approx(j["energy_kwh"] * client.get("/api/v2/green/profile").get_json()["profile"]["carbon_intensity_g_per_kwh"])
    assert client.post("/api/v2/green/estimate", json={"runtime_sec": -1, "cores": 1, "memory_gb": 1}).status_code == 400
    assert client.post("/api/v2/green/estimate", json={"runtime_sec": "x"}).status_code == 400
    assert client.post("/api/v2/green/estimate", data="x", content_type="text/plain").status_code == 400
    assert client.get("/api/v2/green/summary").status_code == 200
    r = client.post("/api/v2/green/report", json={"sacct": SACCT})
    assert r.status_code == 200 and r.get_json()["report"]["n_jobs"] == 4
    assert client.post("/api/v2/green/report", json={"sacct": "zzz"}).status_code == 400


def test_advisor_page_and_api_show_carbon(client):
    h = client.post("/apps/demo/advisor", data={"csrf_token": "tok", "v_n": "2500", "v_steps": "120", "goal": "greenest"}).get_data(as_text=True)
    assert "Carbon footprint" in h and "CO2e g" in h
    j = client.post("/api/v2/apps/demo/predict", json={"values": {"n": 2000, "steps": 50}, "goal": "greenest"}).get_json()
    assert j["best"]["carbon_g"] > 0 and j["green"]["greenest"]["workers"] >= 1


def test_csp_safe_no_inline_styles_in_green_pages(client):
    for url in ("/green", "/green/report"):
        assert " style=" not in client.get(url).get_data(as_text=True)


def test_cli_green_commands(tmp_path):
    import subprocess
    import sys
    import os
    env = {**os.environ, "PYTHONPATH": str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src")}
    f = tmp_path / "s.csv"
    f.write_text(SACCT)
    out = tmp_path / "o.csv"
    run = lambda *a: subprocess.run([sys.executable, "-m", "hpcadvisor.cli", *a], capture_output=True, text=True, env=env)  # noqa: E731
    r = run("green", "report", str(f), "--csv", str(out))
    assert r.returncode == 0 and "per user" in r.stdout and "alice" in r.stdout and "date,user" in out.read_text()
    r = run("green", "estimate", "--runtime", "3600", "--cores", "4", "--mem", "8")
    assert r.returncode == 0 and "CO2e" in r.stdout
    assert run("green", "estimate", "--runtime", "x", "--cores", "1").returncode == 2
    assert run("green", "report", str(tmp_path / "missing.csv")).returncode == 2
    assert run("green", "info").returncode == 0
