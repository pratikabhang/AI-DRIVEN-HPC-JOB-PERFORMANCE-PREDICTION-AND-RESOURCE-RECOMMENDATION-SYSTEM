"""Any-application subsystem: spec validation/security, script generation, learning on KNOWN scaling laws (fake
executor, no timing noise), calibrated intervals, recommendation, job tracking, history analysis and the dashboard."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hpcadvisor.generic.appspec import AppRegistry, AppSpec
from hpcadvisor.generic.doe import resource_space, sample_configs
from hpcadvisor.generic.executor import LocalExecutor, RunResult, extract_runtime
from hpcadvisor.generic.history import analyse, parse_sacct
from hpcadvisor.generic.modeling import ModelError
from hpcadvisor.generic.scriptgen import GenericJob, render_generic_script
from hpcadvisor.generic.service import GenericService
from hpcadvisor.slurm import SlurmError
from hpcadvisor.validation import ValidationError

ROOT = Path(__file__).resolve().parents[1]


def spec_dict(**kw):
    d = {"name": "demo", "command": ["build/examples/stencil2d", "{n}", "{steps}"], "parallelism": "openmp",
         "params": [{"name": "n", "kind": "int", "min": 100, "max": 4000, "scale": "log"},
                    {"name": "steps", "kind": "int", "min": 10, "max": 500, "scale": "log"}],
         "runtime_regex": "ELAPSED_SEC=([0-9.eE+-]+)"}
    d.update(kw)
    return d


@pytest.fixture
def gcfg(cfg, tmp_path):
    return cfg.override(scheduler={"mode": "local"}, generic={"profile_max_runs": 90, "min_runs_to_train": 10, "target_mape": 8.0,
                                                              "min_runtime_sec": 0.001})


class Law:
    """Ground truth: T = c n^1.5 steps / threads^0.85 * noise ; RSS = 0.04 + 6e-9 n^2 (GB)."""
    mode = "fake"

    def __init__(self, noise=0.03, seed=3):
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    @staticmethod
    def truth(v, ranks, threads):
        return 2e-6 * v["n"] ** 1.5 * v["steps"] / threads ** 0.85 + 0.002

    def run(self, spec, values, ranks=1, threads=1, time_limit_sec=None, **kw):
        t = self.truth(values, ranks, threads) * math.exp(self.rng.normal(0, self.noise))
        if t > (time_limit_sec or 1e9):
            return RunResult("TIMEOUT")
        return RunResult("SUCCESS", t, 0.04 + 6e-9 * values["n"] ** 2, 0, t, None, "fake")


# ---------------------------------------------------------------- specification and security
def test_valid_spec_and_argv(cfg):
    s = AppSpec.from_dict(spec_dict(), cfg, check_files=False)
    argv = s.build_argv({"n": 500, "steps": 20}, 1, 4, cfg)
    assert argv[1:] == ["500", "20"] and argv[0].endswith("build/examples/stencil2d")


@pytest.mark.parametrize("bad", [
    {"command": ["bash", "-c", "{n}"]},                                   # shells refused
    {"command": "stencil2d {n}"},                                         # shell line instead of token list
    {"command": ["x", "{n}", "{unknown}"]},                               # unknown placeholder
    {"params": [{"name": "n", "kind": "int", "min": 1, "max": 5}]},       # 'steps' placeholder has no param / unused n
    {"name": "Bad Name"},
    {"runtime_regex": "(unclosed"},
    {"runtime_regex": "no group"},
    {"parallelism": "gpu"},
    {"env": {"LD_PRELOAD": "/tmp/x;rm"}},
    {"modules": ["x; rm -rf /"]},
])
def test_invalid_specs_rejected(cfg, bad):
    with pytest.raises(ValidationError):
        AppSpec.from_dict(spec_dict(**bad), cfg, check_files=False)


def test_executable_must_exist_and_be_allowed(cfg, tmp_path):
    with pytest.raises(ValidationError, match="not found"):
        AppSpec.from_dict(spec_dict(command=["build/examples/does_not_exist", "{n}", "{steps}"]), cfg)
    with pytest.raises(ValidationError):
        AppSpec.from_dict(spec_dict(command=["sh", "{n}", "{steps}"]), cfg)


@pytest.mark.parametrize("val", ["1; rm -rf /", "$(id)", "NaN", "inf", True, "", None, 3.5, -1, 10 ** 9])
def test_values_are_validated_before_substitution(cfg, val):
    s = AppSpec.from_dict(spec_dict(), cfg, check_files=False)
    with pytest.raises(ValidationError):
        s.validate_values({"n": val, "steps": 10})


def test_unknown_input_rejected(cfg):
    s = AppSpec.from_dict(spec_dict(), cfg, check_files=False)
    with pytest.raises(ValidationError, match="unknown"):
        s.validate_values({"n": 200, "steps": 20, "evil": 1})


def test_registry_roundtrip_and_versioning(cfg):
    reg = AppRegistry(cfg)
    s = AppSpec.from_dict(spec_dict(), cfg, check_files=False)
    reg.save(s)
    assert reg.get("demo").version == 1
    reg.save(AppSpec.from_dict(spec_dict(description="changed"), cfg, check_files=False))
    assert reg.get("demo").version == 2 and reg.names() == ["demo"]
    with pytest.raises(ValidationError):
        reg.get("../etc/passwd")


def test_web_registration_off_by_default(gcfg, hw):
    svc = GenericService(gcfg, hw, executor=Law(), sync=True)
    with pytest.raises(ValidationError, match="disabled"):
        svc.register(spec_dict(), from_web=True)


# ---------------------------------------------------------------- scripts
def test_generated_scripts(gcfg, hw):
    s = AppSpec.from_dict(spec_dict(), gcfg, check_files=False)
    t = render_generic_script(s, {"n": 500, "steps": 20}, GenericJob(1, 4, 1, 2.0, 300), gcfg)
    assert "#SBATCH --cpus-per-task=4" in t and "OMP_NUM_THREADS=4" in t and "--ntasks=1" in t and "--nodes" not in t
    m = AppSpec.from_dict(spec_dict(parallelism="mpi", command=["build/examples/stencil2d", "{n}", "{steps}"]), gcfg, check_files=False)
    t = render_generic_script(m, {"n": 500, "steps": 20}, GenericJob(8, 1, 2, 3.0, 300, 4), gcfg)
    assert "#SBATCH --nodes=2" in t and "#SBATCH --ntasks=8" in t and "--ntasks-per-node=4" in t and "mpirun" in t and "-np \"$SLURM_NTASKS\" $TIMECMD" in t
    t = render_generic_script(s, {"n": 500, "steps": 20}, GenericJob(1, 2, 1, 1.0, 100, soft_time_limit_sec=2.5), gcfg)
    assert "timeout -s TERM -k 5 2.500s" in t and "SOFTLIMIT,TIMEOUT" in t and t.rstrip().endswith('exit "$rc"')


def test_script_rejects_bad_numbers(gcfg):
    s = AppSpec.from_dict(spec_dict(), gcfg, check_files=False)
    for job in (GenericJob(0, 1), GenericJob(1, 1, 0), GenericJob(1, 1, 1, float("nan"))):
        with pytest.raises(SlurmError):
            render_generic_script(s, {"n": 500, "steps": 20}, job, gcfg)


def test_runtime_regex_takes_last_match(gcfg):
    s = AppSpec.from_dict(spec_dict(), gcfg, check_files=False)
    assert extract_runtime(s, "ELAPSED_SEC=1.5\nnoise\nELAPSED_SEC=2.5\n") == 2.5
    assert extract_runtime(s, "nothing") is None


# ---------------------------------------------------------------- learning on known laws
@pytest.fixture(scope="module")
def gtrained(tmp_path_factory):
    from conftest import make_cfg
    from hpcadvisor.config import Hardware
    root = tmp_path_factory.mktemp("gen")
    cfg = make_cfg(root).override(scheduler={"mode": "local"}, generic={"profile_max_runs": 120, "target_mape": 6.0,
                                                                         "min_runtime_sec": 0.001, "profile_time_limit_sec": 9999})
    hw = Hardware("test-cpu", 8, 8, 16.0, 8, 14.0, False, False, False)
    svc = GenericService(cfg, hw, executor=Law(), sync=True)
    spec = AppSpec.from_dict(spec_dict(profile_time_limit_sec=400), cfg, check_files=False)
    svc.registry.save(spec)
    cid = svc.profile("demo")
    return svc, spec, cid


def test_campaign_reaches_accuracy_with_few_runs(gtrained):
    svc, spec, cid = gtrained
    c = svc.store.campaign(cid)
    m = svc.model("demo").metrics
    assert c["state"] == "done" and m["cv_mape"] < 8 and svc.store.count_runs("demo")["SUCCESS"] <= 150
    assert m["algo"] in ("powerlaw", "powerlaw_x", "hybrid", "hybrid_x", "quad")     # physics-shaped model wins


def test_accuracy_on_unseen_configurations(gtrained):
    svc, spec, _ = gtrained
    model = svc.model("demo")
    rng = np.random.default_rng(99)  # noqa: F841
    errs, inside = [], 0  # noqa: F841
    cfgs = sample_configs(spec, resource_space(spec, svc.hw), 150, seed=123)
    for c in cfgs:
        p = model.predict(c["params"], c["ranks"], c["threads"], 1, svc.hw.cores_per_node)
        truth = Law.truth(c["params"], c["ranks"], c["threads"])
        errs.append(abs(p["runtime"] - truth) / truth)
        inside += p["lower"] <= truth <= p["upper"]
    assert np.mean(errs) < 0.08                      # mean error on configurations never profiled
    assert inside / len(cfgs) >= 0.85                # 90% intervals are honest


def test_isolated_queries_get_lower_confidence_and_wider_intervals(gtrained):
    svc, spec, _ = gtrained
    model = svc.model("demo")
    seen = svc.store.runs("demo", "SUCCESS")[5]                       # a configuration that was actually profiled
    covered = model.predict(seen["params"], seen["ranks"], seen["threads"], 1, 8)
    assert not covered["warnings"] and covered["confidence"] in ("high", "medium")
    corner = model.predict({"n": 4000, "steps": 500}, 1, 1, 1, 8)    # expensive corner the cost-aware campaign avoided
    assert corner["novelty"] > covered["novelty"]
    width = lambda p: math.log(p["upper"] / p["lower"])  # noqa: E731
    assert width(corner) >= width(covered)
    with pytest.raises(ValidationError):
        model.predict({"n": 40000, "steps": 500}, 1, 1, 1, 8)         # beyond the DECLARED range is refused outright


def test_memory_model(gtrained):
    svc, spec, _ = gtrained
    p = svc.model("demo").predict({"n": 2000, "steps": 50}, 1, 2, 1, 8)
    truth = 0.04 + 6e-9 * 2000 ** 2
    assert abs(p["rss_gb"] - truth) / truth < 0.25 and p["rss_upper_gb"] > p["rss_gb"]


def test_recommendation_is_constrained_and_explained(gtrained):
    svc, spec, _ = gtrained
    r = svc.advise("demo", {"n": 3000, "steps": 200}, "fastest")
    b = r["best"]
    assert r["valid"] and b["workers"] <= svc.hw.max_cores and b["risk"] <= 0.10 and b["mem_per_node_gb"] >= b["mem_need_gb"]
    assert b["wall_sec"] >= 1.5 * b["runtime"] and b["wall_sec"] % 60 == 0
    cheap = svc.advise("demo", {"n": 3000, "steps": 200}, "cheapest")["best"]
    assert cheap["cost_core_sec"] <= b["cost_core_sec"] + 1e-9
    none = svc.advise("demo", {"n": 3000, "steps": 200}, "fastest", deadline_sec=0.0001)
    assert not none["valid"] and "NO VALID" in none["explanation"]


def test_unprofiled_application_is_refused(gcfg, hw):
    svc = GenericService(gcfg, hw, executor=Law(), sync=True)
    svc.registry.save(AppSpec.from_dict(spec_dict(), gcfg, check_files=False))
    with pytest.raises(ModelError, match="Profile"):
        svc.advise("demo", {"n": 500, "steps": 20})


def test_job_tracking_compares_prediction_with_actual(gtrained):
    svc, spec, _ = gtrained
    job = svc.submit("demo", {"n": 1500, "steps": 100}, 1, 4)
    assert job["finished"] and job["status"] == "SUCCESS" and job["error_pct"] is not None and job["error_pct"] < 25
    pr = svc.store.get_prediction(job["prediction_id"])
    assert pr["runtime_pred"] > 0
    with svc.store.conn() as c:
        with pytest.raises(Exception, match="immutable"):
            c.execute("UPDATE predictions SET runtime_pred=1 WHERE id=?", (pr["id"],))


def test_gated_retraining_keeps_better_model(gtrained):
    svc, spec, _ = gtrained
    v1 = svc.store.active_model("demo")["version"]
    for _ in range(4):
        svc.submit("demo", {"n": 900, "steps": 60}, 1, 2)
    r = svc.train("demo", "auto")
    assert "promoted" in r["note"] or "kept" in r["note"] or "candidate" in r["note"]
    assert svc.store.active_model("demo")["version"] >= v1


def test_oversized_request_rejected(gtrained):
    svc, spec, _ = gtrained
    with pytest.raises(ValidationError):
        svc.submit("demo", {"n": 500, "steps": 20}, 1, 999)


# ---------------------------------------------------------------- real programs (needs the example binaries)
@pytest.mark.skipif(not (ROOT / "build/examples/montecarlo_pi").exists(), reason="run `make examples` first")
def test_real_application_end_to_end(gcfg, hw):
    cfg = gcfg.override(generic={"profile_max_runs": 16, "min_runs_to_train": 8, "min_runtime_sec": 0.005, "target_mape": 15.0, "profile_reps": 2})
    svc = GenericService(cfg, hw, sync=True)
    d = json.loads((ROOT / "examples/specs/montecarlo_pi.json").read_text())
    d["params"][0].update(min=5, max=200)
    d["profile_time_limit_sec"] = 20
    svc.register(d)
    cid = svc.profile("montecarlo_pi")  # noqa: F841
    assert svc.store.count_runs("montecarlo_pi")["SUCCESS"] >= 8
    r = svc.advise("montecarlo_pi", {"millions": 60})
    assert r["valid"]
    job = svc.submit("montecarlo_pi", {"millions": 60}, 1, 1)
    assert job["status"] == "SUCCESS" and job["actual_runtime"] > 0


def test_local_executor_classifies_failures(gcfg, hw, tmp_path):
    prog = tmp_path / "fail.sh"
    prog.write_text("#!/usr/bin/env python3\nimport sys\nprint('allocation failed'); sys.exit(3)\n")
    prog.chmod(0o755)
    s = AppSpec.from_dict(spec_dict(name="failer", command=[str(prog), "{n}"], params=[spec_dict()["params"][0]],
                                    runtime_regex=""), gcfg, check_files=False)
    r = LocalExecutor(gcfg, hw).run(s, {"n": 200}, 1, 1, time_limit_sec=10)
    assert r.status == "OUT_OF_MEMORY"
    slow = tmp_path / "slow.py"
    slow.write_text("#!/usr/bin/env python3\nimport time; time.sleep(30)\n")
    slow.chmod(0o755)
    s2 = AppSpec.from_dict(spec_dict(name="slow", command=[str(slow), "{n}"], params=[spec_dict()["params"][0]], runtime_regex=""), gcfg, check_files=False)
    assert LocalExecutor(gcfg, hw).run(s2, {"n": 200}, 1, 1, time_limit_sec=0.5).status == "TIMEOUT"


# ---------------------------------------------------------------- SLURM history
SACCT = """JobID|JobName|User|Partition|AllocCPUS|ReqMem|NNodes|Elapsed|Timelimit|State|MaxRSS|TotalCPU
1|sim_001|ann|batch|16|64G|1|01:00:00|10:00:00|COMPLETED||14:00:00
1.batch|batch||| |||01:00:00||COMPLETED|3000000K|14:00:00
2|sim_002|ann|batch|16|64G|1|01:10:00|10:00:00|COMPLETED||16:00:00
2.batch|batch|||||||01:10:00||COMPLETED|3200000K|
3|sim_003|ann|batch|16|64G|1|00:55:00|10:00:00|COMPLETED||13:00:00
4|sim_004|ann|batch|16|64G|1|01:05:00|10:00:00|COMPLETED||15:00:00
5|sim_005|ann|batch|16|64G|1|00:58:00|10:00:00|COMPLETED||14:00:00
6|sim_006|ann|batch|16|64G|1|00:59:00|10:00:00|COMPLETED||14:00:00
7|train_1|bob|gpu|8|8G|1|02:00:00|02:00:00|TIMEOUT||
8|train_2|bob|gpu|8|8G|1|00:10:00|02:00:00|OUT_OF_MEMORY||
"""


def test_history_analysis():
    jobs = parse_sacct(SACCT)
    assert len(jobs) == 8 and next(j for j in jobs if j["id"] == "1")["max_rss_gb"] == pytest.approx(3000000 / 1024 ** 2)
    rep = analyse(jobs, min_jobs=5)
    sim = next(a for a in rep["applications"] if a["name"] == "sim")
    assert sim["jobs"] == 6 and any("Time limit is oversized" in s for s in sim["suggestions"])
    assert any("Memory is oversized" in s for s in sim["suggestions"])
    tr = next(a for a in rep["applications"] if a["name"] == "train")
    assert tr["timeouts"] == 1 and tr["oom"] == 1 and rep["states"]["TIMEOUT"] == 1


# ---------------------------------------------------------------- dashboard
def test_dashboard_pages_and_api(gtrained, gcfg):
    from hpcadvisor.web.app import create_app
    svc, spec, _ = gtrained
    app = create_app(svc.cfg, hw=svc.hw, sync_local=True, generic_executor=Law())
    app.config["TESTING"] = True
    c = app.test_client()
    # the new app instance has its own (empty) store paths from the same cfg -> shares the trained DB
    html = c.get("/apps").get_data(as_text=True)
    assert "demo" in html and "median error" in html
    page = c.get("/apps/demo").get_data(as_text=True)
    assert "Model comparison" in page and "<svg" in page
    with c.session_transaction() as s:
        s["csrf"] = "tok"
    r = c.post("/apps/demo/advisor", data={"csrf_token": "tok", "v_n": "2500", "v_steps": "120", "goal": "balanced"})
    h = r.get_data(as_text=True)
    assert r.status_code == 200 and "Generated SLURM script" in h and "Submit this job" in h and "#SBATCH" in h
    assert c.post("/apps/demo/advisor", data={"v_n": "2500", "v_steps": "120"}).status_code == 400      # CSRF
    bad = c.post("/apps/demo/advisor", data={"csrf_token": "tok", "v_n": "9999999", "v_steps": "1"}).get_data(as_text=True)
    assert "above the allowed maximum" in bad
    j = c.post("/api/v2/apps/demo/predict", json={"values": {"n": 2000, "steps": 50}, "goal": "fastest"})
    assert j.status_code == 200 and j.get_json()["best"]["workers"] >= 1
    assert c.post("/api/v2/apps/demo/predict", data="x", content_type="text/plain").status_code == 400
    assert c.get("/api/v2/apps").get_json()["apps"][0]["model"]["n_rows"] > 10
    s = c.post("/apps/demo/submit", data={"csrf_token": "tok", "v_n": "800", "v_steps": "40", "ranks": "1", "threads": "2"})
    assert s.status_code == 302 and "/gjobs/" in s.headers["Location"]
    assert "Prediction (stored" in c.get(s.headers["Location"]).get_data(as_text=True)
    assert c.get("/apps/nope").status_code == 404 and c.get("/apps/..%2Fx").status_code in (404, 400)
    assert c.get("/apps/new").status_code == 200 and c.post("/apps/new", data={"csrf_token": "tok", "name": "zz"}).status_code in (200, 400)


def test_history_upload_page(gcfg, hw):
    from hpcadvisor.web.app import create_app
    app = create_app(gcfg, hw=hw, sync_local=True)
    app.config["TESTING"] = True
    c = app.test_client()
    with c.session_transaction() as s:
        s["csrf"] = "tok"
    import io
    r = c.post("/history-report", data={"csrf_token": "tok", "sacct": (io.BytesIO(SACCT.encode()), "sacct.csv")},
               content_type="multipart/form-data")
    assert r.status_code == 200 and "core-hours" in r.get_data(as_text=True) and "oversized" in r.get_data(as_text=True)
