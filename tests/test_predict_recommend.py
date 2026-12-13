import pytest

from hpcadvisor.predict import Predictor
from hpcadvisor.recommend import recommend, wall_time_sec
from hpcadvisor.validation import ValidationError, Workload


def wl(app="matmul_omp", n=2000, cores=2, mem=2.0, tl=None):
    th, pr = (cores, 1) if app == "matmul_omp" else (1, cores) if app == "matmul_mpi" else (1, 1)
    return Workload(app, n, cores if app != "matmul_seq" else 1, th, pr, mem, 0, tl)


def test_fallback_when_no_models_is_labelled(cfg, hw):
    p = Predictor(cfg, hw).predict(wl())
    assert p["source"] == "fallback" and p["risk_source"] == "heuristic"
    assert any("FALLBACK" in w for w in p["warnings"]) and any("HEURISTIC" in w for w in p["warnings"])


def test_memory_far_below_need_is_high_risk(cfg, hw):  # TC-09
    p = Predictor(cfg, hw).predict(wl(n=4000, mem=0.05))
    assert p["risk_level"] == "HIGH" and p["mem_ratio"] < 1


def test_short_time_limit_is_high_risk_heuristic(cfg, hw):
    pr = Predictor(cfg, hw)
    t = pr.predict(wl(n=3000, cores=1))["runtime_sec"]
    assert pr.predict(wl(n=3000, cores=1, mem=4, tl=t * 0.3))["risk_level"] == "HIGH"
    assert pr.predict(wl(n=3000, cores=1, mem=4, tl=t * 3))["risk_level"] == "LOW"


def test_trained_models_are_used_and_labelled(models_cfg, hw):
    pr = Predictor(models_cfg, hw)
    p = pr.predict(wl(n=2000, cores=4, mem=4))
    assert p["source"] in ("trained_model", "baseline") and p["runtime_model_version"] == "runtime_v1"
    assert p["risk_source"] == "trained_model" and any("NOT a calibrated" in w for w in p["warnings"])
    assert any("SYNTHETIC" in w for w in p["warnings"])                      # synthetic-trained models are flagged
    assert p["runtime_upper_sec"] > p["runtime_sec"] > 0


def test_extrapolation_warning(models_cfg, hw):
    p = Predictor(models_cfg, hw).predict(wl(n=15000, cores=4, mem=60))
    assert any("extrapolating" in w for w in p["warnings"])


def test_prediction_latency_under_one_second(models_cfg, hw):  # NFR
    import time
    pr = Predictor(models_cfg, hw)
    pr.predict(wl())
    t0 = time.perf_counter()
    for _ in range(20):
        pr.predict(wl())
    assert (time.perf_counter() - t0) / 20 < 1.0


def test_recommendation_respects_hard_constraints(models_cfg, hw):
    rec = recommend(Predictor(models_cfg, hw), "matmul_omp", 3000, models_cfg, hw)
    assert rec["valid"] and rec["best"]["cores"] <= hw.max_cores
    b = rec["best"]
    assert b["memory_gb"] >= 1.5 * b["est_mem_gb"] and b["memory_gb"] <= hw.max_memory_gb
    assert b["time_limit_sec"] >= 60 and b["time_limit_sec"] % 60 == 0
    assert b["time_limit_sec"] >= 1.5 * b["runtime_sec"]
    assert rec["explanation"] and all(c["cores"] <= hw.max_cores or c["excluded"] for c in rec["candidates"])
    assert [c for c in rec["candidates"] if c["selected"]] == [b]


def test_no_candidate_exceeds_core_limit_as_selected(cfg, hw):
    small = hw.__class__(**{**hw.as_dict(), "max_cores": 2})
    rec = recommend(Predictor(cfg, small), "matmul_mpi", 2000, cfg, small, goal="fastest")
    assert rec["best"]["cores"] <= 2
    assert all(c["excluded"] for c in rec["candidates"] if c["cores"] > 2)


def test_gpu_never_recommended_when_unavailable(cfg, hw):
    rec = recommend(Predictor(cfg, hw), "matmul_omp", 1000, cfg, hw, gpu=1)
    assert any("GPU" in w for w in rec["warnings"]) and "gpu" not in rec["best"]


def test_memory_budget_makes_no_valid_configuration(cfg, hw):
    tiny = hw.__class__(**{**hw.as_dict(), "max_memory_gb": 0.1})
    rec = recommend(Predictor(cfg, tiny), "matmul_omp", 8000, cfg, tiny)
    assert rec["valid"] is False and rec["best"] is None and "NO VALID" in rec["explanation"]


def test_unmeetable_deadline_has_no_valid_configuration(cfg, hw):
    rec = recommend(Predictor(cfg, hw), "matmul_omp", 8000, cfg, hw, deadline_sec=0.001)
    assert rec["valid"] is False and any("deadline" in e for c in rec["candidates"] for e in c["excluded"])


def test_goals_differ_and_auto_impl_compares_all(cfg, hw):
    pr = Predictor(cfg, hw)
    fast = recommend(pr, "matmul_omp", 6000, cfg, hw, goal="fastest")["best"]
    cheap = recommend(pr, "matmul_omp", 6000, cfg, hw, goal="cheapest")["best"]
    assert fast["runtime_sec"] <= cheap["runtime_sec"] and cheap["cost_core_sec"] <= fast["cost_core_sec"]
    auto = recommend(pr, "matmul_omp", 6000, cfg, hw, search_implementations=True)
    assert {c["application"] for c in auto["candidates"]} == {"matmul_seq", "matmul_omp", "matmul_mpi"}


def test_mpi_memory_uses_p_plus_4_model(cfg, hw):
    rec = recommend(Predictor(cfg, hw), "matmul_mpi", 4000, cfg, hw)
    c8 = next(c for c in rec["candidates"] if c["cores"] == 8)
    assert c8["est_mem_gb"] == pytest.approx(12 * 8 * 4000**2 / 1024**3, rel=1e-3)


def test_invalid_goal_and_app_rejected(cfg, hw):
    with pytest.raises(ValidationError):
        recommend(Predictor(cfg, hw), "matmul_omp", 1000, cfg, hw, goal="bogus")
    with pytest.raises(ValidationError):
        recommend(Predictor(cfg, hw), "rm -rf", 1000, cfg, hw)


def test_wall_time_rule_matches_synopsis_example(cfg):
    assert wall_time_sec(34.7, 30.0, cfg) == 120.0     # 1.5 x 34.7 + 30 = 82 s -> 2 minutes
