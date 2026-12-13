
from conftest import needs_bins, make_cfg
from hpcadvisor.config import detect_hardware
from hpcadvisor.web.app import create_app


@needs_bins
def test_full_loop_predict_recommend_submit_run_measure_compare(tmp_path):
    """Predict -> Recommend -> Submit -> Run (local direct execution) -> Measure -> Compare -> store -> dataset."""
    cfg = make_cfg(tmp_path, mode="local")
    hw = detect_hardware(cfg)
    app = create_app(cfg, hw=hw, sync_local=True)
    c = app.test_client()
    with c.session_transaction() as s:
        s["csrf"] = "t"
    r = c.post("/advisor", data={"application": "matmul_omp", "input_size": "256", "cpu_cores": "1", "memory_gb": "1",
                                 "goal": "balanced", "csrf_token": "t"})
    assert r.status_code == 200 and b"Submit recommended job (local)" in r.data
    rec_id = int(r.get_data(as_text=True).split('name="rec_id" value="')[1].split('"')[0])
    rr = c.post("/jobs/submit", data={"application": "matmul_omp", "input_size": "256", "cpu_cores": "1",
                                      "memory_gb": "0.125", "time_limit_sec": "60", "rec_id": str(rec_id), "csrf_token": "t"})
    assert rr.status_code == 302 and rr.headers["Location"].endswith("/jobs/1")
    job = c.get("/api/jobs/1").get_json()
    assert job["job"]["state"] == "COMPLETED" and job["job"]["execution_mode"] == "local"
    cmp_ = job["comparison"]
    assert cmp_["actual_sec"] > 0 and cmp_["pct_error"] == abs(cmp_["actual_sec"] - cmp_["predicted_sec"]) / cmp_["actual_sec"] * 100
    assert b"Actual vs predicted" in c.get("/compare").data and b"matmul_omp" in c.get("/compare").data
    fb = (cfg.path("raw_dir") / "feedback_runs.csv").read_text()
    assert "feedback-job1" in fb and "measured" in fb
    rt = c.post("/api/retrain", json={}).get_json()
    assert rt["runtime"]["status"] in ("not_trained", "skipped", "failed", "promoted", "rejected")
