import time

import pytest

from hpcadvisor.web.app import create_app

OK = {"application": "matmul_omp", "input_size": 1000, "cpu_cores": 2, "memory_gb": 2}


@pytest.fixture
def client(models_cfg, hw):
    app = create_app(models_cfg, hw=hw, sync_local=True)
    app.config["TESTING"] = True
    return app.test_client()


def token(c):
    with c.session_transaction() as s:
        s["csrf"] = "tok123"
    return "tok123"


@pytest.mark.parametrize("path", ["/", "/advisor", "/jobs", "/history", "/compare", "/models", "/performance", "/status",
                                  "/api/health", "/api/jobs", "/api/history", "/api/metrics"])
def test_pages_and_get_endpoints_render(client, path):
    assert client.get(path).status_code == 200


def test_security_headers(client):
    r = client.get("/")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]


def test_form_post_without_csrf_is_rejected(client):
    assert client.post("/advisor", data=OK).status_code == 400
    assert client.post("/jobs/submit", data=OK).status_code == 400


def test_advisor_workflow_renders_prediction_risk_recommendation_script(client):
    r = client.post("/advisor", data={**{k: str(v) for k, v in OK.items()}, "csrf_token": token(client), "goal": "balanced"})
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "Predicted runtime" in html and "Job risk" in html and "#SBATCH --ntasks" in html
    assert "trained_model" in html or "baseline" in html
    assert "SYNTHETIC MODEL" in html                         # banner for models trained on generated data


def test_advisor_shows_validation_errors(client):
    r = client.post("/advisor", data={"application": "matmul_omp; rm -rf /", "input_size": "abc", "memory_gb": "1",
                                      "csrf_token": token(client), "goal": "balanced"})
    assert r.status_code == 200 and "unknown application" in r.get_data(as_text=True)


def test_api_predict_valid(client):   # TC-08
    t0 = time.perf_counter()
    r = client.post("/api/predict", json=OK)
    assert r.status_code == 200 and time.perf_counter() - t0 < 1.0
    j = r.get_json()
    assert j["runtime_sec"] > 0 and j["risk_level"] in ("LOW", "MEDIUM", "HIGH") and j["source"] in ("trained_model", "baseline", "fallback")


@pytest.mark.parametrize("body", [
    {**OK, "application": "unknown"}, {**OK, "input_size": -5}, {**OK, "input_size": "abc"},   # TC-06
    {**OK, "application": "matmul_omp; rm -rf /"},                                                # TC-07
    {**OK, "memory_gb": None}, {}, {"application": "matmul_omp"}])
def test_api_predict_rejects_invalid(client, body):
    r = client.post("/api/predict", json=body)
    assert r.status_code == 400 and "details" in r.get_json()


def test_api_requires_json_and_object(client):
    assert client.post("/api/predict", data="x=1").status_code == 400
    assert client.post("/api/predict", json=[1, 2]).status_code == 400
    assert client.get("/api/jobs/9999").status_code == 404 and client.get("/api/jobs/9999").is_json


def test_api_recommend(client):   # TC-10
    r = client.post("/api/recommend", json={"application": "matmul_mpi", "input_size": 4000})
    j = r.get_json()
    assert r.status_code == 200 and j["valid"] and j["best"]["risk_prob"] <= 0.30 and "#SBATCH" in j["script"]
    assert j["best"]["time_limit_sec"] % 60 == 0


def test_api_submit_with_mock_scheduler_is_labelled_and_pollable(client):
    r = client.post("/api/submit", json=OK)
    assert r.status_code == 201 and r.get_json()["mode"] == "mock"
    jid = r.get_json()["job_id"]
    states = [client.post(f"/api/jobs/{jid}/refresh", json={}).get_json()["state"] for _ in range(3)]
    assert states == ["PENDING", "RUNNING", "COMPLETED"]
    d = client.get(f"/api/jobs/{jid}").get_json()
    assert d["comparison"]["actual_sec"] == 4.2 and d["comparison"]["prediction_source"] in ("trained_model", "baseline", "fallback")
    assert client.get(f"/report/{jid}").status_code == 200 and client.get("/compare").status_code == 200
    assert b"MOCK" in client.get(f"/jobs/{jid}").data


def test_api_submit_invalid_and_over_limit(client):
    assert client.post("/api/submit", json={**OK, "cpu_cores": 64}).status_code == 400


def test_api_history_and_unknown_route(client):
    assert client.get("/api/history?limit=5").get_json() == []
    r = client.get("/api/nope")
    assert r.status_code == 404 and r.is_json
