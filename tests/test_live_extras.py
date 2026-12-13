"""Tests for the merged-in features: live cluster view, job diagnosis, software-version consistency, terminal commands, downloads."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from hpcadvisor import live
from hpcadvisor import versions as V
from hpcadvisor.diagnostics import diagnose_job, explain_reason

SCONTROL = ("NodeName=worknode1 Arch=x86_64 CoresPerSocket=1 CPUAlloc=1 CPUTot=2 CPULoad=0.50 AvailableFeatures=(null) NodeAddr=127.0.0.1 NodeHostName=worknode1 "
            "Port=6818 RealMemory=1000 AllocMem=256 FreeMem=700 State=MIXED Partitions=compute Reason=(null)\n"
            "NodeName=worknode2 CPUAlloc=0 CPUTot=2 CPULoad=N/A NodeAddr=127.0.0.1 Port=6819 RealMemory=1000 AllocMem=0 FreeMem=N/A "
            "State=DOWN+NOT_RESPONDING Partitions=compute Reason=Not responding [slurm@2026-01-01T10:00:00]\n")


def test_expand_nodelist():
    assert live.expand_nodelist("worknode[1-3]") == ["worknode1", "worknode2", "worknode3"]
    assert live.expand_nodelist("a[01-02,5],b") == ["a01", "a02", "a5", "b"]
    assert live.expand_nodelist("") == []


def test_parse_scontrol_nodes_and_status():
    nodes = live.parse_scontrol_nodes(SCONTROL)
    assert [n["name"] for n in nodes] == ["worknode1", "worknode2"]
    n1, n2 = nodes
    assert n1["state"] == "mixed" and n1["cpus"] == 2 and n1["cpus_alloc"] == 1 and n1["mem_alloc_gb"] == pytest.approx(0.25, abs=0.001)
    assert n2["state"] == "down" and n2["cpu_load"] is None and "Not responding" in n2["reason"]
    n1["reachable"] = True
    assert live.status_text(n1) == "Connected"
    n1["reachable"] = False
    assert "not reachable" in live.status_text(n1)
    assert live.status_text(n2).startswith("Not connected")


def test_probe_tcp_open_and_closed_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    port = s.getsockname()[1]
    assert live.probe_tcp("127.0.0.1", port) is True
    s.close()
    assert live.probe_tcp("127.0.0.1", port, timeout=0.3) is False
    assert live.probe_tcp("", 80) is False


def test_summary_when_slurm_not_used(cfg, hw):
    s = live.summary(cfg, hw, ttl=0)
    assert s["mode"] == "mock" and not s["controller_up"] and "not used" in s["message"]


# ---------------------------------------------------------------- diagnostics
def _job(**kw):
    base = {"state": "PENDING", "application": "matmul_mpi", "cpu_cores": 4, "mpi_processes": 4, "nodes": 2, "memory_gb": 1.0, "pending_reason": "Resources",
            "submitted_at": (datetime.now(timezone.utc) - timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    base.update(kw)
    return base


def _cluster(connected=(True, True), cpus=2, mem=1.0):
    return {"nodes": [{"name": f"w{i}", "connected": c, "cpus": cpus, "memory_gb": mem, "state": "idle" if c else "down"} for i, c in enumerate(connected)]}


def test_explain_reason_known_and_unknown():
    assert "free CPUs" in explain_reason("Resources")[0] or "free CPUs" in explain_reason("Resources")[1]
    assert "not available" in explain_reason("ReqNodeNotAvail, UnavailableNodes:w1")[0]
    assert explain_reason("")[0] == "Waiting in the queue"
    assert explain_reason("SomethingNew")[0].startswith("Waiting (SomethingNew)")


def test_diagnose_pending_waits_normally():
    f = diagnose_job(_job(), None, None, _cluster())
    assert f[0]["level"] == "info" and not any(x["level"] == "bad" for x in f)


def test_diagnose_pending_with_disconnected_node_and_impossible_request():
    f = diagnose_job(_job(pending_reason="ReqNodeNotAvail"), None, None, _cluster(connected=(True, False)))
    titles = [x["title"] for x in f]
    assert "Not enough connected nodes" in titles and "Some nodes are not connected" in titles
    f = diagnose_job(_job(cpu_cores=64, mpi_processes=64, nodes=1), None, None, _cluster())
    assert any(x["title"] == "The job can never start" for x in f)
    f = diagnose_job(_job(memory_gb=50.0), None, None, _cluster())
    assert any("GB per node" in x["detail"] for x in f if x["level"] == "bad")


def test_diagnose_pending_although_all_idle_is_flagged():
    old = (datetime.now(timezone.utc) - timedelta(seconds=900)).strftime("%Y-%m-%dT%H:%M:%SZ")
    f = diagnose_job(_job(submitted_at=old, pending_reason="Resources"), None, None, _cluster())
    assert any(x["title"].startswith("Pending although every node is idle") for x in f)


def test_diagnose_terminal_states():
    assert diagnose_job(_job(state="TIMEOUT"), None, None, None)[0]["level"] == "bad"
    assert "memory" in diagnose_job(_job(state="OUT_OF_MEMORY"), None, None, None)[0]["title"].lower()
    ok = diagnose_job(_job(state="COMPLETED"), None, {"pct_error": 4.2}, None)
    assert ok[0]["level"] == "ok"
    assert diagnose_job(_job(state="COMPLETED"), None, {"pct_error": 55.0}, None)[0]["level"] == "warn"
    run = diagnose_job(_job(state="RUNNING", node_list="w0,w1"), {"runtime_upper_sec": 1.0, "predicted_runtime_sec": 0.5}, None, None)
    assert "w0,w1" in run[0]["detail"]


# ---------------------------------------------------------------- versions
def test_compare_versions_consistent_and_different():
    same = V.compare({"a": {"gcc": "gcc (Ubuntu 13.3.0) 13.3.0", "slurm": "slurm-wlm 23.11.4"}, "b": {"gcc": "gcc (Ubuntu 13.3.0) 13.3.0", "slurm": "slurm-wlm 23.11.4"}})
    assert same["gcc"]["consistent"] and same["slurm"]["consistent"]
    diff = V.compare({"a": {"mpirun": "mpirun (Open MPI) 4.1.6"}, "b": {"mpirun": "mpirun (Open MPI) 4.1.2"}, "c": {"mpirun": "not installed"}})
    assert not diff["mpirun"]["consistent"]
    assert not V.compare({"a": {"gcc": "13.3.0"}, "b": {"gcc": "not installed"}})["gcc"]["consistent"]


def test_requirement_mismatch_detection(tmp_path):
    p = tmp_path / "requirements.txt"
    p.write_text("# comment\nFlask==0.0.1\nnumpy>=1.0\n")
    mm = V.requirement_mismatches(p)
    assert mm and mm[0]["package"] == "Flask" and mm[0]["pinned"] == "0.0.1"
    assert V.pinned_requirements(p) == {"Flask": "0.0.1"}


def test_repository_requirements_match_installed_versions():
    from pathlib import Path
    assert V.requirement_mismatches(Path(__file__).resolve().parents[1] / "requirements.txt") == []


# ---------------------------------------------------------------- terminal commands
def run_cli(monkeypatch, tmp_path, capsys, *argv, mode="mock"):
    from hpcadvisor import cli
    from tests.conftest import make_cfg
    cfg = make_cfg(tmp_path, mode)
    monkeypatch.setattr("hpcadvisor.cli.load_config", lambda *a, **k: cfg)
    rc = cli.main(list(argv))
    return rc, capsys.readouterr().out


def test_cli_status_versions_doctor(monkeypatch, tmp_path, capsys):
    rc, out = run_cli(monkeypatch, tmp_path, capsys, "status")
    assert rc == 0 and "scheduler mode: mock" in out and "models:" in out
    rc, out = run_cli(monkeypatch, tmp_path, capsys, "versions", "--json")
    data = json.loads(out)
    assert {"local", "python_packages", "requirement_mismatches"} <= set(data) and "gcc" in data["local"]
    rc, out = run_cli(monkeypatch, tmp_path, capsys, "doctor", "--json")
    checks = {c["check"]: c for c in json.loads(out)}
    assert "database integrity" in checks and checks["database integrity"]["level"] == "ok"
    assert "scheduler mode" in checks


def test_cli_wizard_non_interactive_mock(monkeypatch, tmp_path, capsys):
    rc, out = run_cli(monkeypatch, tmp_path, capsys, "wizard", "--yes", "--app", "matmul_omp", "--size", "256", "--interval", "0")
    assert "1) PREDICTION" in out and "2) RECOMMENDATION" in out and "3) RUN" in out and "4) ACTUAL vs PREDICTED" in out
    assert "COMPLETED" in out and rc == 0


def test_cli_wizard_rejects_bad_input(monkeypatch, tmp_path, capsys):
    rc, out = run_cli(monkeypatch, tmp_path, capsys, "wizard", "--yes", "--app", "matmul_seq", "--size", "-5")
    assert rc == 2 and "Invalid input" in out


# ---------------------------------------------------------------- web extras
@pytest.fixture
def client(cfg, hw):
    from hpcadvisor.web.app import create_app
    app = create_app(cfg, hw=hw, sync_local=True)
    app.config["TESTING"] = True
    return app.test_client()


def test_modern_pages_render(client):
    for path in ("/", "/cluster", "/downloads", "/versions", "/help", "/jobs", "/compare", "/models", "/status", "/advisor"):
        r = client.get(path)
        assert r.status_code == 200, path
    html = client.get("/").get_data(as_text=True)
    assert "chip-slurm" in html and "theme-toggle" in html and "static/js/app.js" in html
    assert "Green computing" in html and "My applications" in html


def test_cluster_page_without_slurm_is_honest(client):
    html = client.get("/cluster").get_data(as_text=True)
    assert "not queried" in html.lower() or "not reachable" in html.lower()
    data = client.get("/api/cluster").get_json()
    assert data["available"] is False and data["totals"]["nodes_up"] == 0
    assert client.post("/api/cluster/check", json={}).status_code == 409


def test_summary_api_and_versions_api(client):
    s = client.get("/api/cluster/summary").get_json()
    assert {"mode", "controller_up", "nodes_total", "nodes_connected", "all_connected", "message"} <= set(s)
    v = client.get("/api/versions").get_json()
    assert "gcc" in v["local"]


def test_downloads_are_allow_listed(client):
    for name, ctype in (("jobs.csv", "text/csv"), ("benchmark_history.csv", "text/csv"), ("actual_vs_predicted.csv", "text/csv"),
                        ("models.json", "application/json"), ("cluster.json", "application/json"), ("all.zip", "application/zip")):
        r = client.get(f"/download/{name}")
        assert r.status_code == 200 and r.mimetype == ctype and "attachment" in r.headers["Content-Disposition"], name
    assert client.get("/download/passwd").status_code == 404
    assert client.get("/download/..%2Fconfig.toml").status_code == 404
    assert client.get("/download/job/99999/script.sh").status_code == 404
    import io
    import zipfile
    z = zipfile.ZipFile(io.BytesIO(client.get("/download/all.zip").data))
    assert {"jobs.csv", "models.json"} <= set(z.namelist())


def test_job_page_shows_diagnosis_and_downloads(client, cfg, hw):
    from hpcadvisor.database import Database
    db = Database(cfg.path("db"))
    wl = {"application": "matmul_omp", "input_size": 128, "cpu_cores": 1, "threads": 1, "mpi_processes": 1, "memory_gb": 1.0, "gpu": 0, "time_limit_sec": 60}
    wid = db.add_workload(wl)
    pid = db.add_prediction(wid, {"runtime_sec": 0.1, "runtime_upper_sec": 0.2, "source": "fallback", "risk_level": "LOW", "risk_prob": 0.1, "risk_source": "heuristic",
                                  "warnings": [], "runtime_model_version": None, "risk_model_version": None, "est_mem_gb": 0.1, "mem_ratio": 10})
    jid = db.create_job(wid, pid, None, "mock", "#!/bin/bash\necho hi\n", "/tmp/none.sh")
    db.update_job(jid, state="PENDING", pending_reason="Resources", node_list="")
    html = client.get(f"/jobs/{jid}").get_data(as_text=True)
    assert "What is happening" in html and "Waiting for free CPUs" in html
    assert client.get(f"/download/job/{jid}/script.sh").get_data(as_text=True).startswith("#!/bin/bash")
    rep = client.get(f"/download/job/{jid}/report.json").get_json()
    assert rep["job"]["id"] == jid and "diagnosis" in rep
    assert client.get(f"/api/jobs/{jid}/diagnose").get_json()["state"] == "PENDING"
