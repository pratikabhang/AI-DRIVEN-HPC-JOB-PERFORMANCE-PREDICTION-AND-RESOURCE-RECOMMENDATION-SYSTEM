import importlib
import subprocess
import sys
import time

import pytest

from conftest import ROOT, make_cfg, needs_bins
from hpcadvisor.config import detect_hardware, load_config
from hpcadvisor.database import Database
from hpcadvisor.jobs import JobService
from hpcadvisor.predict import Predictor
from hpcadvisor.scheduler import SlurmScheduler
from hpcadvisor.validation import Workload

from test_slurm import slurm_running


def test_dependency_check():
    from importlib.metadata import version
    for dist, ver in (("flask", "3."), ("pandas", "3."), ("numpy", "2."), ("scikit-learn", "1."), ("matplotlib", "3."), ("joblib", "1.")):
        assert version(dist).startswith(ver), dist
    for mod in ("flask", "pandas", "numpy", "sklearn", "matplotlib", "joblib"):
        importlib.import_module(mod)


def test_config_loads_and_missing_file_is_clear(tmp_path):
    assert load_config()["scheduler"]["mode"] in ("slurm", "local", "mock", "disabled")
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.toml")


@needs_bins
def test_cli_check_env_and_help():
    r = subprocess.run([sys.executable, "-m", "hpcadvisor.cli", "check-env"], capture_output=True, text=True,
                       cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"})
    assert r.returncode == 0 and "environment OK" in r.stdout
    assert subprocess.run([sys.executable, "-m", "hpcadvisor.cli", "--help"], capture_output=True, cwd=ROOT,
                          env={"PYTHONPATH": str(ROOT / "src")}).returncode == 0


@pytest.mark.slurm
@needs_bins
@pytest.mark.skipif(not slurm_running(), reason="no running SLURM controller")
def test_real_slurm_job_end_to_end(tmp_path):
    """REAL sbatch/squeue/scontrol execution (not mocked)."""
    cfg = make_cfg(tmp_path, mode="slurm")
    hw = detect_hardware(cfg)
    db = Database(cfg.path("db")); db.init()
    js = JobService(cfg, hw, db, Predictor(cfg, hw))
    jid = js.submit(Workload("matmul_omp", 256, 1, 1, 1, 0.5, 0, None))["job_id"]
    job = db.get_job(jid)
    assert job["execution_mode"] == "slurm" and job["scheduler_job_id"].isdigit()
    for _ in range(60):
        job = js.refresh(jid)
        if job["state"] == "COMPLETED":
            break
        time.sleep(1)
    res = db.get_result(jid)
    assert job["state"] == "COMPLETED" and res["status"] == "SUCCESS" and res["actual_runtime_sec"] > 0
    assert (cfg.path("raw_dir") / "feedback_runs.csv").exists()


@pytest.mark.slurm
@needs_bins
@pytest.mark.skipif(not slurm_running(), reason="no running SLURM controller")
def test_real_slurm_cancel(tmp_path):
    cfg = make_cfg(tmp_path, mode="slurm")
    hw = detect_hardware(cfg)
    db = Database(cfg.path("db")); db.init()
    js = JobService(cfg, hw, db, Predictor(cfg, hw))
    jid = js.submit(Workload("matmul_seq", 2048, 1, 1, 1, round(min(1.0, hw.max_node_memory_gb * 0.5), 3), 0, None))["job_id"]
    time.sleep(0.5)
    assert js.cancel(jid)["state"] == "CANCELLED"
    time.sleep(1)
    assert SlurmScheduler(cfg).state(db.get_job(jid)["scheduler_job_id"]) in (None, "CANCELLED", "COMPLETING")
