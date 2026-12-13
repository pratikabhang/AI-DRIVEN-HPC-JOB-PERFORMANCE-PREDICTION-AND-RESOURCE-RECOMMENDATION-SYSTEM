
import joblib
import pytest

from conftest import needs_bins
from hpcadvisor import feedback
from hpcadvisor.database import Database
from hpcadvisor.feedback import compare, retrain
from hpcadvisor.jobs import JobService, SchedulerDisabled
from hpcadvisor.models import InsufficientDataError, load_active
from hpcadvisor.predict import Predictor
from hpcadvisor.scheduler import MockScheduler
from hpcadvisor.slurm import SlurmError
from hpcadvisor.synthetic import make_synthetic
from hpcadvisor.validation import ValidationError, Workload

WL = Workload("matmul_omp", 1000, 2, 2, 1, 1.0, 0, None)


def make_service(cfg, hw, mode="mock", sched=None, sync=True):
    db = Database(cfg.path("db"))
    db.init()
    c = cfg.override(scheduler={"mode": mode})
    return JobService(c, hw, db, Predictor(c, hw), sched, sync), db, c


def test_compare_function():
    assert compare(37.1, 34.7) == pytest.approx((2.4, 6.469), abs=1e-2)   # synopsis worked example (6.5 %)
    assert compare(None, 1.0) == (None, None) and compare(0.0, 1.0) == (None, None)


def test_mock_job_lifecycle_and_error_calculation(cfg, hw):   # TC-13 (mock scheduler, clearly labelled)
    js, db, c = make_service(cfg, hw)
    out = js.submit(WL)
    jid = out["job_id"]
    job = db.get_job(jid)
    assert job["execution_mode"] == "mock" and job["state"] == "SUBMITTED" and job["scheduler_job_id"] == "1000"
    assert [js.refresh(jid)["state"] for _ in range(2)] == ["PENDING", "RUNNING"]
    final = js.refresh(jid)
    assert final["state"] == "COMPLETED"
    res, pred = db.get_result(jid), db.get_prediction(job["prediction_id"])
    manual = abs(4.2 - pred["predicted_runtime_sec"]) / 4.2 * 100
    assert res["pct_error"] == pytest.approx(manual) and res["actual_runtime_sec"] == 4.2


def test_mock_jobs_never_enter_the_training_dataset(cfg, hw):
    js, db, c = make_service(cfg, hw)
    jid = js.submit(WL)["job_id"]
    for _ in range(3):
        js.refresh(jid)
    assert not (c.path("raw_dir") / feedback.FEEDBACK_FILE).exists()


def test_result_pending_when_accounting_empty(cfg, hw):   # TC-15
    class NoData(MockScheduler):
        def accounting(self, job_id):
            return None
    js, db, _ = make_service(cfg, hw, sched=NoData())
    jid = js.submit(WL)["job_id"]
    for _ in range(3):
        j = js.refresh(jid)
    assert j["state"] == "RESULT_PENDING" and db.get_result(jid) is None


def test_cancel_mock_job(cfg, hw):
    js, db, _ = make_service(cfg, hw)
    jid = js.submit(WL)["job_id"]
    assert js.cancel(jid)["state"] == "CANCELLED"


def test_failed_job_recorded_not_crashing(cfg, hw):
    js, db, _ = make_service(cfg, hw, sched=MockScheduler({"state": "OUT_OF_MEMORY", "exit_code": "0:125", "elapsed_sec": 2.0,
                                                          "cpu_time_sec": 2.0, "max_rss_gb": 1.0, "source": "mock"}))
    jid = js.submit(WL)["job_id"]
    for _ in range(3):
        js.refresh(jid)
    r = db.get_result(jid)
    assert r["status"] == "OUT_OF_MEMORY" and r["pct_error"] is None


def test_submit_blocked_by_hardware_limits_and_disabled_mode(cfg, hw):
    js, db, _ = make_service(cfg, hw)
    with pytest.raises(ValidationError):
        js.submit(Workload("matmul_omp", 1000, 64, 64, 1, 1.0, 0, None))
    assert db.list_jobs() == []
    js2, _, _ = make_service(cfg, hw, mode="disabled")
    with pytest.raises(SchedulerDisabled):
        js2.submit(WL)


def test_slurm_mode_without_slurm_is_a_clear_error(cfg, hw, monkeypatch):
    from hpcadvisor.scheduler import SlurmScheduler
    monkeypatch.setattr(SlurmScheduler, "available", staticmethod(lambda: False))
    js, _, _ = make_service(cfg, hw, mode="slurm")
    with pytest.raises(SlurmError):
        js.submit(WL)


@needs_bins
def test_local_direct_job_measures_and_feeds_back(cfg, real_hw):   # real execution, NOT slurm
    js, db, c = make_service(cfg, real_hw, mode="local")
    jid = js.submit(Workload("matmul_omp", 200, 1, 1, 1, 1.0, 0, None))["job_id"]
    job, res = db.get_job(jid), db.get_result(jid)
    assert job["execution_mode"] == "local" and job["state"] == "COMPLETED" and res["status"] == "SUCCESS"
    pred = db.get_prediction(job["prediction_id"])
    assert res["pct_error"] == pytest.approx(abs(res["actual_runtime_sec"] - pred["predicted_runtime_sec"])
                                            / res["actual_runtime_sec"] * 100)
    fb = (c.path("raw_dir") / feedback.FEEDBACK_FILE).read_text().splitlines()
    assert len(fb) == 2 and "measured" in fb[1] and "local" in fb[1]


# --------------------------------------------------------------------- retraining gate
@pytest.fixture
def retrain_env(models_cfg, hw):
    make_synthetic(sizes=[500, 1000, 2000, 3000, 4000, 6000], reps=2).to_csv(
        models_cfg.path("sample_dir") / "x_SYNTHETIC.csv", index=False)
    db = Database(models_cfg.path("db"))
    db.init()
    return models_cfg, hw, db


def fake_trainer(kind):
    def _t(df, cfg, version, md, h, allow_synthetic=False):
        art = joblib.load(md / f"{kind}_v1.joblib")
        meta = {**art["meta"], "version": version, "artifact_path": str(md / f"{kind}_{version}.joblib")}
        joblib.dump({**art, "meta": meta}, md / f"{kind}_{version}.joblib")
        return meta
    return _t


def test_retrain_skipped_without_enough_new_data(retrain_env):
    cfg, hw, db = retrain_env
    rep = retrain(cfg, hw, db, include_synthetic=True)
    assert rep["runtime"]["status"] == "skipped" and "new usable rows" in rep["runtime"]["reason"]
    assert load_active(cfg.path("models_dir"))["runtime"] == "v1"


def test_retrain_failure_keeps_previous_model(retrain_env, monkeypatch):
    cfg, hw, db = retrain_env
    def boom(*a, **k):
        raise RuntimeError("training exploded")
    monkeypatch.setattr(feedback, "train_runtime", boom)
    monkeypatch.setattr(feedback, "train_risk", lambda *a, **k: (_ for _ in ()).throw(InsufficientDataError("too few failures")))
    rep = retrain(cfg, hw, db, force=True, include_synthetic=True)
    assert rep["runtime"]["status"] == "failed" and rep["risk"]["status"] == "not_trained"
    assert load_active(cfg.path("models_dir")) == {"runtime": "v1", "risk": "v1"}
    assert any(m["status"] == "failed" for m in db.list_models())


def test_worse_candidate_is_rejected_and_old_model_kept(retrain_env, monkeypatch):
    cfg, hw, db = retrain_env
    monkeypatch.setattr(feedback, "train_runtime", fake_trainer("runtime"))
    calls = iter([{"mape": 50.0}, {"mape": 5.0}])          # candidate first, then active model
    monkeypatch.setattr(feedback, "eval_runtime_on", lambda art, d: next(calls))
    monkeypatch.setattr(feedback, "train_risk", lambda *a, **k: (_ for _ in ()).throw(InsufficientDataError("skip")))
    rep = retrain(cfg, hw, db, force=True, include_synthetic=True)
    assert rep["runtime"]["status"] == "rejected"
    assert load_active(cfg.path("models_dir"))["runtime"] == "v1"
    assert (cfg.path("models_dir") / "runtime_v1.joblib").exists() and (cfg.path("models_dir") / "runtime_v2.joblib").exists()
    assert {m["version"]: m["status"] for m in db.list_models() if m["kind"] == "runtime"}["v2"] == "rejected"


def test_better_candidate_is_promoted_and_history_preserved(retrain_env, monkeypatch):
    cfg, hw, db = retrain_env
    monkeypatch.setattr(feedback, "train_runtime", fake_trainer("runtime"))
    calls = iter([{"mape": 4.0}, {"mape": 5.0}])
    monkeypatch.setattr(feedback, "eval_runtime_on", lambda art, d: next(calls))
    monkeypatch.setattr(feedback, "train_risk", lambda *a, **k: (_ for _ in ()).throw(InsufficientDataError("skip")))
    db.register_model("runtime", "v1", "linear_log", 1, "h", {}, "p", "active")
    rep = retrain(cfg, hw, db, force=True, include_synthetic=True)
    assert rep["runtime"]["status"] == "promoted" and load_active(cfg.path("models_dir"))["runtime"] == "v2"
    st = {m["version"]: m["status"] for m in db.list_models() if m["kind"] == "runtime"}
    assert st == {"v1": "archived", "v2": "active"} and (cfg.path("models_dir") / "runtime_v1.joblib").exists()


def test_old_predictions_survive_retraining(retrain_env):
    cfg, hw, db = retrain_env
    js = JobService(cfg, hw, db, Predictor(cfg, hw), None, True)
    jid = js.submit(WL)["job_id"]
    before = db.get_prediction(db.get_job(jid)["prediction_id"])
    retrain(cfg, hw, db, include_synthetic=True)
    assert db.get_prediction(before["id"]) == before
