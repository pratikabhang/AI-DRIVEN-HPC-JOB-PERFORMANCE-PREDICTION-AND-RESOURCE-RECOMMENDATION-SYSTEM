import pandas as pd
import pytest

from hpcadvisor.database import Database, DatabaseError
from hpcadvisor.synthetic import make_synthetic

WL = {"application": "matmul_omp", "input_size": 1000, "cpu_cores": 2, "threads": 2, "mpi_processes": 1,
      "memory_gb": 1.0, "gpu": 0, "time_limit_sec": 60}
PRED = {"source": "trained_model", "runtime_sec": 1.5, "runtime_upper_sec": 2.0, "risk_prob": 0.1, "risk_level": "LOW",
        "risk_source": "heuristic", "warnings": ["w"], "runtime_model_version": "runtime_v1"}


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "t.db")
    d.init()
    return d


def test_init_is_idempotent_and_versioned(db):
    assert db.schema_version() == 2 and db.init() == 2 and db.integrity_check() == "ok"


def test_constraints_reject_bad_rows(db):
    with pytest.raises(DatabaseError):
        db.add_workload({**WL, "application": "evil'; DROP TABLE workloads;--"})
    with pytest.raises(DatabaseError):
        db.add_workload({**WL, "input_size": -1})
    assert db.query("SELECT COUNT(*) AS n FROM workloads")[0]["n"] == 0


def test_parameterised_queries_store_text_literally(db):
    wid = db.add_workload(WL)
    pid = db.add_prediction(wid, {**PRED, "runtime_model_version": "x'; DROP TABLE predictions;--"})
    assert db.get_prediction(pid)["runtime_model_version"].startswith("x'")
    assert db.query("SELECT COUNT(*) AS n FROM predictions")[0]["n"] == 1


def test_predictions_are_immutable(db):
    pid = db.add_prediction(db.add_workload(WL), PRED)
    with pytest.raises(DatabaseError):
        with db.tx() as c:
            c.execute("UPDATE predictions SET predicted_runtime_sec = 9 WHERE id = ?", (pid,))
    with pytest.raises(DatabaseError):
        with db.tx() as c:
            c.execute("DELETE FROM predictions WHERE id = ?", (pid,))
    assert db.get_prediction(pid)["predicted_runtime_sec"] == 1.5


def test_foreign_keys_enforced(db):
    with pytest.raises(DatabaseError):
        db.add_prediction(9999, PRED)


def test_transaction_rolls_back_on_error(db):
    with pytest.raises(DatabaseError):
        with db.tx() as c:
            c.execute("INSERT INTO workloads(application,input_size,cpu_cores,threads,mpi_processes,memory_gb) "
                      "VALUES ('matmul_seq',10,1,1,1,1)")
            c.execute("INSERT INTO workloads(application,input_size,cpu_cores,threads,mpi_processes,memory_gb) "
                      "VALUES ('bad',10,1,1,1,1)")
    assert db.query("SELECT COUNT(*) AS n FROM workloads")[0]["n"] == 0


def test_job_result_and_comparison(db):
    wid = db.add_workload(WL)
    pid = db.add_prediction(wid, PRED)
    jid = db.create_job(wid, pid, None, "mock", "#!/bin/bash", None)
    db.save_result(jid, {"state": "COMPLETED", "status": "SUCCESS", "actual_runtime_sec": 2.0, "abs_error_sec": 0.5,
                         "pct_error": 25.0, "measurement_source": "test"})
    db.save_result(jid, {"state": "COMPLETED", "status": "SUCCESS", "actual_runtime_sec": 3.0, "abs_error_sec": 1.5,
                         "pct_error": 50.0, "measurement_source": "test"})   # upsert, no duplicate
    rows = db.comparison_rows()
    assert len(rows) == 1 and rows[0]["actual_runtime_sec"] == 3.0 and rows[0]["predicted_runtime_sec"] == 1.5
    with pytest.raises(DatabaseError):
        db.update_job(jid, application="x")         # only whitelisted columns


def test_import_runs_is_idempotent_and_skips_warmup(db):
    df = make_synthetic(sizes=[500], reps=1).head(10)
    df.loc[0, "is_warmup"] = 1
    d = pd.concat([df.assign(is_warmup=0)]).reset_index(drop=True)
    d.loc[0, "is_warmup"] = 1
    n1 = db.import_runs(d)
    assert n1 == 9 and db.import_runs(d) == 0
    assert db.history(100, status="SUCCESS")


def test_model_registry_single_active_and_backup(db, tmp_path):
    db.register_model("runtime", "v1", "linear_log", 10, "h", {"cv": {"mape": 10.0}}, "p", "active")
    db.register_model("runtime", "v2", "random_forest", 20, "h", {"cv": {"mape": 9.0}}, "p", "active")
    st = {m["version"]: m["status"] for m in db.list_models()}
    assert st == {"v1": "archived", "v2": "active"}
    assert db.query("SELECT COUNT(*) AS n FROM evaluations")[0]["n"] == 2
    b = db.backup(tmp_path / "bk" / "copy.db")
    assert Database(b).integrity_check() == "ok" and len(Database(b).list_models()) == 2
