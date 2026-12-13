import numpy as np
import pandas as pd
import pytest

from hpcadvisor.dataset import DatasetError, build_clean_dataset, clean, load_raw
from hpcadvisor.models import (InsufficientDataError, group_key, load_artifact, train_risk, train_runtime,
                               validation_mask)
from hpcadvisor.synthetic import make_synthetic


def small_raw():
    return make_synthetic(sizes=[500, 1000, 2000, 3000], reps=2)


def test_clean_removes_warmup_duplicates_and_missing():
    raw = small_raw()
    raw.loc[0, "is_warmup"] = 1
    raw = pd.concat([raw, raw.iloc[[5]]])                  # duplicate run_id
    raw.loc[10, "application"] = None                       # missing key field
    d, rep = clean(raw)
    assert rep["warmup_rows_removed"] == 1 and rep["duplicate_run_ids_removed"] == 1
    assert rep["rows_missing_key_fields_removed"] == 1 and d["run_id"].is_unique


def test_clean_labels_and_outliers():
    raw = make_synthetic(sizes=[500, 1000], reps=3)     # outlier rule needs >= 3 repetitions
    i = raw.index[(raw.status == "SUCCESS") & (raw.sweep == "runtime") & (raw.application == "matmul_omp")][0]
    raw.loc[i, "runtime_sec"] = raw.loc[i, "runtime_sec"] * 50          # timing outlier
    d, rep = clean(raw)
    assert rep["outliers_flagged"] >= 1 and d.loc[d.run_id == raw.loc[i, "run_id"], "usable_runtime"].iloc[0] == 0
    assert set(d.loc[d.job_failed == 1, "status"]) <= {"OUT_OF_MEMORY", "TIMEOUT", "FAILED"}
    assert (d.loc[d.status == "SUCCESS", "job_failed"] == 0).all()


def test_success_without_runtime_becomes_failed():
    raw = small_raw()
    i = raw.index[raw.status == "SUCCESS"][0]
    raw.loc[i, "runtime_sec"] = np.nan
    d, _ = clean(raw)
    assert d.loc[d.run_id == raw.loc[i, "run_id"], "status"].iloc[0] == "FAILED"


def test_speedup_efficiency_columns(synth_df):
    ok = synth_df[(synth_df.usable_runtime == 1) & (synth_df.workers == 4) & (synth_df.sweep == "runtime")]
    assert (ok.efficiency_seq == ok.speedup_seq / 4).all() and ok.speedup_seq.between(0.5, 4.5).all()


def test_missing_columns_rejected(cfg):
    small_raw().drop(columns=["status"]).to_csv(cfg.path("raw_dir") / "runs_bad.csv", index=False)
    with pytest.raises(DatasetError):
        load_raw(cfg)


def test_synthetic_is_excluded_unless_requested(cfg):
    small_raw().to_csv(cfg.path("sample_dir") / "sample_runs_SYNTHETIC.csv", index=False)
    small_raw().iloc[:5].assign(data_origin="measured").to_csv(cfg.path("raw_dir") / "runs_x.csv", index=False)
    assert set(load_raw(cfg)["data_origin"]) == {"measured"}
    assert "synthetic_sample" in set(load_raw(cfg, include_synthetic=True)["data_origin"])
    path, rep = build_clean_dataset(cfg)
    assert rep["by_origin"] == {"measured": 5} and len(rep["sha256"]) == 64


def test_training_refuses_synthetic_without_flag(cfg, synth_df):
    with pytest.raises(InsufficientDataError):
        train_runtime(synth_df, cfg, "v9", cfg.path("models_dir"))


def test_runtime_model_metadata_and_baselines(trained):
    m = trained["runtime"]
    assert m["trained_on_synthetic"] is True and m["random_seed"] == 42 and m["log_residual_sigma"] > 0
    assert {"dummy_mean_log", "formula_n3_over_p", "linear_log", "random_forest"} <= set(m["cv_metrics"])
    best = m["cv_metrics"][m["algorithm"]]
    assert best["mape"] < m["cv_metrics"]["dummy_mean_log"]["mape"]       # must beat the baseline
    assert best["mape"] < 25 and "r2" in best and "rmse" in best and "mae" in best


def test_validation_groups_are_disjoint_from_training(cfg, synth_df):
    vm = validation_mask(synth_df, cfg, "runtime")
    keys = group_key(synth_df, "runtime")
    assert not (set(keys[vm]) & set(keys[~vm])) and vm.any() and (~vm).any()
    # deterministic: the same rows always land in the same split
    assert vm.equals(validation_mask(synth_df.sample(frac=1, random_state=1).sort_index(), cfg, "runtime"))


def test_training_is_reproducible(cfg, synth_df, tmp_path):
    a = train_runtime(synth_df, cfg, "v1", tmp_path / "a", "h", allow_synthetic=True)
    b = train_runtime(synth_df, cfg, "v1", tmp_path / "b", "h", allow_synthetic=True)
    assert a["cv_metrics"]["linear_log"]["mape"] == b["cv_metrics"]["linear_log"]["mape"]
    assert a["cv_metrics"]["random_forest"]["mape"] == pytest.approx(b["cv_metrics"]["random_forest"]["mape"])


def test_artifact_roundtrip(trained, synth_df):
    art = load_artifact(trained["dir"], "runtime", "v1")
    from hpcadvisor.features import RUNTIME_FEATURES
    sample = synth_df[synth_df.usable_runtime == 1].head(5)
    assert len(art["model"].predict(sample[RUNTIME_FEATURES])) == 5
    with pytest.raises(FileNotFoundError):
        load_artifact(trained["dir"], "runtime", "v99")


def test_risk_model_metrics_and_target(trained):
    m = trained["risk"]
    assert "job_failed = 1" in m["target"] and m["calibrated"] is False
    c = m["cv_metrics"][m["algorithm"]]
    assert c["recall"] > 0.8 and c["precision"] > 0.8 and c["tp"] + c["fn"] == c["positives"]
    assert m["class_counts"]["failed"] > 0 and m["imbalance_ratio"] >= 1


def test_risk_refuses_when_too_few_failures(cfg, synth_df, tmp_path):   # class-imbalance guard
    d = synth_df.copy()
    keep_fail = d.index[d.job_failed == 1][:3]
    d = d[(d.job_failed == 0) | d.index.isin(keep_fail)]
    with pytest.raises(InsufficientDataError) as e:
        train_risk(d, cfg, "v1", tmp_path, "h", allow_synthetic=True)
    assert "imbalance" in str(e.value)
