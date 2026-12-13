"""Runtime regression + job-risk classification: training, evaluation, persistence.

Leakage control: rows are grouped (runtime: application+size, risk: application+size+workers) so that
repetitions/related configurations never straddle a train/test boundary. A FIXED hash-based validation set
(~20 % of the groups) is never used for fitting any production model, which makes old and new model versions
comparable on the same unseen data (promotion gate)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (confusion_matrix, mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support, r2_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Config
from .features import CAT, RISK_FEATURES, RISK_NUM, RUNTIME_FEATURES, RUNTIME_NUM

RT_LINEAR_NUM = ["log_n", "log_workers", "log_nodes", "oversub_ratio"]   # log-linear power-law model (can extrapolate)
BASELINES = {"dummy_mean_log", "formula_n3_over_p", "dummy_prior"}
RF_GRID = {"regressor__m__min_samples_leaf": [1, 3], "regressor__m__max_features": [1.0, 0.6]}


class InsufficientDataError(RuntimeError):
    pass


class FormulaBaseline(BaseEstimator, RegressorMixin):
    """T = k * n^3 / workers (theory-only baseline from the synopsis); k = median(y / (n^3/p))."""

    def fit(self, X, y):
        base = np.exp(3 * X["log_n"].to_numpy() - X["log_workers"].to_numpy())
        self.k_ = float(np.median(np.asarray(y) / base))
        return self

    def predict(self, X):
        return self.k_ * np.exp(3 * X["log_n"].to_numpy() - X["log_workers"].to_numpy())


def _pre(num: list[str], drop=None) -> ColumnTransformer:
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", drop=drop), CAT),
                              ("num", StandardScaler(), num)])


def _ttr(est, num, drop=None):
    return TransformedTargetRegressor(regressor=Pipeline([("pre", _pre(num, drop)), ("m", est)]),
                                      func=np.log, inverse_func=np.exp)


def runtime_candidates(seed: int) -> dict:
    return {
        "dummy_mean_log": _ttr(DummyRegressor(), RUNTIME_NUM),
        "formula_n3_over_p": FormulaBaseline(),
        "linear_log": _ttr(LinearRegression(), RT_LINEAR_NUM, drop="first"),
        "random_forest": _ttr(RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1), RUNTIME_NUM),
    }


def risk_candidates(seed: int) -> dict:
    return {
        "dummy_prior": Pipeline([("pre", _pre(RISK_NUM)), ("m", DummyClassifier(strategy="prior"))]),
        "logistic_regression": Pipeline([("pre", _pre(RISK_NUM)),
                                         ("m", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        "random_forest": Pipeline([("pre", _pre(RISK_NUM)),
                                   ("m", RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                                class_weight="balanced_subsample",
                                                                random_state=seed, n_jobs=1))]),
    }


# ------------------------------------------------------------------ utilities
def group_key(d: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "runtime":
        return d["application"] + "|" + d["input_size"].astype(str)
    return d["application"] + "|" + d["input_size"].astype(str) + "|" + d["workers"].astype(str)


def validation_mask(d: pd.DataFrame, cfg: Config, kind: str) -> pd.Series:
    """Fixed, stable hash split: a group is a validation group iff hash(salt+key) falls in the first x %."""
    salt, frac = cfg["models"]["validation_salt"], cfg["models"]["validation_fraction"]

    def in_val(key: str) -> bool:
        return int(hashlib.sha1(f"{salt}|{kind}|{key}".encode()).hexdigest()[:8], 16) % 1000 < frac * 1000

    return group_key(d, kind).map(in_val)


def reg_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) == 0:
        return {"n": 0}
    p = np.clip(p, 1e-9, None)
    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, p)),
            "rmse": float(math.sqrt(mean_squared_error(y, p))),
            "mape": float(np.mean(np.abs(y - p) / y) * 100),
            "r2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
            "r2_log": float(r2_score(np.log(y), np.log(p))) if len(y) > 1 else float("nan")}


def cls_metrics(y, proba, thr: float = 0.5) -> dict:
    y = np.asarray(y, int)
    pred = (np.asarray(proba) >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y, proba)) if len(set(y)) == 2 else float("nan")
    return {"n": int(len(y)), "positives": int(y.sum()), "precision": float(pr[0]), "recall": float(rc[0]),
            "f1": float(f1[0]), "accuracy": float((pred == y).mean()), "roc_auc": auc,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def next_version(models_dir: Path, kind: str) -> str:
    nums = [int(m.group(1)) for f in Path(models_dir).glob(f"{kind}_v*.joblib")
            if (m := re.match(rf"{kind}_v(\d+)\.joblib", f.name))]
    return f"v{max(nums, default=0) + 1}"


def load_active(models_dir: Path) -> dict:
    p = Path(models_dir) / "active.json"
    return json.loads(p.read_text()) if p.exists() else {}


def set_active(models_dir: Path, kind: str, version: str | None) -> None:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    cur = load_active(models_dir)
    cur[kind] = version
    (models_dir / "active.json").write_text(json.dumps(cur, indent=2))


def load_artifact(models_dir: Path, kind: str, version: str) -> dict:
    p = Path(models_dir) / f"{kind}_{version}.joblib"
    if not p.exists():
        raise FileNotFoundError(f"model artifact missing: {p}")
    return joblib.load(p)


def _tune_fit(name: str, est, X, y, g, seed: int):
    if name == "random_forest" and g.nunique() >= 3:
        gs = GridSearchCV(est, RF_GRID, cv=GroupKFold(n_splits=min(3, g.nunique())),
                          scoring="neg_mean_absolute_percentage_error", n_jobs=1)
        gs.fit(X, y, groups=g)
        return gs.best_estimator_
    return clone(est).fit(X, y)


def _split(d: pd.DataFrame, cfg: Config, kind: str):
    vm = validation_mask(d, cfg, kind)
    return d[~vm], d[vm]


def _data_origin_info(d: pd.DataFrame) -> dict:
    return {k: int(v) for k, v in d["data_origin"].value_counts().items()}


# ------------------------------------------------------------------ runtime model
def train_runtime(df: pd.DataFrame, cfg: Config, version: str, models_dir: Path, data_hash: str = "",
                  allow_synthetic: bool = False) -> dict:
    seed = cfg["models"]["seed"]
    d = df[df["usable_runtime"] == 1]
    if not allow_synthetic:
        d = d[d["data_origin"] == "measured"]
    d = d.reset_index(drop=True)
    if len(d) < cfg["models"]["min_runtime_rows"] or d["input_size"].nunique() < 4:
        raise InsufficientDataError(f"need >= {cfg['models']['min_runtime_rows']} successful measured rows "
                                    f"and >= 4 distinct sizes; have {len(d)} rows")
    t0 = time.time()
    train, val = _split(d, cfg, "runtime")
    if train["input_size"].nunique() < 4:
        raise InsufficientDataError("too few distinct training sizes after the fixed validation split")
    X, y, g = train[RUNTIME_FEATURES], train["runtime_sec"], group_key(train, "runtime")
    cands = runtime_candidates(seed)

    cv, oof_store = {}, {}
    n_splits = min(5, g.nunique())
    for name, est in cands.items():                       # grouped, nested-tuned cross-validation
        oof = np.full(len(train), np.nan)
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
            m = _tune_fit(name, est, X.iloc[tr], y.iloc[tr], g.iloc[tr], seed)
            oof[te] = m.predict(X.iloc[te])
        cv[name] = reg_metrics(y, oof)
        oof_store[name] = oof

    # extrapolation test: fit on the smaller sizes, test on the largest ~20 % of sizes
    sizes = np.sort(d["input_size"].unique())
    k = max(1, round(0.2 * len(sizes)))
    cut = sizes[-k]
    ex_tr, ex_te = d[d["input_size"] < cut], d[d["input_size"] >= cut]
    extrap = {}
    if len(ex_tr) >= 10 and ex_tr["input_size"].nunique() >= 3 and len(ex_te):
        for name, est in cands.items():
            m = clone(est).fit(ex_tr[RUNTIME_FEATURES], ex_tr["runtime_sec"])
            extrap[name] = reg_metrics(ex_te["runtime_sec"], m.predict(ex_te[RUNTIME_FEATURES]))
        extrap["_test_sizes"] = [int(s) for s in sizes[-k:]]
        extrap["_train_max_size"] = int(ex_tr["input_size"].max())

    fits = {name: _tune_fit(name, est, X, y, g, seed) for name, est in cands.items()}
    validation = {}
    if len(val):
        for name, m in fits.items():
            validation[name] = reg_metrics(val["runtime_sec"], m.predict(val[RUNTIME_FEATURES]))
    best = min(cv, key=lambda n: (cv[n]["mape"], cv[n]["rmse"]))
    resid = np.log(y.to_numpy()) - np.log(np.clip(oof_store[best], 1e-9, None))
    sigma = float(np.std(resid))

    rf = fits["random_forest"].regressor_
    names = rf.named_steps["pre"].get_feature_names_out()
    importance = dict(zip(map(str, names), map(float, rf.named_steps["m"].feature_importances_)))

    meta = {
        "kind": "runtime", "version": version, "algorithm": best, "is_baseline": best in BASELINES,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "random_seed": seed,
        "sklearn_version": sklearn.__version__, "data_hash": data_hash, "features": RUNTIME_FEATURES,
        "n_train": int(len(train)), "n_validation": int(len(val)), "n_usable_total": int(len(d)),
        "train_size_range": [int(train["input_size"].min()), int(train["input_size"].max())],
        "train_groups": int(g.nunique()), "validation_groups": int(group_key(val, "runtime").nunique()) if len(val) else 0,
        "cv_metrics": cv, "validation_metrics": validation, "extrapolation_metrics": extrap,
        "selected_by": "lowest grouped-CV MAPE on the training groups",
        "log_residual_sigma": sigma, "upper_bound": "pred * exp(1.2816 * sigma) (approx. 90th percentile, NOT calibrated)",
        "rf_best_params": getattr(getattr(fits["random_forest"], "regressor_", None), "named_steps", {}).get("m").get_params()
        if hasattr(fits["random_forest"], "regressor_") else {},
        "rf_feature_importance": importance, "data_origin_counts": _data_origin_info(d),
        "trained_on_synthetic": bool((d["data_origin"] != "measured").any()),
        "train_seconds": round(time.time() - t0, 2),
        "limitations": ["valid only for the machine the data was measured on",
                        "tree models cannot predict outside the training size range (linear fallback is used)",
                        "validation groups are held out and never used for fitting"],
    }
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    art = {"model": fits[best], "fallback_model": fits["linear_log"], "meta": meta}
    joblib.dump(art, models_dir / f"runtime_{version}.joblib")
    (models_dir / f"runtime_{version}.json").write_text(json.dumps(meta, indent=2, default=str))
    oof_df = train[["application", "input_size", "workers", "runtime_sec"]].copy()
    oof_df["predicted_sec"] = oof_store[best]
    oof_df.to_csv(models_dir / f"runtime_{version}_oof.csv", index=False)
    meta["artifact_path"] = str(models_dir / f"runtime_{version}.joblib")
    return meta


def eval_runtime_on(art: dict, d_val: pd.DataFrame) -> dict:
    d_val = d_val[d_val["usable_runtime"] == 1]
    if d_val.empty:
        return {"n": 0}
    return reg_metrics(d_val["runtime_sec"], art["model"].predict(d_val[RUNTIME_FEATURES]))


# ------------------------------------------------------------------ risk model
def _heuristic_eval(d: pd.DataFrame) -> dict:
    """Evaluate the transparent rules on the dataset (rule: memory below need OR limit below measured median)."""
    ok = d[d["status"] == "SUCCESS"]
    med = ok.groupby(["application", "input_size", "workers"])["runtime_sec"].median()
    ref = pd.Series([med.get((a, n, w), np.nan) for a, n, w in zip(d["application"], d["input_size"], d["workers"])],
                    index=d.index)
    pred = ((d["mem_ratio"] < 1.0) | (d["time_limit_sec"] < ref)).astype(int)
    return cls_metrics(d["job_failed"], pred.to_numpy(), 0.5)


def train_risk(df: pd.DataFrame, cfg: Config, version: str, models_dir: Path, data_hash: str = "",
               allow_synthetic: bool = False) -> dict:
    seed = cfg["models"]["seed"]
    d = df[df["usable_risk"] == 1]
    if not allow_synthetic:
        d = d[d["data_origin"] == "measured"]
    d = d.reset_index(drop=True)
    n_pos, n_neg = int(d["job_failed"].sum()), int((1 - d["job_failed"]).sum())
    need = cfg["models"]["min_failure_rows"]
    if n_pos < need or n_neg < need:
        raise InsufficientDataError(
            f"class imbalance/insufficient failures: {n_pos} failed vs {n_neg} successful runs "
            f"(need >= {need} of each). Using heuristic rules until more measured failures exist.")
    t0 = time.time()
    train, val = _split(d, cfg, "risk")
    if train["job_failed"].sum() < 5 or (1 - train["job_failed"]).sum() < 5:
        raise InsufficientDataError("fixed validation split leaves too few failures in the training groups")
    X, y, g = train[RISK_FEATURES], train["job_failed"], group_key(train, "risk")
    cands = risk_candidates(seed)
    k = int(min(5, max(2, train["job_failed"].sum() // 3), g.nunique()))
    cv, oof_store = {}, {}
    for name, est in cands.items():
        oof = np.zeros(len(train))
        for tr, te in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y, g):
            m = clone(est).fit(X.iloc[tr], y.iloc[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1] if len(m.classes_) == 2 else 0.0
        cv[name] = cls_metrics(y, oof)
        oof_store[name] = oof
    fits = {n: clone(e).fit(X, y) for n, e in cands.items()}
    validation = {}
    if len(val) and val["job_failed"].nunique() == 2:
        for n, m in fits.items():
            validation[n] = cls_metrics(val["job_failed"], m.predict_proba(val[RISK_FEATURES])[:, 1])
    elif len(val):
        validation["_note"] = "validation groups contain only one class; metrics not defined"
    best = max(cv, key=lambda n: (cv[n]["f1"], cv[n]["recall"]))
    rf = fits["random_forest"]
    imp = dict(zip(map(str, rf.named_steps["pre"].get_feature_names_out()),
                   map(float, rf.named_steps["m"].feature_importances_)))
    meta = {
        "kind": "risk", "version": version, "algorithm": best, "is_baseline": best in BASELINES,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "random_seed": seed,
        "sklearn_version": sklearn.__version__, "data_hash": data_hash, "features": RISK_FEATURES,
        "target": "job_failed = 1 when the measured outcome is OUT_OF_MEMORY, TIMEOUT or FAILED; 0 for SUCCESS",
        "n_train": int(len(train)), "n_validation": int(len(val)), "n_usable_total": int(len(d)),
        "class_counts": {"failed": n_pos, "success": n_neg},
        "imbalance_ratio": round(max(n_pos, n_neg) / max(1, min(n_pos, n_neg)), 2),
        "class_weight": "balanced", "cv_metrics": cv, "validation_metrics": validation,
        "heuristic_rules_metrics": _heuristic_eval(d), "selected_by": "highest grouped-CV F1 (failure class)",
        "calibrated": False, "probability_note": "scores are NOT calibrated probabilities (calibration not evaluated)",
        "rf_feature_importance": imp, "data_origin_counts": _data_origin_info(d),
        "trained_on_synthetic": bool((d["data_origin"] != "measured").any()),
        "train_seconds": round(time.time() - t0, 2),
    }
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fits[best], "meta": meta}, models_dir / f"risk_{version}.joblib")
    (models_dir / f"risk_{version}.json").write_text(json.dumps(meta, indent=2, default=str))
    oof_df = train[["application", "input_size", "workers", "memory_gb", "time_limit_sec", "status", "job_failed"]].copy()
    oof_df["failure_score"] = oof_store[best]
    oof_df.to_csv(models_dir / f"risk_{version}_oof.csv", index=False)
    meta["artifact_path"] = str(models_dir / f"risk_{version}.joblib")
    return meta


def eval_risk_on(art: dict, d_val: pd.DataFrame) -> dict:
    d_val = d_val[d_val["usable_risk"] == 1]
    if d_val.empty or d_val["job_failed"].nunique() < 2:
        return {"n": int(len(d_val)), "f1": float("nan"), "recall": float("nan")}
    return cls_metrics(d_val["job_failed"], art["model"].predict_proba(d_val[RISK_FEATURES])[:, 1])
