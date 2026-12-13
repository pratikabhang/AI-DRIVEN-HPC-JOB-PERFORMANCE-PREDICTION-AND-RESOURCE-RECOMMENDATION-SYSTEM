"""Learning engine for ANY application.

* Target: ln(runtime) and ln(peak memory per process). Strong scaling, size scaling and most HPC cost laws are
  power laws, i.e. LINEAR in log space -> a ridge "power-law" model extrapolates; tree models only interpolate.
* Candidates: geometric-mean dummy, power law, power law with pairwise interactions, power law + gradient-boosted
  residual correction ("hybrid"), gradient boosting, random forest.
* Selection: grouped cross-validation (repeats of one configuration never straddle train/test) AND an
  extrapolation test (train on the cheaper 70 % of the size range, test on the largest 30 %).
* Uncertainty: split-conformal intervals from the winner's out-of-fold residuals (empirical, distribution-free).
* Gate: a retrained model replaces the active one only if it is not worse on runs the old model never saw.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from ..config import Config, Hardware
from .appspec import AppSpec
from .store import Store, now

LN_FLOOR = 1e-6


class ModelError(Exception):
    pass


# ====================================================================== features
def design_matrix(spec: AppSpec, rows: list[dict]) -> pd.DataFrame:
    """One feature row per run. rows: dicts with params, ranks, threads, nodes, host_cores."""
    recs = []
    for r in rows:
        f: dict = {}
        for p in spec.params:
            v = r["params"].get(p.name, p.default)
            if p.numeric:
                x = float(v)
                f[f"p_{p.name}"] = math.log(max(x, LN_FLOOR)) if p.scale == "log" else x
            else:
                for c in p.choices:
                    f[f"c_{p.name}={c}"] = 1.0 if str(v) == c else 0.0
        ranks, threads = int(r.get("ranks") or 1), int(r.get("threads") or 1)
        workers = ranks * threads
        f["log_ranks"] = math.log(ranks)
        f["log_threads"] = math.log(threads)
        f["log_workers"] = math.log(workers)
        f["log_nodes"] = math.log(max(1, int(r.get("nodes") or 1)))
        hc = max(1, int(r.get("host_cores") or 1))
        f["oversub"] = max(0.0, workers / hc - 1.0)
        recs.append(f)
    return pd.DataFrame(recs).fillna(0.0)


def config_key(r: dict) -> str:
    return json.dumps([r["params"], r["ranks"], r["threads"]], sort_keys=True)


def work_proxy(spec: AppSpec, rows: list[dict]) -> np.ndarray | None:
    """Monotone proxy of the amount of work: sum over size parameters of the normalised position in the range."""
    sp = spec.size_params()
    if not sp:
        return None
    out = np.zeros(len(rows))
    for p in sp:
        lo, hi = float(p.min), float(p.max)
        for i, r in enumerate(rows):
            x = float(r["params"][p.name])
            if p.scale == "log" and lo > 0 and hi > lo:
                out[i] += (math.log(max(x, lo)) - math.log(lo)) / (math.log(hi) - math.log(lo))
            elif hi > lo:
                out[i] += (x - lo) / (hi - lo)
    return out


# ====================================================================== estimators (all: fit(DataFrame,y), predict)
class PowerLaw:
    """Ridge regression in log-log space (optionally with pairwise interactions)."""
    def __init__(self, interactions: bool = False, squares: bool = False):
        self.interactions = interactions
        self.squares = squares          # curvature in log space (cache / regime changes); extrapolates less safely

    def _expand(self, X: pd.DataFrame) -> np.ndarray:
        Z0 = (X.values - self.mu) / self.sd
        parts = [Z0]
        n0 = Z0.shape[1]
        if self.squares:
            sq = [i for i, c in enumerate(self.cols) if c.startswith("p_") or c == "log_workers"]
            if sq:
                parts.append(Z0[:, sq] ** 2)
        if self.interactions and n0 > 1:
            idx = [(i, j) for i in range(n0) for j in range(i + 1, n0)
                   if self.cols[i].startswith(("p_", "log_")) and self.cols[j].startswith(("p_", "log_"))]
            if idx:
                parts.append(np.column_stack([Z0[:, i] * Z0[:, j] for i, j in idx]))
        return np.hstack(parts)

    def fit(self, X: pd.DataFrame, y):
        self.cols = list(X.columns)
        self.mu = X.values.mean(0)
        sd = X.values.std(0)
        self.sd = np.where(sd < 1e-12, 1.0, sd)
        Z = self._expand(X)
        self.m = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(Z, y)
        return self

    def predict(self, X: pd.DataFrame):
        return self.m.predict(self._expand(X[self.cols]))


class OffsetPowerLaw:
    """y = a + power law, fitted as ln(exp(y) - a) with a = frac x smallest observed value: a constant part
    (process start-up, memory baseline) plus a scaling part - the typical shape of real programs."""
    def __init__(self, frac: float = 0.5, interactions: bool = False):
        self.frac, self.interactions = frac, interactions

    def fit(self, X, y):
        v = np.exp(np.asarray(y))
        self.a = self.frac * float(v.min())
        self.m = PowerLaw(self.interactions).fit(X, np.log(np.maximum(v - self.a, 1e-12)))
        return self

    def predict(self, X):
        return np.log(self.a + np.exp(self.m.predict(X)))


class Hybrid:
    """Power law (extrapolates) + shallow boosted trees on its residuals (fix local curvature)."""
    def __init__(self, interactions: bool = False):
        self.base = PowerLaw(interactions)

    def fit(self, X, y):
        self.base.fit(X, y)
        self.res = None
        if len(y) >= 20:
            r = np.asarray(y) - self.base.predict(X)
            self.res = GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.05, subsample=0.8,
                                                 min_samples_leaf=3, random_state=0).fit(X, r)
        return self

    def predict(self, X):
        p = self.base.predict(X)
        return p + (self.res.predict(X[self.base.cols]) if self.res is not None else 0.0)


class Tree:
    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, X, y):
        self.cols = list(X.columns)
        self.m = (GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.9,
                                            random_state=0) if self.kind == "gbr" else
                  RandomForestRegressor(n_estimators=200, min_samples_leaf=1, random_state=0, n_jobs=1)).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X[self.cols])


class Dummy:
    def fit(self, X, y):
        self.mu = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mu)


CANDIDATES = {"dummy": Dummy, "powerlaw": lambda: PowerLaw(False), "powerlaw_x": lambda: PowerLaw(True),
              "quad": lambda: PowerLaw(True, True), "offset50": lambda: OffsetPowerLaw(0.5), "offset90": lambda: OffsetPowerLaw(0.9),
              "hybrid": lambda: Hybrid(False), "hybrid_x": lambda: Hybrid(True),
              "gbr": lambda: Tree("gbr"), "rf": lambda: Tree("rf")}
MEM_CANDIDATES = ("dummy", "powerlaw", "powerlaw_x", "quad", "offset50", "offset90", "hybrid")
EXTRAPOLATING = {"dummy": False, "quad": True, "offset50": True, "offset90": True, "powerlaw": True, "powerlaw_x": True, "hybrid": True, "hybrid_x": True,
                 "gbr": False, "rf": False}


# ====================================================================== evaluation
def metrics_from_log(y_log, p_log) -> dict:
    t, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - t) / np.maximum(t, 1e-12) * 100
    ss_res = float(np.sum((y_log - p_log) ** 2))
    ss_tot = float(np.sum((y_log - np.mean(y_log)) ** 2)) or 1e-12
    return {"mape": float(np.mean(ape)), "mdape": float(np.median(ape)), "p90_ape": float(np.percentile(ape, 90)),
            "mae": float(np.mean(np.abs(p - t))), "r2_log": 1 - ss_res / ss_tot, "bias_log": float(np.median(p_log - y_log)),
            "n": int(len(t))}


def oof_predict(factory, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> np.ndarray | None:
    ug = np.unique(groups)
    if len(ug) < 3:
        return None
    splitter = LeaveOneGroupOut() if len(ug) <= 24 else GroupKFold(n_splits=min(8, len(ug)))
    oof = np.full(len(y), np.nan)
    for tr, te in splitter.split(X, y, groups):
        m = factory().fit(X.iloc[tr].reset_index(drop=True), y[tr])
        oof[te] = m.predict(X.iloc[te].reset_index(drop=True))
    return oof


def extrapolation_split(proxy: np.ndarray | None, groups: np.ndarray, frac: float = 0.7):
    if proxy is None:
        return None
    df = pd.DataFrame({"g": groups, "x": proxy}).groupby("g").x.mean()
    if len(df) < 8:
        return None
    thr = float(np.quantile(df.values, frac))
    test_groups = set(df.index[df.values > thr])
    te = np.array([g in test_groups for g in groups])
    if te.sum() < 3 or (~te).sum() < 8:
        return None
    return ~te, te


def _expand(pred, members, idx=None):
    """Per-configuration predictions -> one (actual, predicted) pair per INDIVIDUAL run of that configuration."""
    idx = list(range(len(pred))) if idx is None else list(idx)
    yt = np.concatenate([members[i] for i in idx])
    pp = np.concatenate([np.full(len(members[i]), pred[k]) for k, i in enumerate(idx)])
    return yt, pp


def evaluate_candidates(names, X, y, groups, proxy, members=None) -> dict:
    """X, y: one row per configuration (y = log of the median over repetitions); members[i] = log values of the
    individual runs of configuration i. Metrics are computed against the INDIVIDUAL runs (honest for one real job)."""
    out = {}
    members = members if members is not None else [np.array([v]) for v in y]
    split = extrapolation_split(proxy, groups)
    for name in names:
        fac = CANDIDATES[name]
        try:
            oof = oof_predict(fac, X, y, groups)
        except Exception as exc:                                    # a failing candidate must not stop training
            out[name] = {"error": str(exc)[:100]}
            continue
        if oof is None or not np.all(np.isfinite(oof)):
            out[name] = {"error": "too few configurations for cross-validation"}
            continue
        m = metrics_from_log(*_expand(oof, members))
        rec = {"cv": m, "oof": oof}
        if split is not None:
            tr, te = split
            ex = fac().fit(X[tr].reset_index(drop=True), y[tr])
            pe = ex.predict(X[te].reset_index(drop=True))
            rec["extrap"] = metrics_from_log(*_expand(pe, members, np.where(te)[0]))
        rec["score"] = (0.5 * (m["mape"] + rec["extrap"]["mape"]) if "extrap" in rec else m["mape"])
        out[name] = rec
    return out


def interval_offsets(resid, level: float) -> tuple[float, float]:
    """Log-space offsets (lo, hi) such that the true log-value lies in [pred+lo, pred+hi] with ~level coverage."""
    r = np.asarray(resid, dtype=float)
    n = len(r)
    if n < 5:
        return -0.5, 0.5
    a = (1 - level) / 2
    fac = math.sqrt((n + 1) / n)
    return float(np.quantile(r, a, method="lower")) * fac, float(np.quantile(r, 1 - a, method="higher")) * fac


# ====================================================================== bundle / training
@dataclass
class Fitted:
    algo: str
    model: object
    base: object                 # power-law model used outside the trained range
    cols: list
    oof_resid: list
    metrics: dict
    candidates: dict
    oof_pairs: list | None = None      # [[actual, predicted], ...] out-of-fold (for the accuracy plot)


def _fit_target(names, X, y, groups, proxy, members=None) -> Fitted:
    members = members if members is not None else [np.array([v]) for v in y]
    ev = evaluate_candidates(names, X, y, groups, proxy, members)
    ok = {k: v for k, v in ev.items() if "score" in v}
    if not ok:
        raise ModelError("could not cross-validate any model (need at least 3 distinct configurations)")
    simplicity = ["dummy", "powerlaw", "offset50", "offset90", "hybrid", "powerlaw_x", "hybrid_x", "quad", "gbr", "rf"]
    top = min(v["score"] for v in ok.values())
    # parsimony rule: the SIMPLEST model within 25 % (+0.5 points) of the best score - flexible models must earn their place
    best = min((k for k in ok if ok[k]["score"] <= top * 1.25 + 0.5), key=lambda k: simplicity.index(k) if k in simplicity else 99)
    final = CANDIDATES[best]().fit(X, y)
    base = PowerLaw(False).fit(X, y)
    rec = ok[best]
    yt_all, pp_all = _expand(rec["oof"], members)
    resid = (yt_all - pp_all).tolist()                      # single-run residuals -> intervals are valid for ONE job
    met = {"algo": best, "cv_mape": rec["cv"]["mape"], "cv_mdape": rec["cv"]["mdape"], "cv_p90": rec["cv"]["p90_ape"],
           "cv_mae": rec["cv"]["mae"], "cv_r2_log": rec["cv"]["r2_log"], "bias_log": rec["cv"]["bias_log"],
           "score": rec["score"], "n": int(len(yt_all)), "n_configs": int(len(y))}
    if "extrap" in rec:
        met.update(extrap_mape=rec["extrap"]["mape"], extrap_mdape=rec["extrap"]["mdape"], extrap_n=rec["extrap"]["n"])
    cands = {k: {"cv_mape": v["cv"]["mape"], "cv_mdape": v["cv"]["mdape"],
                 "extrap_mape": v.get("extrap", {}).get("mape"), "score": v["score"]} if "score" in v else v
             for k, v in ev.items()}
    pairs = [[round(float(math.exp(a)), 6), round(float(math.exp(b)), 6)] for a, b in zip(yt_all, pp_all)]
    return Fitted(best, final, base, list(X.columns), resid, met, cands, pairs), rec["oof"]


def usable_runs(spec: AppSpec, store: Store, cfg: Config) -> list[dict]:
    mn = float(cfg["generic"]["min_runtime_sec"])
    out = []
    for r in store.runs(spec.name, "SUCCESS"):
        if r["runtime_sec"] and r["runtime_sec"] >= mn and set(r["params"]) >= {p.name for p in spec.params}:
            out.append(r)
    return out


def aggregate_runs(rows: list[dict], key: str) -> tuple[list[dict], list[np.ndarray]]:
    """One row per configuration: median of the repetitions (cleaner label); members keep every individual run."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(config_key(r), []).append(r)
    agg, members = [], []
    for g in groups.values():
        vals = np.array([r[key] for r in g], dtype=float)
        a = dict(g[0])
        a[key] = float(np.median(vals))
        agg.append(a)
        members.append(np.log(np.maximum(vals, 1e-4)))
    return agg, members


def novelty_reference(X: pd.DataFrame) -> dict:
    """Standardised positions of the profiled configurations (inputs + total workers) and their typical spacing."""
    cols = [c for c in X.columns if c.startswith("p_") or c == "log_workers"]
    Xs = X[cols].values.astype(float)
    mu, sd = Xs.mean(0), Xs.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (Xs - mu) / sd
    if len(Z) < 3:
        return {"cols": cols, "mu": mu, "sd": sd, "Z": Z, "nn_med": 1.0}
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return {"cols": cols, "mu": mu, "sd": sd, "Z": Z.astype(np.float32), "nn_med": float(max(np.median(d.min(1)), 1e-6))}


def train_app(spec: AppSpec, store: Store, cfg: Config, hw: Hardware, promote: str = "auto") -> dict:
    """Train runtime (+ memory) models from the stored runs. promote: auto (gated) | always | never."""
    g = cfg["generic"]
    rows = usable_runs(spec, store, cfg)
    if len(rows) < int(g["min_runs_to_train"]):
        raise ModelError(f"{len(rows)} successful runs of '{spec.name}'; at least {g['min_runs_to_train']} are needed "
                         f"(run the profiling campaign: `hpcadv app profile {spec.name}`)")
    for r in rows:
        r.setdefault("host_cores", None)
        r["host_cores"] = r["host_cores"] or hw.cores_per_node
    agg, members = aggregate_runs(rows, "runtime_sec")
    X = design_matrix(spec, agg)
    y = np.log(np.array([r["runtime_sec"] for r in agg]))
    groups = np.array([config_key(r) for r in agg])
    proxy = work_proxy(spec, agg)
    fit, oof = _fit_target(list(CANDIDATES), X, y, groups, proxy, members)
    # ---- memory model (peak RSS per process), only when the measurements exist
    mem_fit = None
    mrows = [r for r in rows if r.get("peak_rss_gb") and r["peak_rss_gb"] > 0]
    if len(mrows) >= max(8, int(g["min_runs_to_train"]) * 0.8):
        magg, mmem = aggregate_runs(mrows, "peak_rss_gb")
        Xm = design_matrix(spec, magg)
        ym = np.log(np.maximum(np.array([r["peak_rss_gb"] for r in magg]), 1e-4))
        try:
            mem_fit, _ = _fit_target(MEM_CANDIDATES, Xm, ym, np.array([config_key(r) for r in magg]), work_proxy(spec, magg), mmem)
        except ModelError:
            mem_fit = None
    ranges = {}
    for p in spec.params:
        if p.numeric:
            vals = [float(r["params"][p.name]) for r in rows]
            ranges[p.name] = [min(vals), max(vals)]
        else:
            ranges[p.name] = sorted({str(r["params"][p.name]) for r in rows})
    ranges["_ranks"] = [min(r["ranks"] for r in rows), max(r["ranks"] for r in rows)]
    ranges["_threads"] = [min(r["threads"] for r in rows), max(r["threads"] for r in rows)]
    run_ids = [r["id"] for r in rows]
    bundle = {"app": spec.name, "spec_version": spec.version, "runtime": fit, "memory": mem_fit, "ranges": ranges,
              "trained_at": now(), "run_ids": run_ids, "n_rows": len(rows),
              "level": float(g["interval_level"]), "n_configs": len(agg), "novelty": novelty_reference(X)}
    # ---- promotion gate
    old = store.active_model(spec.name, "runtime")
    decision, note = True, "first model" if old is None else ""
    if old is not None and promote == "auto":
        agg_index = {config_key(r): i for i, r in enumerate(agg)}
        decision, note = _gate(spec, store, cfg, old, rows, fit, oof, agg_index)
    elif promote == "never":
        decision, note = False, "promotion disabled"
    status = "active" if decision else "rejected"
    ver_next = (max([m["version"] for m in store.models(spec.name) if m["kind"] == "runtime"] or [0])) + 1
    mdir = cfg.path("generic_models_dir") / spec.name
    mdir.mkdir(parents=True, exist_ok=True)
    path = mdir / f"v{ver_next}.joblib"
    joblib.dump(bundle, path)
    meta = {"runtime": {**fit.metrics, "candidates": fit.candidates},
            "memory": ({**mem_fit.metrics, "candidates": mem_fit.candidates} if mem_fit else None),
            "ranges": ranges, "n_rows": len(rows), "trained_at": bundle["trained_at"], "note": note}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    v = store.add_model(spec.name, "runtime", fit.algo, len(rows), meta, str(path), status, note)
    if mem_fit and decision:
        store.add_model(spec.name, "memory", mem_fit.algo, len(mrows), {**mem_fit.metrics}, str(path), "active", note)
    return {"version": v, "promoted": decision, "note": note, "runtime": meta["runtime"], "memory": meta["memory"],
            "n_rows": len(rows)}


def _gate(spec, store, cfg, old: dict, rows, fit: Fitted, oof, agg_index) -> tuple[bool, str]:
    try:
        ob = joblib.load(old["path"])
    except Exception:                                   # missing / corrupt old artifact
        return True, "previous model unreadable"
    seen = set(ob.get("run_ids", []))
    idx = [i for i, r in enumerate(rows) if r["id"] not in seen]
    if len(idx) >= 3:
        sub = [rows[i] for i in idx]
        yt = np.log(np.array([r["runtime_sec"] for r in sub]))
        Xs = design_matrix(spec, sub)
        pold = _predict_log(ob["runtime"], Xs, ob["ranges"], spec, sub)
        old_m = metrics_from_log(yt, pold)["mape"]
        new_m = metrics_from_log(yt, np.array([oof[agg_index[config_key(rows[i])]] for i in idx]))["mape"]
        ok = new_m <= old_m * 1.05
        return ok, (f"on {len(idx)} runs unseen by the old model: new {new_m:.1f}% vs old {old_m:.1f}% MAPE -> "
                    + ("promoted" if ok else "kept old model"))
    ok = fit.metrics["score"] <= float(old["metrics"]["runtime"]["score"]) * 1.0
    return ok, ("no new runs; " + ("candidate is better" if ok else "candidate is not better") + " by CV score")


def _predict_log(fit: Fitted, X: pd.DataFrame, ranges: dict, spec: AppSpec, rows: list[dict]) -> np.ndarray:
    X = X.reindex(columns=fit.cols, fill_value=0.0)
    p = fit.model.predict(X)
    if not EXTRAPOLATING.get(fit.algo, False):
        for i, r in enumerate(rows):
            if _excess(spec, r, ranges)[0] > 0:
                p[i] = fit.base.predict(X.iloc[[i]])[0]            # trees plateau outside the range: use the power law
    return p


def _excess(spec: AppSpec, r: dict, ranges: dict) -> tuple[float, list[str]]:
    """(largest log2-fold distance outside the trained range, descriptions)."""
    worst, notes = 0.0, []
    for p in spec.params:
        rg = ranges.get(p.name)
        if not rg:
            continue
        if p.numeric:
            lo, hi, x = rg[0], rg[1], float(r["params"][p.name])
            if x > hi * 1.0001 or x < lo * 0.9999:
                f = (x / hi if x > hi else lo / x) if min(lo, x, hi) > 0 else 2.0
                worst = max(worst, math.log2(max(f, 1.0)))
                notes.append(f"{p.name}={x:g} is outside the profiled range [{lo:g}, {hi:g}]")
        elif str(r["params"][p.name]) not in rg:
            worst = max(worst, 1.0)
            notes.append(f"option {p.name}={r['params'][p.name]} was never profiled")
    for key, label in (("_ranks", "ranks"), ("_threads", "threads")):
        lo, hi = ranges[key]
        x = int(r["ranks" if key == "_ranks" else "threads"])
        if x > hi:
            worst = max(worst, math.log2(x / hi))
            notes.append(f"{label}={x} is above the profiled maximum {hi}")
    return worst, notes


# ====================================================================== prediction
class AppModel:
    def __init__(self, bundle: dict, spec: AppSpec, version: int = 0):
        self.b, self.spec, self.version = bundle, spec, version

    @classmethod
    def load(cls, store: Store, spec: AppSpec) -> "AppModel | None":
        m = store.active_model(spec.name, "runtime")
        if not m:
            return None
        try:
            return cls(joblib.load(m["path"]), spec, m["version"])
        except Exception:
            return None

    @property
    def metrics(self) -> dict:
        return self.b["runtime"].metrics

    def predict(self, values: dict, ranks: int = 1, threads: int = 1, nodes: int = 1, host_cores: int = 1) -> dict:
        spec = self.spec
        values = spec.validate_values(values)
        row = {"params": values, "ranks": ranks, "threads": threads, "nodes": nodes, "host_cores": host_cores}
        X = design_matrix(spec, [row])
        rt, rs = self.b["runtime"], self.b["memory"]
        mu = float(_predict_log(rt, X, self.b["ranges"], spec, [row])[0])
        excess, notes = _excess(spec, row, self.b["ranges"])
        nov = self.novelty(X)
        if nov > 3:
            notes.append(f"far from every profiled configuration ({nov:.1f}x the typical spacing): add runs near these inputs")
        widen = 0.15 * excess + min(0.4, 0.06 * max(0.0, nov - 1.5))   # +15 % per doubling outside the range, more when isolated
        lo, hi = interval_offsets(rt.oof_resid, self.b["level"])
        out = {"runtime": math.exp(mu), "lower": math.exp(mu + lo - widen), "upper": math.exp(mu + hi + widen),
               "log_sigma": float(np.std(rt.oof_resid)), "resid": rt.oof_resid, "shift": widen,
               "model_version": self.version, "source": f"trained:{rt.algo}", "excess_log2": excess,
               "warnings": list(notes)}
        if rs is not None:
            Xm = design_matrix(spec, [row])
            mm = float(_predict_log(rs, Xm, self.b["ranges"], spec, [row])[0])
            mlo, mhi = interval_offsets(rs.oof_resid, self.b["level"])
            out.update(rss_gb=math.exp(mm), rss_upper_gb=math.exp(mm + mhi + widen), rss_resid=rs.oof_resid)
        out["novelty"] = nov
        out["confidence"], out["confidence_reason"] = self.confidence(excess, nov)
        return out

    def novelty(self, X: pd.DataFrame) -> float:
        nv = self.b.get("novelty")
        if not nv:
            return 0.0
        z = (X[nv["cols"]].values.astype(float) - nv["mu"]) / nv["sd"]
        d = float(np.sqrt(((nv["Z"] - z[0]) ** 2).sum(1)).min())
        return d / nv["nn_med"]

    def confidence(self, excess: float, nov: float = 0.0) -> tuple[str, str]:
        m, n = self.metrics, self.b["n_rows"]
        ext = m.get("extrap_mape")
        if excess > math.log2(1.5) or n < 15 or nov > 5:
            return "low", ("prediction is far outside the profiled range" if excess > math.log2(1.5)
                           else (f"only {n} training runs" if n < 15 else "far from every profiled configuration"))
        if m["cv_mdape"] <= 10 and (ext is None or ext <= 20) and excess == 0 and nov <= 3:
            return "high", f"median cross-validated error {m['cv_mdape']:.1f}%"
        if m["cv_mdape"] <= 20:
            return "medium", f"median cross-validated error {m['cv_mdape']:.1f}%" + (", slightly outside the range" if excess else "")
        return "low", f"median cross-validated error {m['cv_mdape']:.1f}% is high (noisy application or too little data)"
