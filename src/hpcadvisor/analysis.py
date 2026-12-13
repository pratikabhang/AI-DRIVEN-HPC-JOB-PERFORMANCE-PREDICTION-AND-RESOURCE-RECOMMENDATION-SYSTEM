"""Performance analysis (runtime, speedup, efficiency, Karp-Flatt, Amdahl, weak scaling) and figures."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"matmul_seq": "#555555", "matmul_omp": "#1f77b4", "matmul_mpi": "#d62728"}


def speedup(t_ref: float, t_par: float) -> float:
    return t_ref / t_par


def efficiency(s: float, units: int) -> float:
    return s / units


def karp_flatt(s: float, p: int) -> float | None:
    """Experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p); undefined for p = 1."""
    return None if p <= 1 else (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


def amdahl(f: float, p: int) -> float:
    return 1.0 / ((1 - f) + f / p)


def amdahl_table(fs=(0.95, 0.99), ps=(1, 2, 4, 8)) -> pd.DataFrame:
    return pd.DataFrame([{"p": p, **{f"S_f{f}": amdahl(f, p) for f in fs},
                          **{f"E_f{f}": amdahl(f, p) / p for f in fs}} for p in ps])


def performance_table(clean: pd.DataFrame) -> pd.DataFrame:
    """One row per (application, size, workers): median runtime, spread, speedup/efficiency/Karp-Flatt.
    Speedup = T_sequential(n) / T(p) with processing units p = threads x MPI processes."""
    d = clean[(clean["usable_runtime"] == 1) & (clean["data_origin"] == "measured") & (clean["sweep"] == "runtime")]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["application", "input_size", "workers"])
    t = g["runtime_sec"].agg(median="median", std="std", reps="count").reset_index()
    t["rel_spread_pct"] = (t["std"] / t["median"] * 100).fillna(0.0)
    t1_seq = t[t.application == "matmul_seq"].set_index("input_size")["median"]
    t1_self = t[t.workers == 1].set_index(["application", "input_size"])["median"]
    t["speedup_seq"] = [t1_seq.get(n, np.nan) / m for n, m in zip(t.input_size, t["median"])]
    t["efficiency_seq"] = t["speedup_seq"] / t["workers"]
    t["speedup_self"] = [t1_self.get((a, n), np.nan) / m for a, n, m in zip(t.application, t.input_size, t["median"])]
    t["efficiency_self"] = t["speedup_self"] / t["workers"]
    t["karp_flatt"] = [karp_flatt(s, int(w)) if pd.notna(s) else None for s, w in zip(t.speedup_self, t.workers)]
    hc = d.groupby(["application", "input_size", "workers"])["host_cores"].first().reset_index(drop=True)
    t["host_cores"] = hc.values
    t["oversubscribed"] = (t["workers"] > t["host_cores"]).astype(int)
    return t


def weak_scaling_table(perf: pd.DataFrame, tol: float = 0.03) -> pd.DataFrame:
    """Weak scaling: work per worker constant => n(p) = n0 * p^(1/3). Efficiency = T(1, n0) / T(p, n(p))."""
    rows = []
    for app in ("matmul_omp", "matmul_mpi"):
        a = perf[perf.application == app]
        if a.empty:
            continue
        for n0 in sorted(a[a.workers == 1].input_size.unique()):
            base = a[(a.workers == 1) & (a.input_size == n0)]["median"].iloc[0]
            for p in sorted(a.workers.unique()):
                want = n0 * p ** (1 / 3)
                cand = a[a.workers == p]
                if cand.empty:
                    continue
                i = (cand.input_size - want).abs().idxmin()
                if abs(cand.loc[i, "input_size"] - want) / want <= tol:
                    rows.append({"application": app, "n0": int(n0), "workers": int(p),
                                 "input_size": int(cand.loc[i, "input_size"]),
                                 "runtime_sec": cand.loc[i, "median"], "weak_efficiency": base / cand.loc[i, "median"]})
    w = pd.DataFrame(rows)
    return w[w.groupby(["application", "n0"])["workers"].transform("count") >= 2] if len(w) else w


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _note(perf: pd.DataFrame) -> str:
    hc = int(perf["host_cores"].iloc[0]) if len(perf) else 1
    return f"measured on a {hc}-core machine; workers > {hc} are OVERSUBSCRIBED (ringed markers)"


def plot_runtime(perf, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for (app, w), grp in perf.groupby(["application", "workers"]):
        if app == "matmul_seq" or w in (1, perf[perf.application == app].workers.max()):
            ax.plot(grp.input_size, grp["median"], marker="o", label=f"{app.split('_')[1]} p={w}", color=COLORS[app],
                    alpha=0.9 if w == 1 else 0.6, ls="-" if w == 1 else "--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("matrix size n"); ax.set_ylabel("median runtime (s)")
    ax.set_title("Runtime vs problem size (log-log, slope ~3 expected)", fontsize=10); ax.grid(alpha=.3); ax.legend(fontsize=7)
    return _save(fig, out / "runtime_vs_size.png")


def _scaling_plot(perf, col, ylabel, title, fname, out, ideal):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, app in zip(axes, ("matmul_omp", "matmul_mpi")):
        for n in sorted(perf.input_size.unique())[-4:]:
            g = perf[(perf.application == app) & (perf.input_size == n)].sort_values("workers")
            if g.empty:
                continue
            ax.plot(g.workers, g[col], marker="o", label=f"n={n}")
            ov = g[g.oversubscribed == 1]
            ax.scatter(ov.workers, ov[col], s=70, facecolors="none", edgecolors="k", zorder=5)
        ws = sorted(perf.workers.unique())
        if ideal:
            ax.plot(ws, ws, "k:", label="ideal")
        else:
            ax.axhline(1.0, color="k", ls=":")
        ax.set_title(f"{app.split('_')[1].upper()}", fontsize=10); ax.set_xlabel("workers (threads or processes)")
        ax.set_ylabel(ylabel); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.suptitle(f"{title}\n{_note(perf)}", fontsize=9)
    return _save(fig, out / fname)


def plot_speedup(perf, out):
    return _scaling_plot(perf, "speedup_seq", "speedup T_seq / T(p)", "Strong scaling: speedup", "speedup.png", out, True)


def plot_efficiency(perf, out):
    return _scaling_plot(perf, "efficiency_seq", "efficiency S(p)/p", "Parallel efficiency", "efficiency.png", out, False)


def plot_pred_vs_actual(oof: pd.DataFrame, out: Path, title="Predicted vs actual runtime (out-of-fold, grouped CV)"):
    fig, ax = plt.subplots(figsize=(5, 5))
    for app, g in oof.groupby("application"):
        ax.scatter(g.runtime_sec, g.predicted_sec, s=14, alpha=.7, label=app, color=COLORS.get(app))
    lim = [oof.runtime_sec.min() * 0.8, oof.runtime_sec.max() * 1.2]
    ax.plot(lim, lim, "k--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("actual runtime (s)"); ax.set_ylabel("predicted runtime (s)"); ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    return _save(fig, out / "predicted_vs_actual.png")


def plot_residuals(oof: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    pct = (oof.predicted_sec - oof.runtime_sec) / oof.runtime_sec * 100
    ax.scatter(oof.input_size, pct, s=12, alpha=.6); ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("matrix size n"); ax.set_ylabel("relative error (%)"); ax.set_title("Residuals vs size (out-of-fold)", fontsize=10)
    ax.grid(alpha=.3)
    return _save(fig, out / "residuals.png")


def plot_model_comparison(meta: dict, out: Path):
    cv, val = meta["cv_metrics"], meta.get("validation_metrics", {})
    names = list(cv)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, [cv[n]["mape"] for n in names], w, label="grouped CV")
    if val:
        ax.bar(x + w / 2, [val.get(n, {}).get("mape", np.nan) for n in names], w, label="fixed validation")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, fontsize=8); ax.set_ylabel("MAPE (%)")
    ax.set_title("Runtime models: error comparison (lower is better)", fontsize=10); ax.legend(); ax.grid(axis="y", alpha=.3)
    return _save(fig, out / "model_comparison.png")


def plot_feature_importance(meta: dict, out: Path, key="rf_feature_importance", fname="feature_importance.png", title="Random-forest feature importance"):
    imp = pd.Series(meta[key]).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(imp.index.str.replace("num__", "").str.replace("cat__", ""), imp.values, color="#2a7")
    ax.set_title(title, fontsize=10); ax.grid(axis="x", alpha=.3)
    return _save(fig, out / fname)


def plot_confusion(meta: dict, out: Path):
    m = meta["cv_metrics"][meta["algorithm"]]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha="center", va="center", fontsize=14, color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred OK", "pred FAIL"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["actual OK", "actual FAIL"])
    ax.set_title(f"Risk model ({meta['algorithm']}) confusion matrix\n(grouped CV, threshold 0.5)", fontsize=9)
    return _save(fig, out / "confusion_matrix.png")


def plot_outcomes(clean: pd.DataFrame, out: Path):
    c = clean[clean.data_origin == "measured"].groupby(["sweep", "status"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    c.plot(kind="bar", stacked=True, ax=ax, colormap="Set2"); ax.set_ylabel("runs"); ax.set_title("Job outcomes by experiment sweep", fontsize=10)
    ax.tick_params(axis="x", rotation=0); ax.grid(axis="y", alpha=.3)
    return _save(fig, out / "job_outcomes.png")


def plot_weak(weak: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for (app, n0), g in weak.groupby(["application", "n0"]):
        ax.plot(g.workers, g.weak_efficiency, marker="o", label=f"{app.split('_')[1]} n0={n0}", color=COLORS[app])
    ax.axhline(1, color="k", ls=":"); ax.set_xlabel("workers"); ax.set_ylabel("weak-scaling efficiency T(1,n0)/T(p,n(p))")
    ax.set_title("Weak scaling (n ~ p^(1/3))", fontsize=10); ax.legend(fontsize=7); ax.grid(alpha=.3)
    return _save(fig, out / "weak_scaling.png")


def plot_error_trend(models: list[dict], out: Path):
    rt = [m for m in models if m["kind"] == "runtime" and m["status"] in ("active", "archived", "rejected")]
    rt = sorted(rt, key=lambda m: m["version"])
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ys = [m["metrics"].get("validation_gate", {}).get("mape") or m["metrics"].get("cv", {}).get("mape") for m in rt]
    ax.plot([m["version"] for m in rt], ys, marker="o"); ax.set_ylabel("MAPE (%)"); ax.set_title("Error trend across runtime-model versions", fontsize=10)
    ax.grid(alpha=.3)
    return _save(fig, out / "error_trend.png")


def generate_all(cfg, clean: pd.DataFrame, models_dir: Path, db=None) -> dict:
    """Write every figure + tables to reports/ and copy PNGs to static/plots for the dashboard."""
    out = cfg.path("figures_dir")
    rep = cfg.path("reports_dir")
    made: list[str] = []
    perf = performance_table(clean)
    if len(perf):
        perf.round(5).to_csv(rep / "performance_table.csv", index=False)
        for fn in (plot_runtime, plot_speedup, plot_efficiency):
            made.append(fn(perf, out).name)
        weak = weak_scaling_table(perf)
        if len(weak):
            weak.round(5).to_csv(rep / "weak_scaling_table.csv", index=False)
            made.append(plot_weak(weak, out).name)
    amdahl_table().round(3).to_csv(rep / "amdahl_theory_table.csv", index=False)
    made.append(plot_outcomes(clean, out).name)
    act = json.loads((models_dir / "active.json").read_text()) if (models_dir / "active.json").exists() else {}
    if act.get("runtime"):
        meta = json.loads((models_dir / f"runtime_{act['runtime']}.json").read_text())
        oof = pd.read_csv(models_dir / f"runtime_{act['runtime']}_oof.csv")
        made += [plot_pred_vs_actual(oof, out).name, plot_residuals(oof, out).name,
                 plot_model_comparison(meta, out).name,
                 plot_feature_importance(meta, out).name]
    if act.get("risk"):
        meta = json.loads((models_dir / f"risk_{act['risk']}.json").read_text())
        made += [plot_confusion(meta, out).name,
                 plot_feature_importance(meta, out, fname="risk_feature_importance.png",
                                         title="Risk model: random-forest feature importance").name]
    if db is not None:
        mods = db.list_models()
        if mods:
            made.append(plot_error_trend(mods, out).name)
    static = cfg.path("static_plots_dir")
    static.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.png"):
        shutil.copy(f, static / f.name)
    return {"figures": sorted(set(made)), "performance_rows": int(len(perf))}
