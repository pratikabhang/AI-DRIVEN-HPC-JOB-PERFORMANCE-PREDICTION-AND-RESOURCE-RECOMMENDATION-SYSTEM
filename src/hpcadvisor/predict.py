"""Prediction service: runtime + risk with explicit provenance (trained_model / baseline / fallback)."""
from __future__ import annotations

import math
from pathlib import Path


from .config import Config, Hardware
from .features import RISK_FEATURES, RUNTIME_FEATURES, make_frame
from .models import load_active, load_artifact
from .validation import Workload

Z90 = 1.2816
HEURISTIC_NOTE = "HEURISTIC rules (not a trained or calibrated model)"


def risk_level(p: float, cfg: Config) -> str:
    m = cfg["models"]
    return "LOW" if p < m["risk_level_low"] else "MEDIUM" if p < m["risk_level_high"] else "HIGH"


def heuristic_risk(mem_ratio: float, time_limit: float | None, pred_runtime: float, oversub: float) -> tuple[float, list[str]]:
    """Transparent rule-based risk used when no trained risk model exists."""
    p, why = 0.05, []
    if mem_ratio < 1.0:
        p = max(p, 0.95); why.append(f"memory is {mem_ratio:.2f}x the estimated need (<1.0): allocation will likely fail")
    elif mem_ratio < 1.2:
        p = max(p, 0.55); why.append(f"memory is only {mem_ratio:.2f}x the estimated need (<1.2)")
    elif mem_ratio < 1.5:
        p = max(p, 0.30); why.append(f"memory margin {mem_ratio:.2f}x is below the recommended 1.5x")
    if time_limit is not None and pred_runtime > 0:
        r = time_limit / pred_runtime
        if r < 1.0:
            p = max(p, 0.90); why.append(f"time limit is {r:.2f}x the predicted runtime (<1.0): TIMEOUT likely")
        elif r < 1.25:
            p = max(p, 0.55); why.append(f"time limit is only {r:.2f}x the predicted runtime")
        elif r < 1.5:
            p = max(p, 0.30); why.append(f"time-limit margin {r:.2f}x is below the recommended 1.5x")
    if oversub > 1.0:
        p = max(p, 0.35); why.append("more workers than cores: poor parallel efficiency expected")
    return p, why


class Predictor:
    def __init__(self, cfg: Config, hw: Hardware, models_dir: Path | None = None):
        self.cfg, self.hw = cfg, hw
        self.models_dir = Path(models_dir) if models_dir else cfg.path("models_dir")
        self.reload()

    def reload(self) -> None:
        act = load_active(self.models_dir)
        self.runtime = self._load("runtime", act.get("runtime"))
        self.risk = self._load("risk", act.get("risk"))

    def _load(self, kind: str, version: str | None):
        if not version:
            return None
        try:
            return load_artifact(self.models_dir, kind, version)
        except FileNotFoundError:
            return None

    @property
    def status(self) -> dict:
        return {"runtime": self.runtime["meta"] if self.runtime else None,
                "risk": self.risk["meta"] if self.risk else None}

    def _fallback_runtime(self, n: int, workers: int) -> float:
        eff = max(1, min(workers, self.hw.physical_cores)) ** 0.85   # analytic guess only (no trained model)
        return 2.0 * n**3 / (2.0e9 * eff) + 0.02

    def predict_many(self, wls: list[Workload]) -> list[dict]:
        if not wls:
            return []
        frame = make_frame(wls, self.hw.physical_cores, self.hw.cores_per_node, self.hw.placement, self.hw.nodes)
        warn = [[] for _ in wls]
        out_t, out_up, source, rt_ver = [], [], [], None
        if self.runtime is None:
            for i, w in enumerate(wls):
                t = self._fallback_runtime(w.input_size, w.workers)
                out_t.append(t); out_up.append(t * 2.0); source.append("fallback")
                warn[i].append("no trained runtime model: using an analytic FALLBACK formula (2n^3 / assumed GFLOP/s)")
        else:
            meta = self.runtime["meta"]
            rt_ver = f"runtime_{meta['version']}"
            main = self.runtime["model"].predict(frame[RUNTIME_FEATURES])
            lin = self.runtime["fallback_model"].predict(frame[RUNTIME_FEATURES])
            lo, hi = meta["train_size_range"]
            sigma = meta.get("log_residual_sigma", 0.3)
            for i, w in enumerate(wls):
                t = float(main[i])
                src = "baseline" if meta["is_baseline"] else "trained_model"
                if w.input_size > hi:
                    t, sigma_i = float(lin[i]), sigma * 2
                    warn[i].append(f"input_size {w.input_size} is above the trained range ({lo}-{hi}): extrapolating "
                                   "with the log-linear model; accuracy is not validated here")
                else:
                    sigma_i = sigma
                    if w.input_size < lo:
                        warn[i].append(f"input_size {w.input_size} is below the trained range ({lo}-{hi})")
                if meta.get("trained_on_synthetic"):
                    warn[i].append("model was trained with SYNTHETIC data: demo only, not real measurements")
                out_t.append(t); out_up.append(t * math.exp(Z90 * sigma_i)); source.append(src)
        # risk
        probs, rsource, rk_ver = [], [], None
        if self.risk is not None:
            rk_ver = f"risk_{self.risk['meta']['version']}"
            p = self.risk["model"].predict_proba(frame[RISK_FEATURES])[:, 1]
            probs = [float(x) for x in p]; rsource = ["trained_model"] * len(wls)
            for i in range(len(wls)):
                warn[i].append("risk score comes from a trained classifier; it is NOT a calibrated probability")
        else:
            for i, w in enumerate(wls):
                pr, why = heuristic_risk(float(frame["mem_ratio"].iloc[i]), w.time_limit_sec, out_t[i],
                                         float(frame["oversub_ratio"].iloc[i]))
                probs.append(pr); rsource.append("heuristic")
                warn[i].append(f"risk: {HEURISTIC_NOTE}" + (" - " + "; ".join(why) if why else ""))
        res = []
        for i, w in enumerate(wls):
            res.append({"workload": w.as_dict(), "runtime_sec": round(out_t[i], 4),
                        "runtime_upper_sec": round(out_up[i], 4), "source": source[i],
                        "runtime_model_version": rt_ver, "risk_prob": round(probs[i], 4),
                        "risk_level": risk_level(probs[i], self.cfg), "risk_source": rsource[i],
                        "risk_model_version": rk_ver, "warnings": warn[i],
                        "est_mem_gb": round(float(frame["est_mem_gb"].iloc[i]), 6),
                        "mem_ratio": round(float(frame["mem_ratio"].iloc[i]), 4)})
        return res

    def predict(self, wl: Workload) -> dict:
        return self.predict_many([wl])[0]
