"""Predict runtime / memory / failure risk for ANY application and recommend the resources to request."""
from __future__ import annotations

import math

import numpy as np

from ..cluster import per_node_memory_gb  # noqa: F401  (kept for API symmetry)
from ..config import Config, Hardware
from ..green import equivalences, estimate, fmt_carbon, fmt_energy, profile_for
from .appspec import AppSpec
from .doe import resource_space
from .modeling import AppModel


def _p_exceed(resid, shift: float, ln_ratio: float) -> float:
    """P(actual > limit) from the empirical out-of-fold residual distribution (smoothed)."""
    r = np.asarray(resid, dtype=float) + shift
    return float((np.sum(r > ln_ratio) + 0.5) / (len(r) + 1))


def ceil_minutes(sec: float) -> float:
    return max(60.0, math.ceil(sec / 60.0) * 60.0)


def memory_tier(need_gb: float, cfg: Config, cap_gb: float) -> float | None:
    for t in cfg["recommendation"]["memory_tiers_gb"]:
        if t >= need_gb and t <= cap_gb + 1e-9:
            return float(t)
    return None


GOALS = ("balanced", "fastest", "cheapest", "greenest")


class GenericAdvisor:
    def __init__(self, cfg: Config, hw: Hardware):
        self.cfg, self.hw = cfg, hw
        self.green = profile_for(cfg, getattr(hw, "partition", "") or "")   # raises GreenConfigError on a bad [green]

    # ------------------------------------------------------------------ one configuration
    def evaluate(self, spec: AppSpec, model: AppModel, values: dict, ranks: int, threads: int) -> dict:
        g, hw = self.cfg["generic"], self.hw
        mpi = spec.parallelism in ("mpi", "hybrid")
        workers = ranks * (threads if spec.parallelism in ("openmp", "hybrid") else 1)
        nodes = hw.nodes_for("matmul_mpi", workers) if mpi else 1
        p = model.predict(values, ranks, threads, nodes, hw.cores_per_node)
        T, up, shift = p["runtime"], p["upper"], p["shift"]
        wall = ceil_minutes(max(float(g["walltime_factor"]) * T, up) + float(g["walltime_buffer_sec"]))
        ranks_node = math.ceil(ranks / nodes) if mpi else 1
        tier = None
        if "rss_upper_gb" in p:
            ovh = float(g["memory_overhead_gb"])
            mem_node = float(g["memory_safety_margin"]) * p["rss_upper_gb"] * ranks_node + ovh
            tier = memory_tier(mem_node, self.cfg, hw.max_node_memory_gb)
            limit = tier if tier is not None else mem_node
            ratio = (limit - ovh) / max(p["rss_gb"] * ranks_node, 1e-9)
            p_mem = 1.0 if ratio <= 0 else _p_exceed(p["rss_resid"], shift, math.log(ratio))
            mem_src = "predicted"
        else:
            mem_node = max(1.0, hw.max_node_memory_gb * ranks_node / max(1, hw.cores_per_node))
            tier = memory_tier(mem_node, self.cfg, hw.max_node_memory_gb)
            p_mem, mem_src = 0.05, "default (no memory model: peak memory was not measured)"
        p_time = _p_exceed(p["resid"], shift, math.log(wall / max(T, 1e-9)))
        risk = 1 - (1 - p_time) * (1 - p_mem)
        mem_alloc = (tier if tier is not None else mem_node) * nodes
        fp, fp_lo, fp_hi = (estimate(x, workers, mem_alloc, self.green) for x in (T, p["lower"], up))
        return {"ranks": ranks, "threads": threads, "workers": workers, "nodes": nodes,
                "mem_per_node_gb": tier if tier is not None else round(mem_node, 3), "mem_need_gb": round(mem_node, 4),
                "mem_total_gb": round((tier or mem_node) * nodes, 3), "mem_source": mem_src,
                "wall_sec": wall, "runtime": T, "lower": p["lower"], "upper": up, "rss_gb": p.get("rss_gb"),
                "p_time": p_time, "p_mem": p_mem, "risk": risk, "confidence": p["confidence"],
                "confidence_reason": p["confidence_reason"], "warnings": p["warnings"], "model_version": p["model_version"],
                "source": p["source"], "shift": shift, "cost_core_sec": workers * T,
                "memory_fits": tier is not None, "excluded": [],
                "energy_kwh": fp.energy_kwh, "carbon_g": fp.carbon_g,
                "carbon_lower_g": fp_lo.carbon_g, "carbon_upper_g": fp_hi.carbon_g}

    # ------------------------------------------------------------------ search
    def recommend(self, spec: AppSpec, model: AppModel, values: dict, goal: str = "balanced",
                  deadline_sec: float | None = None, risk_threshold: float | None = None) -> dict:
        g, hw = self.cfg["generic"], self.hw
        values = spec.validate_values(values)
        thr = float(risk_threshold if risk_threshold is not None else g["risk_threshold"])
        if goal not in GOALS:
            raise ValueError("goal must be " + " | ".join(GOALS))
        cands = [self.evaluate(spec, model, values, r, t) for (r, t) in resource_space(spec, hw)]
        ref = next((c for c in cands if c["workers"] == min(x["workers"] for x in cands)), cands[0])
        for c in cands:
            c["efficiency"] = (ref["runtime"] * ref["workers"]) / (c["workers"] * c["runtime"]) if c["runtime"] else 0.0
            if c["workers"] > hw.max_cores and not hw.allow_oversubscribe:
                c["excluded"].append(f"{c['workers']} cores > {hw.max_cores} allocatable")
            if not c["memory_fits"]:
                c["excluded"].append(f"needs {c['mem_need_gb']:.2f} GB per node, budget is {hw.max_node_memory_gb} GB")
            if c["risk"] > thr:
                c["excluded"].append(f"failure risk {c['risk']:.0%} > threshold {thr:.0%}")
            if deadline_sec and c["upper"] > deadline_sec:
                c["excluded"].append(f"upper estimate {c['upper']:.1f}s may miss the {deadline_sec:g}s deadline")
        valid = [c for c in cands if not c["excluded"]]
        best, why = None, ""
        if valid:
            if goal == "fastest":
                best, why = min(valid, key=lambda c: c["runtime"]), "fastest valid candidate"
            elif goal == "cheapest":
                best, why = min(valid, key=lambda c: (c["cost_core_sec"], c["runtime"])), "fewest core-seconds"
            elif goal == "greenest":
                best, why = min(valid, key=lambda c: (c["carbon_g"], c["runtime"])), "lowest estimated carbon footprint"
            else:
                eff = [c for c in valid if c["efficiency"] >= 0.7]
                pool = eff or valid
                best = min(pool, key=lambda c: c["runtime"])
                why = ("fastest candidate with parallel efficiency >= 70%" if eff else
                       "fastest valid candidate (no candidate reaches 70% efficiency)")
        warnings = list(dict.fromkeys(w for c in cands[:1] for w in c["warnings"]))
        n_ok = len(valid)
        if best is None:
            expl = (f"NO VALID configuration: {len(cands)} candidates were excluded (see reasons). Relax the deadline or "
                    f"risk threshold, or profile larger resource counts.")
        else:
            expl = (f"Selected {best['ranks']} rank(s) x {best['threads']} thread(s) on {best['nodes']} node(s), "
                    f"{best['mem_per_node_gb']} GB per node, wall time {best['wall_sec']:.0f}s: {why}. Predicted runtime "
                    f"{best['runtime']:.3g}s (90% interval {best['lower']:.3g}-{best['upper']:.3g}s), failure risk "
                    f"{best['risk']:.1%}, confidence {best['confidence']} ({best['confidence_reason']}). "
                    f"Estimated footprint {fmt_energy(best['energy_kwh'])} / {fmt_carbon(best['carbon_g'])} CO2e. "
                    f"{n_ok} of {len(cands)} candidates satisfied all constraints.")
        curve = {}
        for c in cands:
            if not c["excluded"] or c["memory_fits"]:
                k = c["workers"]
                if k not in curve or c["runtime"] < curve[k]["runtime"]:
                    curve[k] = c
        return {"app": spec.name, "values": values, "goal": goal, "best": best, "candidates": cands, "valid": best is not None,
                "green": self.green_summary(valid, best),
                "explanation": expl, "warnings": warnings, "curve": [curve[k] for k in sorted(curve)],
                "metrics": model.metrics, "n_train": model.b["n_rows"], "model_version": model.version}

    def green_summary(self, valid: list[dict], best: dict | None) -> dict | None:
        """Carbon of the chosen configuration compared with the fastest and the greenest valid candidates."""
        if not best:
            return None
        pick = lambda c: {k: c[k] for k in ("ranks", "threads", "workers", "nodes", "runtime", "energy_kwh", "carbon_g")}  # noqa: E731
        fastest = min(valid, key=lambda c: c["runtime"])
        greenest = min(valid, key=lambda c: (c["carbon_g"], c["runtime"]))
        save = lambda ref: (100.0 * (ref["carbon_g"] - best["carbon_g"]) / ref["carbon_g"]) if ref["carbon_g"] > 0 else 0.0  # noqa: E731
        return {"profile": self.green.as_dict(), "best": pick(best), "fastest": pick(fastest), "greenest": pick(greenest),
                "saving_vs_fastest_pct": max(0.0, save(fastest)), "extra_vs_greenest_pct": max(0.0, -save(greenest)),
                "equivalents": equivalences(best["carbon_g"], self.green)}
