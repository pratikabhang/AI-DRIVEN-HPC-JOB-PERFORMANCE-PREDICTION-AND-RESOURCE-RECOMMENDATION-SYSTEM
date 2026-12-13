"""Resource recommendation: constrained search over candidate configurations with explanations."""
from __future__ import annotations

import math

from .config import Config, Hardware
from .cluster import per_node_memory_gb
from .features import est_mem_gb
from .green import equivalences, estimate, fmt_carbon, fmt_energy, profile_for
from .predict import Predictor
from .validation import APPLICATIONS, ValidationError, Workload


def wall_time_sec(t_pred: float, t_upper: float, cfg: Config) -> float:
    r = cfg["recommendation"]
    raw = max(r["walltime_factor"] * t_pred, t_upper) + r["walltime_buffer_sec"]
    return float(max(r["min_walltime_sec"], math.ceil(raw / 60.0) * 60))


def memory_tier_gb(need_gb: float, cfg: Config, hw: Hardware, app: str = "matmul_omp", workers: int = 1) -> float | None:
    """Smallest memory tier >= safety margin x need that fits the cluster budget AND (because SLURM's --mem is
    per node) the per-node budget once the job's nodes are known."""
    target = cfg["recommendation"]["memory_safety_margin"] * need_gb
    nodes = hw.nodes_for(app, workers)
    for t in cfg["recommendation"]["memory_tiers_gb"]:
        if t >= target and t <= hw.max_memory_gb and \
                per_node_memory_gb(app, t, workers, nodes) <= hw.max_node_memory_gb + 1e-9:
            return t
    return None


def worker_candidates(cfg: Config, hw: Hardware) -> list[int]:
    """Worker counts to evaluate. "auto" = powers of two, every whole-node multiple and the full cluster, so the
    candidate list contains 1 node, 2 nodes, ... all nodes; the ones above the hardware are shown as excluded."""
    wc = cfg["recommendation"]["worker_candidates"]
    if isinstance(wc, (list, tuple)):
        return sorted({int(w) for w in wc})
    total, cpn = hw.physical_cores, max(1, hw.cores_per_node)
    out = {2**i for i in range(0, 7)} | {total}
    out |= {k * cpn for k in range(1, max(1, hw.nodes) + 1)}
    return sorted(w for w in out if w >= 1)


def _wl(app: str, n: int, w: int, mem: float, tl: float | None) -> Workload:
    th, pr = (w, 1) if app == "matmul_omp" else (1, w) if app == "matmul_mpi" else (1, 1)
    return Workload(app, n, w if app != "matmul_seq" else 1, th, pr, mem, 0, tl)


def recommend(predictor: Predictor, application: str, input_size: int, cfg: Config, hw: Hardware,
              deadline_sec: float | None = None, goal: str = "balanced", gpu: int = 0,
              search_implementations: bool = False) -> dict:
    """application: matmul_seq|omp|mpi. search_implementations=True compares all three implementations."""
    if goal not in ("balanced", "fastest", "cheapest", "greenest"):
        raise ValidationError("goal must be balanced, fastest, cheapest or greenest")
    if application not in APPLICATIONS:
        raise ValidationError("unknown application")
    r = cfg["recommendation"]
    tau, min_eff = r["risk_threshold"], r["min_efficiency"]
    green = profile_for(cfg, hw.partition)
    result = {"valid": False, "goal": goal, "application_requested": application, "input_size": input_size,
              "constraints": {"max_cores": hw.max_cores, "max_memory_gb": hw.max_memory_gb,
                              "gpu_available": hw.gpu_available, "risk_threshold": tau,
                              "min_efficiency": min_eff, "deadline_sec": deadline_sec,
                              "memory_safety_margin": r["memory_safety_margin"],
                              "oversubscription_allowed": hw.allow_oversubscribe,
                              "cluster": hw.cluster, "nodes": hw.nodes, "cores_per_node": hw.cores_per_node,
                              "max_node_memory_gb": hw.max_node_memory_gb},
              "candidates": [], "best": None, "warnings": [], "explanation": ""}
    if gpu and not hw.gpu_available:
        result["warnings"].append("GPU requested but unavailable: recommending CPU configurations only")
    apps = [a for a in APPLICATIONS] if search_implementations else [application]
    wcs = worker_candidates(cfg, hw)
    cap = hw.max_cores if not hw.allow_oversubscribe else max(wcs)
    specs = []
    for app in apps:
        for w in ([1] if app == "matmul_seq" else wcs):
            specs.append((app, w))
    # 1) runtime for all candidates (+ w=1 reference per implementation), memory tier per candidate
    prelim, excluded_mem = [], {}
    for app, w in specs:
        need = est_mem_gb(app, input_size, w if app == "matmul_mpi" else 1)
        mem = memory_tier_gb(need, cfg, hw, app, w)
        excluded_mem[(app, w)] = mem is None
        prelim.append((app, w, mem if mem is not None else max(r["memory_tiers_gb"]), need))
    p1 = predictor.predict_many([_wl(a, input_size, w, m, None) for a, w, m, _ in prelim])
    limits = [wall_time_sec(p["runtime_sec"], p["runtime_upper_sec"], cfg) for p in p1]
    p2 = predictor.predict_many([_wl(a, input_size, w, m, tl) for (a, w, m, _), tl in zip(prelim, limits)])
    t1_ref = {a: next(p["runtime_sec"] for (aa, ww, _, _), p in zip(prelim, p1) if aa == a and ww == 1)
              for a in apps}
    for (app, w, mem, need), pr, tl in zip(prelim, p2, limits):
        t = pr["runtime_sec"]
        nodes = hw.nodes_for(app, w)
        c = {"application": app, "cores": w if app != "matmul_seq" else 1, "nodes": nodes,
             "mem_per_node_gb": round(per_node_memory_gb(app, mem, w, nodes), 4),
             "threads": w if app == "matmul_omp" else 1, "mpi_processes": w if app == "matmul_mpi" else 1,
             "memory_gb": mem, "est_mem_gb": round(need, 5), "runtime_sec": t,
             "runtime_upper_sec": pr["runtime_upper_sec"], "time_limit_sec": tl, "risk_prob": pr["risk_prob"],
             "risk_level": pr["risk_level"], "risk_source": pr["risk_source"], "source": pr["source"],
             "efficiency": round(t1_ref[app] / (max(1, w) * t), 4) if t > 0 else None,
             "cost_core_sec": round(w * t, 4), "excluded": [], "selected": False}
        fp = estimate(t, c["cores"], mem, green)                 # memory = total requested (all nodes)
        c["energy_kwh"], c["carbon_g"] = fp.energy_kwh, fp.carbon_g
        if w > cap:
            c["excluded"].append(f"{w} workers > {cap} allocatable core(s) (oversubscription not allowed)")
        elif app == "matmul_omp" and w > hw.cores_per_node and not hw.allow_oversubscribe:
            c["excluded"].append(f"{w} threads > {hw.cores_per_node} cores per node (OpenMP runs on ONE node)")
        if excluded_mem[(app, w)]:
            c["excluded"].append(f"no memory tier >= {r['memory_safety_margin']}x the {need:.3f} GB need "
                                 f"fits the {hw.max_memory_gb} GB cluster / {hw.max_node_memory_gb} GB per-node budget")
        if pr["risk_prob"] > tau:
            c["excluded"].append(f"risk {pr['risk_prob']:.2f} > threshold {tau}")
        if deadline_sec is not None and t > deadline_sec:
            c["excluded"].append(f"predicted {t:.1f}s misses the {deadline_sec}s deadline")
        c["warnings"] = pr["warnings"]
        result["candidates"].append(c)

    ok = [c for c in result["candidates"] if not c["excluded"]]
    if not ok:
        reasons = sorted({e.split(" (")[0] for c in result["candidates"] for e in c["excluded"]})[:6]
        result["explanation"] = ("NO VALID CONFIGURATION: every candidate violates a hard constraint. "
                                 "Reasons seen: " + "; ".join(reasons))
        result["warnings"].append("no valid configuration exists for these constraints")
        return result
    if goal == "cheapest":
        best = min(ok, key=lambda c: (c["cost_core_sec"], c["runtime_sec"]))
        why = "fewest core-seconds among valid candidates"
    elif goal == "fastest":
        best = min(ok, key=lambda c: c["runtime_sec"])
        why = "shortest predicted runtime among valid candidates"
    elif goal == "greenest":
        best = min(ok, key=lambda c: (c["carbon_g"], c["runtime_sec"]))
        why = "lowest estimated carbon footprint among valid candidates"
    else:
        good = [c for c in ok if c["efficiency"] is not None and c["efficiency"] >= min_eff]
        pool = good or ok
        best = min(pool, key=lambda c: c["runtime_sec"])
        why = (f"fastest candidate with parallel efficiency >= {min_eff:.0%}" if good else
               f"no candidate reaches {min_eff:.0%} efficiency: picked the fastest valid candidate")
    best["selected"] = True
    result["best"] = best
    result["valid"] = True
    result["warnings"] += best["warnings"]
    n_ex = len(result["candidates"]) - len(ok)
    result["explanation"] = (
        f"Selected {best['application']} with {best['cores']} core(s) on {best['nodes']} node(s), "
        f"{best['memory_gb']} GB total ({best['mem_per_node_gb']} GB per node), time limit "
        f"{int(best['time_limit_sec'])}s: {why}. Predicted runtime {best['runtime_sec']:.3f}s "
        f"(upper ~{best['runtime_upper_sec']:.3f}s), risk {best['risk_level']} ({best['risk_source']}). "
        f"Estimated footprint {fmt_energy(best['energy_kwh'])} / {fmt_carbon(best['carbon_g'])} CO2e. "
        f"Memory = smallest tier >= {r['memory_safety_margin']}x the estimated need ({best['est_mem_gb']} GB); "
        f"wall time = max({r['walltime_factor']}x prediction, upper estimate) + {r['walltime_buffer_sec']}s, "
        f"rounded up to whole minutes. {n_ex} of {len(result['candidates'])} candidates were excluded by hard constraints.")
    # policy comparison (requested core-seconds), per synopsis Table 39
    max_cores = hw.max_cores
    fastest = min(ok, key=lambda c: c["runtime_sec"])
    result["green"] = {"profile": green.as_dict(), "carbon_g": best["carbon_g"], "energy_kwh": best["energy_kwh"],
                       "fastest_carbon_g": fastest["carbon_g"],
                       "saving_vs_fastest_pct": (100.0 * (fastest["carbon_g"] - best["carbon_g"]) / fastest["carbon_g"])
                       if fastest["carbon_g"] > 0 else 0.0,
                       "equivalents": equivalences(best["carbon_g"], green)}
    result["policy_comparison"] = [
        {"policy": "advisor recommendation", "cores": best["cores"], "memory_gb": best["memory_gb"],
         "time_limit_sec": best["time_limit_sec"], "core_seconds_requested": best["cores"] * best["time_limit_sec"]},
        {"policy": "request the maximum", "cores": max_cores, "memory_gb": hw.max_memory_gb,
         "time_limit_sec": 4 * 3600, "core_seconds_requested": max_cores * 4 * 3600},
    ]
    return result
