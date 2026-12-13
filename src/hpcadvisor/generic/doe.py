"""Profiling campaigns: choose which configurations to run so that few, cheap runs give an accurate model.

Strategy: (1) cheap start - sample the lower part of the size range with a scrambled Sobol sequence over ALL inputs
and resource choices; (2) after each batch train, then pick the next runs where a bootstrap committee disagrees most
and where the input space is least covered, divided by the predicted cost; (3) widen the size range stage by stage
(30 % -> 55 % -> 80 % -> 100 %) so the model is validated on the full range the user declared; (4) stop when the
cross-validated error AND the extrapolation error are below the target, or the budget is used up."""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np

from ..config import Config, Hardware
from .appspec import AppSpec
from .modeling import ModelError, PowerLaw, Hybrid, design_matrix, train_app, usable_runs
from .store import Store

STAGES = (0.30, 0.55, 0.80, 1.0)


def _pow2_upto(limit: int) -> list[int]:
    return sorted({2 ** i for i in range(0, 14) if 2 ** i <= limit} | {limit})


def resource_space(spec: AppSpec, hw: Hardware) -> list[tuple[int, int]]:
    """All (ranks, threads) combinations this application may use on this hardware (no oversubscription)."""
    cpn, total = max(1, hw.cores_per_node), max(1, hw.max_cores)
    tmax = min(cpn, spec.max_threads or cpn)
    rmax = min(total, spec.max_ranks or total)
    thr = _pow2_upto(tmax)
    ranks = sorted({2 ** i for i in range(0, 14) if 2 ** i <= rmax} | {k * cpn for k in range(1, hw.nodes + 1) if k * cpn <= rmax} | {rmax})
    if spec.parallelism == "serial":
        return [(1, 1)]
    if spec.parallelism == "openmp":
        return [(1, t) for t in thr]
    if spec.parallelism == "mpi":
        return [(r, 1) for r in ranks]
    out = [(r, t) for t in thr for r in ranks if r * t <= total and r * t >= 1]
    return sorted(set(out))


def sample_configs(spec: AppSpec, space: list[tuple[int, int]], n: int, seed: int, frac: float = 1.0) -> list[dict]:
    """n quasi-random configurations; size inputs are limited to the lowest `frac` of their (log) range."""
    from scipy.stats import qmc
    d = len(spec.params) + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = qmc.Sobol(d=d, scramble=True, seed=seed).random(max(1, n))
    out = []
    for row in u:
        vals = {}
        for k, p in enumerate(spec.params):
            if p.kind == "choice":
                vals[p.name] = p.choices[min(len(p.choices) - 1, int(row[k] * len(p.choices)))]
                continue
            uu = row[k] * (frac if p.role == "size" else 1.0)
            lo, hi = float(p.min), float(p.max)
            x = lo * (hi / lo) ** uu if p.scale == "log" and lo > 0 and hi > lo else lo + uu * (hi - lo)
            vals[p.name] = int(round(min(max(x, lo), hi))) if p.kind == "int" else float(f"{x:.6g}")
        ranks, threads = space[min(len(space) - 1, int(row[-1] * len(space)))]
        out.append({"params": vals, "ranks": ranks, "threads": threads})
    return out


def _key(c: dict) -> str:
    return repr((sorted(c["params"].items()), c["ranks"], c["threads"]))


def _novelty(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if len(ref) == 0:
        return np.ones(len(X))
    sd = np.where(ref.std(0) < 1e-9, 1.0, ref.std(0))
    A, R = X / sd, ref / sd
    d = np.sqrt(((A[:, None, :] - R[None, :, :]) ** 2).sum(-1)).min(1)
    return d / (d.max() or 1.0)


@dataclass
class CampaignResult:
    runs: int
    successes: int
    failures: int
    minutes: float
    cv_mape: float | None
    extrap_mape: float | None
    reached_target: bool
    stop_reason: str
    version: int | None


def run_campaign(spec: AppSpec, store: Store, cfg: Config, hw: Hardware, executor, campaign_id: int,
                 target_mape: float | None = None, max_runs: int | None = None, max_minutes: float | None = None,
                 reps: int | None = None, batch: int = 6, seed: int = 7, should_stop=lambda: False) -> CampaignResult:
    g = cfg["generic"]
    target = float(target_mape or g["target_mape"])
    max_runs = int(max_runs or g["profile_max_runs"])
    max_min = float(max_minutes or g["profile_max_minutes"])
    reps = int(reps or g["profile_reps"])
    min_runs = int(g["min_runs_to_train"])
    space = resource_space(spec, hw)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    done, ok, bad, tiny = 0, 0, 0, 0              # tiny = runs below min_runtime_sec (start-up noise, not trainable)
    min_rt = float(g["min_runtime_sec"])
    seen: set[str] = {_key({"params": r["params"], "ranks": r["ranks"], "threads": r["threads"]}) for r in store.runs(spec.name)}
    say = lambda m: store.update_campaign(campaign_id, m)  # noqa: E731
    say(f"resource space: {len(space)} (ranks,threads) combinations; budget {max_runs} runs / {max_min:g} min; "
        f"target error {target:g}%")
    stage, batches_in_stage, cv, ext, version = 0, 0, None, None, None
    reason = "budget"
    # the very first batch also covers the smallest and largest resource choice at a small size (scaling signal)
    forced = [{"params": spec.validate_values({}), "ranks": r, "threads": t} for (r, t) in {space[0], space[-1]}] if len(space) > 1 else []
    for c in forced:                                      # smallest sizes: defaults are the minima
        for p in spec.size_params():
            c["params"][p.name] = int(p.min) if p.kind == "int" else float(p.min)
    todo = [c for c in forced if _key(c) not in seen]
    while True:
        if should_stop():
            reason = "stopped by user"
            break
        if done - 0.75 * tiny >= max_runs:             # start-up-noise runs count only a quarter against the budget
            reason = "run budget used"
            break
        if (time.time() - t0) / 60 > max_min:
            reason = "time budget used"
            break
        frac = STAGES[stage]
        if not todo:
            todo = _pick_batch(spec, store, cfg, hw, space, seen, rng, batch, frac, seed + done)
        if not todo:
            reason = "no new configurations left to profile"
            break
        batch_tiny = batch_runs = 0
        dead: set[str] = set()                         # configurations that failed or are too short: no more repeats
        # INTERLEAVED repetitions: rep 0 of every configuration, then rep 1 of every configuration, ... so the repeats of
        # one configuration are spread over time and slow machine-speed drift averages out in the per-config median
        for rep in range(reps):
            for c in todo:
                if should_stop() or done - 0.75 * tiny >= max_runs:
                    break
                k = _key(c)
                if k in dead:
                    continue
                seen.add(k)
                res = executor.run(spec, c["params"], c["ranks"], c["threads"], time_limit_sec=spec.profile_time_limit_sec)
                store.add_run(spec.name, "profile", c["params"], c["ranks"], c["threads"], res.status,
                              spec_version=spec.version, mode=getattr(executor, "mode", None),
                              nodes=hw.nodes_for("matmul_mpi" if spec.parallelism in ("mpi", "hybrid") else "matmul_omp", c["ranks"] * c["threads"]),
                              host_cores=hw.cores_per_node, runtime_sec=res.runtime_sec, peak_rss_gb=res.peak_rss_gb,
                              exit_code=res.exit_code, scheduler_job_id=res.scheduler_job_id, campaign_id=campaign_id,
                              rep=rep, note=res.note[:200], time_limit_sec=spec.profile_time_limit_sec)
                done += 1
                ok += res.status == "SUCCESS"
                bad += res.status != "SUCCESS"
                is_tiny = res.status == "SUCCESS" and (res.runtime_sec or 0) < min_rt
                tiny += is_tiny
                batch_tiny += is_tiny
                batch_runs += 1
                if res.status != "SUCCESS":
                    say(f"run failed: {res.status} {c['params']} ranks={c['ranks']} threads={c['threads']} ({res.note[:80]})")
                    dead.add(k)                        # do not repeat a failing configuration
                elif is_tiny:
                    dead.add(k)                        # a repeat of a too-short run teaches nothing
        store.update_campaign(campaign_id, done_runs=done)
        todo = []
        if len(usable_runs(spec, store, cfg)) >= min_runs:
            try:
                rep_ = train_app(spec, store, cfg, hw, promote="always")
                m = rep_["runtime"]
                cv, ext, version = m["cv_mape"], m.get("extrap_mape"), rep_["version"]
                store.update_campaign(campaign_id, cv_mape=cv)
                say(f"{done} runs ({ok} ok): model {m['algo']} cv MAPE {cv:.1f}%, median {m['cv_mdape']:.1f}%"
                    + (f", extrapolation {ext:.1f}%" if ext is not None else "") + f" [size range up to {frac:.0%}]")
            except ModelError as exc:
                say(f"{done} runs: not trainable yet ({str(exc)[:80]})")
        else:
            say(f"{done} runs ({ok} successful): collecting the initial design [size range up to {frac:.0%}]")
        batches_in_stage += 1
        if batch_runs and batch_tiny / batch_runs >= 0.5 and stage < len(STAGES) - 1:
            stage, batches_in_stage = stage + 1, 0
            say(f"{batch_tiny}/{batch_runs} runs were shorter than {min_rt:g}s (start-up noise): moving to larger inputs "
                f"({STAGES[stage]:.0%} of the range)")
            continue
        if cv is not None:
            if stage == len(STAGES) - 1 and cv <= target and (ext is None or ext <= 1.5 * target) and ok >= min_runs:
                reason = "target accuracy reached"
                break
            if stage < len(STAGES) - 1 and (cv <= 2 * target or batches_in_stage >= 2):
                stage, batches_in_stage = stage + 1, 0
                say(f"widening the profiled size range to {STAGES[stage]:.0%}")
        elif batches_in_stage >= 2 and stage < len(STAGES) - 1:
            stage, batches_in_stage = stage + 1, 0
    reached = reason == "target accuracy reached"
    return CampaignResult(done, ok, bad, (time.time() - t0) / 60, cv, ext, reached, reason, version)


def _pick_batch(spec, store, cfg, hw, space, seen, rng, batch, frac, seed) -> list[dict]:
    pool = [c for c in sample_configs(spec, space, 256, int(seed) % (2 ** 31), frac) if _key(c) not in seen]
    uniq = {_key(c): c for c in pool}
    pool = list(uniq.values())
    if not pool:
        return []
    rows = usable_runs(spec, store, cfg)
    min_runs = int(cfg["generic"]["min_runs_to_train"])
    if len(rows) < min_runs:
        return pool[:batch]
    for r in rows:
        r["host_cores"] = r.get("host_cores") or hw.cores_per_node
    X = design_matrix(spec, rows)
    y = np.log([r["runtime_sec"] for r in rows])
    P = design_matrix(spec, [{**c, "nodes": 1, "host_cores": hw.cores_per_node} for c in pool]).reindex(columns=X.columns, fill_value=0.0)
    preds = []
    n = len(rows)
    for _b in range(5):                                    # bootstrap committee
        idx = rng.integers(0, n, n)
        mdl = (Hybrid(True) if n >= 20 else PowerLaw(True)).fit(X.iloc[idx].reset_index(drop=True), y[idx])
        preds.append(mdl.predict(P))
    preds = np.array(preds)
    spread = preds.std(0)
    cost = np.exp(preds.mean(0))
    nov = _novelty(P.values, X.values)
    limit = 0.6 * spec.profile_time_limit_sec
    score = (spread / (spread.max() or 1.0) + 0.5 * nov) / np.power(cost + 1.0, 0.25)
    score[cost > limit] = -1                              # never schedule runs predicted to hit the time limit
    score[cost < 2 * float(cfg["generic"]["min_runtime_sec"])] = -1   # ... or too short to measure
    order = np.argsort(-score)
    return [pool[i] for i in order[:batch] if score[i] > -1]
