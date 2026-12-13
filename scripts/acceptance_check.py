"""Acceptance report against the synopsis criteria. Prints PASS / FAIL / INFO honestly and writes
reports/acceptance_report.md. Exit code 1 only if a MANDATORY criterion fails."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402
from hpcadvisor.config import detect_hardware, load_config  # noqa: E402
from hpcadvisor.predict import Predictor  # noqa: E402
from hpcadvisor.recommend import recommend  # noqa: E402
from hpcadvisor.scheduler import SlurmScheduler  # noqa: E402
from hpcadvisor.validation import Workload  # noqa: E402

cfg = load_config(); hw = detect_hardware(cfg)
rows, mandatory_fail = [], False


def add(area, criterion, ok, detail, mandatory=True):
    global mandatory_fail
    status = "PASS" if ok else ("FAIL" if mandatory else "NOT MET")
    if not ok and mandatory:
        mandatory_fail = True
    rows.append((area, criterion, status, detail))


bins = [cfg.path("bin_dir") / b for b in ("matmul_seq", "matmul_omp", "matmul_mpi")]
add("Benchmark", "sequential/OpenMP/MPI binaries built", all(b.exists() for b in bins), ", ".join(b.name for b in bins))
pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"] if "--run-tests" in sys.argv else ["tail", "-n", "1", str(ROOT / "reports" / "test_results.txt")], cwd=ROOT, capture_output=True, text=True,
                    env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
add("Testing", "full automated test suite passes (reports/test_results.txt)", pt.returncode == 0 and "failed" not in pt.stdout and " passed" in pt.stdout, pt.stdout.strip().splitlines()[-1] if pt.stdout.strip() else pt.stderr[-200:])
clean = pd.read_csv(cfg.path("processed_dir") / "runs_clean.csv")
meas = clean[clean.data_origin == "measured"]
add("Dataset", ">= ~300 measured rows", len(meas) >= 300, f"{len(meas)} rows ({int(meas.job_failed.sum())} failed runs included)")
add("Dataset", "failed / risky runs included", meas.job_failed.sum() > 0, f"{meas.status.value_counts().to_dict()}")
add("Dataset", "every row traceable to a SLURM job ID", bool((meas.execution_mode == "slurm").all()),
    f"execution modes: {meas.execution_mode.value_counts().to_dict()} (local rows carry run_id, not a job ID)", mandatory=False)
md = cfg.path("models_dir"); act = json.loads((md / "active.json").read_text())
rt = json.loads((md / f"runtime_{act['runtime']}.json").read_text()); rk = json.loads((md / f"risk_{act['risk']}.json").read_text())
best = rt["cv_metrics"][rt["algorithm"]]; base = rt["cv_metrics"]["dummy_mean_log"]
add("Runtime model", "grouped-CV MAPE <= 15 %", best["mape"] <= 15, f"{best['mape']:.1f} % ({rt['algorithm']})", mandatory=False)
val = rt["validation_metrics"].get(rt["algorithm"], {})
add("Runtime model", "fixed-validation MAPE <= 15 %", val.get("mape", 99) <= 15, f"{val.get('mape', float('nan')):.1f} % on {rt['n_validation']} unseen-group rows", mandatory=False)
ext = rt["extrapolation_metrics"].get(rt["algorithm"], {})
add("Runtime model", "unseen-size (extrapolation) MAPE <= 15 %", ext.get("mape", 99) <= 15, f"{ext.get('mape', float('nan')):.1f} % (train <= {rt['extrapolation_metrics'].get('_train_max_size')}, test {rt['extrapolation_metrics'].get('_test_sizes')})", mandatory=False)
add("Runtime model", "better than baselines", best["mape"] < base["mape"] and best["mape"] < rt["cv_metrics"]["formula_n3_over_p"]["mape"], f"MAE {best['mae']:.3f}s vs mean-baseline {base['mae']:.3f}s")
rc = rk["cv_metrics"][rk["algorithm"]]
add("Risk model", "recall of failure class >= 0.90", rc["recall"] >= 0.90, f"{rc['recall']:.3f} (CV, {rk['algorithm']})", mandatory=False)
add("Risk model", "F1 >= 0.85", rc["f1"] >= 0.85, f"{rc['f1']:.3f}; precision {rc['precision']:.3f}; confusion tn/fp/fn/tp = {rc['tn']}/{rc['fp']}/{rc['fn']}/{rc['tp']}", mandatory=False)
pr = Predictor(cfg, hw); wl = Workload("matmul_omp", 1024, 1, 1, 1, 1.0, 0, None)
t = time.perf_counter(); [pr.predict(wl) for _ in range(50)]; lat = (time.perf_counter() - t) / 50
add("Performance", "prediction latency < 1 s", lat < 1, f"{lat * 1000:.1f} ms per prediction")
rec = recommend(pr, "matmul_omp", 1024, cfg, hw)
add("Recommendation", "valid configuration within hardware limits", rec["valid"] and rec["best"]["cores"] <= hw.max_cores, rec["explanation"][:140])
add("SLURM", "SLURM installed and controller reachable", SlurmScheduler.available() and subprocess.run(["sinfo", "-h"], capture_output=True).returncode == 0, "real sbatch used in tests when True", mandatory=False)
md_out = ["# Acceptance report", "", f"Machine: {hw.cpu_model}, {hw.physical_cores} physical core(s).", "",
          "| Area | Criterion | Result | Detail |", "|---|---|---|---|"] + [f"| {a} | {c} | **{s}** | {d} |" for a, c, s, d in rows]
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "acceptance_report.md").write_text("\n".join(md_out) + "\n")
print("\n".join(md_out))
sys.exit(1 if mandatory_fail else 0)
