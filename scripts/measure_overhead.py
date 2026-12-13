"""Measure the overhead of the AI/management layer (synopsis section 29.2). Writes reports/overhead.json."""
import json
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hpcadvisor.config import detect_hardware, load_config  # noqa: E402
from hpcadvisor.database import Database  # noqa: E402
from hpcadvisor.predict import Predictor  # noqa: E402
from hpcadvisor.recommend import recommend  # noqa: E402
from hpcadvisor.validation import Workload  # noqa: E402

cfg = load_config()
hw = detect_hardware(cfg)
t0 = time.perf_counter()
pr = Predictor(cfg, hw)
load_s = time.perf_counter() - t0
wl = Workload("matmul_omp", 1024, 1, 1, 1, 1.0, 0, None)
pr.predict(wl)


def timeit(fn, n):
    xs = []
    for _ in range(n):
        t = time.perf_counter(); fn(); xs.append((time.perf_counter() - t) * 1000)
    xs.sort()
    return {"median_ms": round(statistics.median(xs), 3), "p95_ms": round(xs[int(0.95 * (len(xs) - 1))], 3), "n": n}


out = {"model_load_sec": round(load_s, 3), "predict": timeit(lambda: pr.predict(wl), 100),
       "recommend": timeit(lambda: recommend(pr, "matmul_omp", 1024, cfg, hw), 20),
       "recommend_all_implementations": timeit(lambda: recommend(pr, "matmul_omp", 1024, cfg, hw, search_implementations=True), 10)}
with tempfile.TemporaryDirectory() as d:
    db = Database(Path(d) / "t.db"); db.init()
    w = {"application": "matmul_omp", "input_size": 1000, "cpu_cores": 1, "threads": 1, "mpi_processes": 1, "memory_gb": 1.0, "gpu": 0}
    out["db_insert_workload"] = timeit(lambda: db.add_workload(w), 200)
    out["db_query_history"] = timeit(lambda: db.history(100), 50)
md = cfg.path("models_dir")
out["model_files_kb"] = {f.name: f.stat().st_size // 1024 for f in md.glob("*.joblib")}
out["training_seconds"] = {k: json.loads((md / f"{k}_v1.json").read_text())["train_seconds"] for k in ("runtime", "risk")
                           if (md / f"{k}_v1.json").exists()}
out["process_peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
out["machine"] = {"cpu": hw.cpu_model, "physical_cores": hw.physical_cores}
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "overhead.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
