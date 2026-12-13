import shutil
from pathlib import Path

import pytest

from hpcadvisor.config import Hardware, detect_hardware, load_config
from hpcadvisor.dataset import clean
from hpcadvisor.models import set_active, train_risk, train_runtime
from hpcadvisor.synthetic import make_synthetic

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "bin"
have_bins = all((BIN / b).exists() for b in ("matmul_seq", "matmul_omp", "matmul_mpi"))
needs_bins = pytest.mark.skipif(not have_bins, reason="benchmarks not built (run `make build`)")


def make_cfg(tmp_path: Path, mode: str = "mock"):
    base = load_config()
    paths = {k: str(tmp_path / v) for k, v in {
        "raw_dir": "raw", "processed_dir": "processed", "sample_dir": "sample", "db": "db/test.db",
        "models_dir": "models", "reports_dir": "reports", "figures_dir": "reports/fig",
        "static_plots_dir": "plots", "jobs_dir": "jobs", "logs_dir": "logs",
        "apps_dir": "apps", "generic_db": "db/generic.db", "generic_models_dir": "gmodels"}.items()}
    paths["bin_dir"] = str(BIN)
    for d in ("raw", "processed", "sample", "jobs", "apps"):
        (tmp_path / d).mkdir(exist_ok=True)
    return base.override(paths=paths, hardware={"max_cores": 8}, scheduler={"mode": mode})


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


@pytest.fixture
def hw():
    return Hardware("test-cpu", 8, 8, 16.0, 8, 14.0, False, False, False)


@pytest.fixture
def real_hw(cfg):
    return detect_hardware(cfg)


@pytest.fixture(scope="session")
def synth_df():
    raw = make_synthetic(sizes=[500, 1000, 2000, 3000, 4000, 6000], reps=2)
    d, rep = clean(raw)
    return d


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synth_df):
    """Models trained ONCE on SYNTHETIC data (tests only)."""
    tmp = tmp_path_factory.mktemp("trained")
    cfg = make_cfg(tmp)
    md = cfg.path("models_dir")
    mrt = train_runtime(synth_df, cfg, "v1", md, "hash", allow_synthetic=True)
    mrk = train_risk(synth_df, cfg, "v1", md, "hash", allow_synthetic=True)
    set_active(md, "runtime", "v1")
    set_active(md, "risk", "v1")
    return {"dir": md, "runtime": mrt, "risk": mrk}


@pytest.fixture
def models_cfg(cfg, trained):
    """cfg whose models_dir contains the pre-trained synthetic models."""
    shutil.copytree(trained["dir"], cfg.path("models_dir"), dirs_exist_ok=True)
    return cfg
