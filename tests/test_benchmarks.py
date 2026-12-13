import os
import subprocess

import pytest

from conftest import BIN, needs_bins
from hpcadvisor.parsing import parse_result_line
from hpcadvisor.runner import run_benchmark

ENV = {**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1"}


def run(cmd, threads=1):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env={**ENV, "OMP_NUM_THREADS": str(threads)})
    return r, parse_result_line(r.stdout)


@needs_bins
def test_sequential_openmp_mpi_agree():  # TC-01
    _, seq = run([str(BIN / "matmul_seq"), "200"])
    _, omp = run([str(BIN / "matmul_omp"), "200"], threads=3)
    _, mpi = run(["mpirun", "--oversubscribe", "-np", "3", str(BIN / "matmul_mpi"), "200"])
    for r in (seq, omp, mpi):
        assert r["program_status"] == "OK"
    assert omp["checksum"] == pytest.approx(seq["checksum"], rel=1e-9)
    assert mpi["checksum"] == pytest.approx(seq["checksum"], rel=1e-9)   # 200 % 3 != 0 still correct (Scatterv)
    assert omp["workers"] == 3 and mpi["workers"] == 3


@needs_bins
def test_same_seed_reproducible_and_different_seed_differs():
    _, a = run([str(BIN / "matmul_seq"), "64", "7"])
    _, b = run([str(BIN / "matmul_seq"), "64", "7"])
    _, c = run([str(BIN / "matmul_seq"), "64", "8"])
    assert a["checksum"] == b["checksum"] != c["checksum"]


@needs_bins
@pytest.mark.parametrize("arg", [["abc"], ["0"], ["-3"], ["99999999"], [], ["10", "x"]])
def test_benchmark_rejects_bad_arguments(arg):
    for exe in ("matmul_seq", "matmul_omp"):
        r, res = run([str(BIN / exe), *arg])
        assert r.returncode == 2 and res is None and "usage" in r.stderr


@needs_bins
def test_mpi_bad_argument_exits_cleanly_no_hang():  # TC-02
    r, res = run(["mpirun", "--oversubscribe", "-np", "2", str(BIN / "matmul_mpi"), "abc"])
    assert r.returncode != 0 and res is None


@needs_bins
def test_runner_success_and_metrics(cfg, real_hw):
    r = run_benchmark("matmul_omp", 256, 1, 1, cfg, real_hw, memory_limit_gb=1, time_limit_sec=30)
    assert r["status"] == "SUCCESS" and r["runtime_sec"] > 0 and r["max_rss_gb"] > 0 and r["elapsed_sec"] >= r["runtime_sec"]


@needs_bins
def test_runner_out_of_memory_is_recorded(cfg, real_hw):  # TC-11 (rlimit emulation)
    r = run_benchmark("matmul_seq", 1000, 1, 1, cfg, real_hw, memory_limit_gb=0.01)
    assert r["status"] == "OUT_OF_MEMORY" and r["memory_enforcement"] == "rlimit_data"


@needs_bins
def test_runner_timeout_is_recorded(cfg, real_hw):  # TC-12
    r = run_benchmark("matmul_seq", 1500, 1, 1, cfg, real_hw, time_limit_sec=0.05)
    assert r["status"] == "TIMEOUT" and r["runtime_sec"] is None


@needs_bins
def test_runner_missing_binary_does_not_crash(cfg, real_hw, tmp_path):
    bad = cfg.override(paths={"bin_dir": str(tmp_path)})
    assert run_benchmark("matmul_seq", 100, 1, 1, bad, real_hw)["status"] == "FAILED"


@needs_bins
def test_runner_mpi_oversubscribed_single_node(cfg, real_hw):
    r = run_benchmark("matmul_mpi", 128, 1, 2, cfg, real_hw, time_limit_sec=60)
    assert r["status"] == "SUCCESS"
