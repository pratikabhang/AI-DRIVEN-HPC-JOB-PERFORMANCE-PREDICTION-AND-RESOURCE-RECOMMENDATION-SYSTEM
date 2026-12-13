import math

import pytest

from hpcadvisor.analysis import amdahl, efficiency, karp_flatt, speedup
from hpcadvisor.features import est_mem_gb
from hpcadvisor.parsing import (parse_result_line, parse_sacct, parse_time_wrapper, to_gb, to_seconds)
from hpcadvisor.scheduler import outcome_from_slurm
from hpcadvisor.slurm import format_walltime


def test_to_seconds_with_days_and_hms():  # TC-04
    assert to_seconds("00:00:37") == 37
    assert to_seconds("1-02:03:04") == 86400 + 2 * 3600 + 3 * 60 + 4
    assert to_seconds("01:05.500") == pytest.approx(65.5)
    assert to_seconds("") == 0.0


def test_to_gb_suffixes():  # TC-04
    assert to_gb("1048576K") == pytest.approx(1.0)
    assert to_gb("2048M") == pytest.approx(2.0)
    assert to_gb("3G") == 3.0
    assert to_gb("") == 0.0


def test_parse_sacct_takes_max_rss_from_steps():
    out = ("4521|COMPLETED|0:0|8|00:00:37|00:04:56|04:40.000||16G\n"
           "4521.batch|COMPLETED|0:0|8|00:00:37|00:04:56|04:40.000|8806400K|\n")
    acc = parse_sacct(out)
    assert acc["state"] == "COMPLETED" and acc["elapsed_sec"] == 37 and acc["cpu_time_sec"] == 296
    assert acc["max_rss_gb"] == pytest.approx(8806400 / 1024**2)


def test_parse_sacct_no_data_returns_none():
    assert parse_sacct("") is None


def test_parse_result_and_time_wrapper():
    r = parse_result_line("noise\nRESULT,matmul_omp,512,4,0.123456,OK,1.5e+07,0.123456\n")
    assert r["input_size"] == 512 and r["workers"] == 4 and r["program_status"] == "OK"
    assert parse_result_line("nothing here") is None
    assert parse_time_wrapper("x\nTIMEV,1.50,102400\n")["max_rss_gb"] == pytest.approx(0.09765625)


def test_outcome_pending_when_no_data():  # TC-15
    assert outcome_from_slurm(None, "") is None


def test_outcome_timeout_and_wrong():
    assert outcome_from_slurm({"state": "TIMEOUT", "elapsed_sec": 60}, "")["status"] == "TIMEOUT"
    bad = outcome_from_slurm({"state": "COMPLETED"}, "RESULT,matmul_seq,10,1,0.1,WRONG,1.0,0.1")
    assert bad["status"] == "WRONG_RESULT"


def test_memory_model_matches_synopsis():
    # synopsis: n=8000, p=8 -> (p+4) * 8 n^2 bytes ~ 6.1e9 bytes = 5.72 GiB; OpenMP: 3 matrices
    assert est_mem_gb("matmul_mpi", 8000, 8) == pytest.approx(12 * 8 * 8000**2 / 1024**3)
    assert est_mem_gb("matmul_omp", 8000) == pytest.approx(3 * 8 * 8000**2 / 1024**3)


def test_performance_formulas():
    assert speedup(10, 2) == 5 and efficiency(6.1, 8) == pytest.approx(0.7625)
    assert karp_flatt(6.1, 8) == pytest.approx(0.0445, abs=1e-3)   # synopsis worked example
    assert karp_flatt(1.0, 1) is None
    assert amdahl(0.95, 8) == pytest.approx(5.93, abs=0.01)          # synopsis Table 37
    assert amdahl(0.99, 8) == pytest.approx(7.48, abs=0.01)


@pytest.mark.parametrize("sec,expected", [(82, "00:02:00"), (1, "00:01:00"), (60, "00:01:00"), (61, "00:02:00"),
                                          (3600, "01:00:00"), (90000, "1-01:00:00")])
def test_walltime_rounding_up(sec, expected):
    assert format_walltime(sec) == expected
    assert math.ceil((1.5 * 34.7 + 30) / 60) == 2   # synopsis example
