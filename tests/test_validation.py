import pytest

from hpcadvisor.validation import ValidationError, check_hardware_limits, validate_workload


def ok(**kw):
    d = {"application": "matmul_omp", "input_size": 1000, "cpu_cores": 4, "memory_gb": 2}
    d.update(kw)
    return d


def test_valid_openmp_derives_threads(cfg, hw):
    wl, warns = validate_workload(ok(), cfg, hw)
    assert (wl.threads, wl.mpi_processes, wl.cpu_cores) == (4, 1, 4) and warns == []


def test_valid_mpi_derives_processes(cfg, hw):
    wl, _ = validate_workload(ok(application="matmul_mpi"), cfg, hw)
    assert (wl.threads, wl.mpi_processes) == (1, 4)


@pytest.mark.parametrize("bad", [
    ok(application="matmul_omp; rm -rf /"),   # TC-07 injection
    ok(application="unknown"),                 # TC-06
    ok(input_size=-5), ok(input_size="abc"), ok(input_size=5), ok(input_size=10**9),
    ok(input_size=True), ok(input_size=100.5), ok(memory_gb=0), ok(memory_gb="nan"), ok(memory_gb=float("inf")),
    ok(cpu_cores=0), ok(cpu_cores=10**6), ok(gpu=1), ok(gpu=2), ok(time_limit_sec=-1),
])
def test_invalid_inputs_rejected(cfg, hw, bad):
    with pytest.raises(ValidationError):
        validate_workload(bad, cfg, hw)


def test_non_dict_rejected(cfg, hw):
    with pytest.raises(ValidationError):
        validate_workload("matmul_omp", cfg, hw)


def test_inconsistent_parallel_settings(cfg, hw):
    with pytest.raises(ValidationError):
        validate_workload(ok(application="matmul_seq", cpu_cores=4), cfg, hw)
    with pytest.raises(ValidationError):
        validate_workload(ok(threads=2, cpu_cores=4), cfg, hw)
    with pytest.raises(ValidationError):
        validate_workload(ok(application="matmul_mpi", threads=2), cfg, hw)   # no uncontrolled MPI x OpenMP


def test_hardware_warning_and_hard_check(cfg, hw):
    wl, warns = validate_workload(ok(cpu_cores=16), cfg, hw)
    assert warns and "oversubscribe" in warns[0]
    with pytest.raises(ValidationError):
        check_hardware_limits(wl, hw)
    wl2, _ = validate_workload(ok(memory_gb=100), cfg, hw)
    with pytest.raises(ValidationError):
        check_hardware_limits(wl2, hw)
