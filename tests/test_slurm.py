import subprocess

import pytest

from hpcadvisor.scheduler import SlurmScheduler
from hpcadvisor.slurm import JobSpec, SlurmError, render_script, run_cmd, valid_job_id, write_script


def spec(app="matmul_mpi", **kw):
    d = dict(application=app, input_size=8000, cpu_cores=8, threads=1, mpi_processes=8, memory_gb=16.0,
             time_limit_sec=82, seed=42)
    d.update(kw)
    return JobSpec(**d)


def test_mpi_script_matches_synopsis_example(cfg):  # TC-05 (content)
    s = render_script(spec(), cfg)
    for line in ("#SBATCH --job-name=hpcadv_matmul_mpi", "#SBATCH --ntasks=8", "#SBATCH --cpus-per-task=1",
                 "#SBATCH --mem=16384M", "#SBATCH --time=00:02:00"):
        assert line in s
    assert 'mpirun' in s and '-np "$SLURM_NTASKS"' in s and " 8000 42" in s and s.startswith("#!/bin/bash")


def test_openmp_script_sets_threads_and_binding(cfg):
    s = render_script(spec("matmul_omp", cpu_cores=4, threads=4, mpi_processes=1), cfg)
    assert "#SBATCH --ntasks=1" in s and "#SBATCH --cpus-per-task=4" in s
    assert "OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK" in s and "OMP_PROC_BIND=close" in s and "OMP_PLACES=cores" in s


def test_sequential_script(cfg):
    s = render_script(spec("matmul_seq", cpu_cores=1, threads=1, mpi_processes=1), cfg)
    assert "--ntasks=1" in s and "mpirun" not in s


def test_script_rejects_unknown_application_and_bad_numbers(cfg):  # TC-07
    with pytest.raises(SlurmError):
        render_script(spec("matmul_omp; rm -rf /"), cfg)
    with pytest.raises(SlurmError):
        render_script(spec(input_size="8000; id"), cfg)
    with pytest.raises(SlurmError):
        render_script(spec(input_size=-1), cfg)


def test_unsafe_partition_name_rejected(cfg):
    bad = cfg.override(scheduler={"partition": "debug; rm -rf /"})
    with pytest.raises(SlurmError):
        render_script(spec(), bad)
    good = cfg.override(scheduler={"partition": "debug", "account": "proj-1"})
    s = render_script(spec(), good)
    assert "--partition=debug" in s and "--account=proj-1" in s


def test_script_written_with_private_permissions(cfg):
    p = write_script("#!/bin/bash\n", cfg, "weird name/../x")
    assert p.parent == cfg.path("jobs_dir") and (p.stat().st_mode & 0o007) == 0 and p.name == "weird_name_.._x.sh"


def test_command_allow_list_and_no_shell():
    with pytest.raises(SlurmError):
        run_cmd(["rm", "-rf", "/"])
    with pytest.raises(SlurmError):
        run_cmd(["sbatch; rm -rf /"])
    for bad in ("12; id", "$(id)", "", "abc", "1" * 20):
        with pytest.raises(SlurmError):
            valid_job_id(bad)
    assert valid_job_id("4521") == "4521"


def slurm_running() -> bool:
    if not SlurmScheduler.available():
        return False
    try:
        return subprocess.run(["sinfo", "-h"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


@pytest.mark.slurm
@pytest.mark.skipif(not slurm_running(), reason="no running SLURM controller on this machine")
def test_real_sbatch_test_only_accepts_generated_script(cfg, tmp_path):   # TC-05 (acceptance by sbatch)
    p = write_script(render_script(spec("matmul_omp", cpu_cores=1, threads=1, mpi_processes=1, memory_gb=0.2), cfg), cfg, "t")
    r = subprocess.run(["sbatch", "--test-only", str(p)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
