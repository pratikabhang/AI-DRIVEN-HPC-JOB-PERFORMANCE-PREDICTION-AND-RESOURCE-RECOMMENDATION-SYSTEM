"""Cluster support: topology parsing, node placement, per-node memory, multi-node scripts, recommendation limits,
emulated-limit outcomes and the multi-node dataset matrix. (No SLURM needed: sinfo output is simulated.)"""
import pytest

from hpcadvisor import cluster as cl
from hpcadvisor.collect import PROFILES, auto_workers, risk_memory_matrix, runtime_matrix
from hpcadvisor.config import Hardware, detect_hardware
from hpcadvisor.dataset import RAW_COLUMNS, clean, load_raw
from hpcadvisor.features import make_frame
from hpcadvisor.parsing import parse_time_wrapper
from hpcadvisor.predict import Predictor
from hpcadvisor.recommend import memory_tier_gb, recommend, worker_candidates
from hpcadvisor.scheduler import outcome_from_slurm
from hpcadvisor.slurm import JobSpec, SlurmError, make_jobspec, render_script
from hpcadvisor.validation import ValidationError, Workload, check_hardware_limits

SINFO = "node1|4|7800|1:4:1|idle\nnode2|4|7800|1:4:1|mixed\nnode3|4|7800|1:4:1|allocated\n"


@pytest.fixture
def chw():
    """1 master + 3 workers, 4 cores and 8 GB each."""
    return Hardware("cluster", 12, 12, 24.0, 12, 20.4, False, False, False, nodes=3, cores_per_node=4,
                    node_memory_gb=8.0, max_node_memory_gb=6.8, cluster=True, node_names=("w1", "w2", "w3"))


def wl(app, n, w, mem, tl=300):
    th, pr = (w, 1) if app == "matmul_omp" else (1, w) if app == "matmul_mpi" else (1, 1)
    return Workload(app, n, w if app != "matmul_seq" else 1, th, pr, mem, 0, tl)


# ---------------------------------------------------------------- topology
def test_parse_and_summarize_sinfo():
    s = cl.summarize(cl.parse_sinfo(SINFO))
    assert (s["nodes"], s["cores_per_node"]) == (3, 4) and abs(s["node_memory_gb"] - 7.617) < 0.01


def test_down_and_heterogeneous_nodes_are_handled():
    txt = SINFO + "node4|8|16000|1:8:1|down*\nnode5|2|4000|1:2:1|idle\n"
    s = cl.summarize(cl.parse_sinfo(txt))
    assert s["nodes"] == 4 and s["cores_per_node"] == 2            # smallest usable node defines the limit
    assert any("not usable" in w for w in s["warnings"]) and any("heterogeneous" in w for w in s["warnings"])


def test_hyperthreads_are_not_counted_as_cores():
    s = cl.summarize(cl.parse_sinfo("n1|8|16000|1:4:2|idle\n"))
    assert s["cores_per_node"] == 4


def test_no_usable_node_is_an_error():
    with pytest.raises(SlurmError):
        cl.summarize(cl.parse_sinfo("n1|4|8000|1:4:1|down*\n"))


def test_single_machine_defaults(hw):
    assert hw.nodes == 1 and hw.cores_per_node == hw.physical_cores and not hw.cluster
    assert hw.max_node_memory_gb == hw.max_memory_gb


def test_detect_cluster_hardware_uses_sinfo(cfg, monkeypatch):
    monkeypatch.setattr(cl, "query_sinfo", lambda part="", timeout=15: cl.parse_sinfo(SINFO, part))
    hw = detect_hardware(cfg.override(scheduler={"mode": "slurm"}, hardware={"max_cores": 0}))
    assert hw.cluster and hw.nodes == 3 and hw.physical_cores == 12 and hw.cores_per_node == 4
    assert hw.max_cores == 12 and hw.max_node_memory_gb < hw.node_memory_gb < hw.memory_gb


def test_detect_falls_back_to_local_without_sinfo(cfg, monkeypatch):
    def boom(*a, **k):
        raise SlurmError("no sinfo")
    monkeypatch.setattr(cl, "query_sinfo", boom)
    hw = detect_hardware(cfg.override(scheduler={"mode": "slurm"}))
    assert not hw.cluster and hw.nodes == 1


# ---------------------------------------------------------------- placement and memory
def test_node_placement():
    assert cl.nodes_for("matmul_omp", 4, 4, 3) == 1 and cl.nodes_for("matmul_seq", 1, 4, 3) == 1
    assert [cl.nodes_for("matmul_mpi", w, 4, 3) for w in (1, 4, 5, 8, 12)] == [1, 1, 2, 2, 3]
    assert cl.nodes_for("matmul_mpi", 3, 4, 3, "spread") == 3


def test_per_node_memory_covers_rank0():
    # 10 ranks on 3 nodes -> 4 ranks/node; rank-0 node holds (4+4) of (10+4) matrices
    assert cl.per_node_memory_gb("matmul_mpi", 14.0, 10, 3) == pytest.approx(8.0)
    assert cl.per_node_memory_gb("matmul_mpi", 5.0, 1, 1) == 5.0
    assert cl.per_node_memory_gb("matmul_omp", 5.0, 4, 1) == 5.0


def test_memory_tier_respects_node_budget(cfg, chw):
    need = 0.0 + 4.0                                 # tier >= 6 GB total for a single-node job -> 8 > 6.8: none fits
    assert memory_tier_gb(need, cfg, chw, "matmul_omp", 4) is None
    assert memory_tier_gb(1.0, cfg, chw, "matmul_omp", 4) == 2


def test_features_use_node_cores_for_openmp(chw):
    f = make_frame([wl("matmul_omp", 1000, 4, 1.0), wl("matmul_mpi", 1000, 8, 3.0)], 12, 4, "pack", 3)
    assert f["oversub_ratio"].tolist() == [1.0, 8 / 12] and f["nodes"].tolist() == [1, 2]


# ---------------------------------------------------------------- validation
def test_openmp_cannot_span_nodes(chw):
    with pytest.raises(ValidationError, match="single-node"):
        check_hardware_limits(wl("matmul_omp", 1000, 8, 1.0), chw)
    check_hardware_limits(wl("matmul_mpi", 1000, 12, 2.0), chw)          # MPI may use the whole cluster


def test_per_node_memory_limit_enforced(chw):
    with pytest.raises(ValidationError, match="per node"):
        check_hardware_limits(wl("matmul_omp", 1000, 2, 7.5), chw)


# ---------------------------------------------------------------- scripts
def test_multi_node_mpi_script(cfg, chw):
    s = render_script(make_jobspec(wl("matmul_mpi", 4096, 10, 8.0), cfg, chw), cfg)
    for line in ("#SBATCH --nodes=3", "#SBATCH --ntasks=10", "#SBATCH --ntasks-per-node=4", "#SBATCH --mem=4682M"):
        assert line in s
    assert "NODELIST," in s and 'mpirun' in s and "$TIMECMD" in s


def test_single_node_job_has_no_nodes_flag(cfg, chw):
    s = render_script(make_jobspec(wl("matmul_omp", 1024, 4, 1.0), cfg, chw), cfg)
    assert "--nodes" not in s and "--ntasks-per-node" not in s


@pytest.mark.parametrize("launcher,needle", [("srun", "srun --mpi=pmix -n"), ("mpirun_hostfile", "--hostfile")])
def test_mpi_launchers(cfg, chw, launcher, needle):
    c = cfg.override(execution={"mpi_launcher": launcher})
    assert needle in render_script(make_jobspec(wl("matmul_mpi", 1024, 8, 4.0), c, chw), c)


def test_bad_launcher_and_module_rejected(cfg, chw):
    with pytest.raises(SlurmError):
        render_script(make_jobspec(wl("matmul_mpi", 1024, 8, 4.0), cfg.override(execution={"mpi_launcher": "sh -c x"}), chw),
                      cfg.override(execution={"mpi_launcher": "sh -c x"}))
    bad = cfg.override(execution={"module_loads": ["openmpi; rm -rf /"]})
    with pytest.raises(SlurmError):
        render_script(make_jobspec(wl("matmul_omp", 1024, 2, 1.0), bad, chw), bad)
    ok = cfg.override(execution={"module_loads": ["openmpi/4.1.6"]})
    assert "module load openmpi/4.1.6" in render_script(make_jobspec(wl("matmul_omp", 1024, 2, 1.0), ok, chw), ok)


def test_emulated_limits_in_script(cfg, chw):
    s = render_script(make_jobspec(wl("matmul_omp", 2048, 2, 0.3), cfg, chw, rlimit_data_gb=0.3,
                                   soft_time_limit_sec=0.8, exclusive=True), cfg)
    assert "prlimit --data=322122547" in s and "timeout -s TERM -k 3 0.800s" in s
    assert "SOFTLIMIT,TIMEOUT" in s and "#SBATCH --exclusive" in s and s.rstrip().endswith('exit "$rc"')


def test_negative_cluster_numbers_rejected(cfg):
    with pytest.raises(SlurmError):
        render_script(JobSpec("matmul_mpi", 100, 2, 1, 2, 1.0, 60, nodes=0), cfg)


# ---------------------------------------------------------------- outcomes
def test_soft_timeout_and_oom_markers():
    acc = {"state": "FAILED", "exit_code": "124:0", "elapsed_sec": 1, "source": "sacct"}
    assert outcome_from_slurm(acc, "JOBINFO,1\nSOFTLIMIT,TIMEOUT,0.5\n")["status"] == "TIMEOUT"
    assert outcome_from_slurm({**acc, "exit_code": "2:0"}, "allocation failed\n")["status"] == "OUT_OF_MEMORY"
    ok = {"state": "COMPLETED", "exit_code": "0:0", "elapsed_sec": 1, "source": "sacct"}
    assert outcome_from_slurm(ok, "RESULT,matmul_seq,200,1,0.5,OK,1.0,0.5\n")["status"] == "SUCCESS"


def test_time_wrapper_takes_maximum_over_mpi_ranks():
    tw = parse_time_wrapper("TIMEV,1.0,1048576\nTIMEV,1.5,2097152\nTIMEV,0.9,500\n")
    assert tw["elapsed_wall_sec"] == 1.5 and tw["max_rss_gb"] == pytest.approx(2.0)


# ---------------------------------------------------------------- recommendation on a cluster
def test_worker_candidates_include_whole_nodes(cfg, chw):
    assert worker_candidates(cfg, chw) == [1, 2, 4, 8, 12, 16, 32, 64]


def test_recommend_cluster_constraints(cfg, chw, tmp_path):
    pred = Predictor(cfg, chw, models_dir=tmp_path / "none")
    r = recommend(pred, "matmul_omp", 4096, cfg, chw, goal="fastest", search_implementations=True)
    assert r["valid"]
    for c in r["candidates"]:
        if c["application"] == "matmul_omp" and c["cores"] > 4:
            assert any("ONE node" in e or "allocatable" in e for e in c["excluded"])
        if c["application"] == "matmul_mpi" and c["cores"] in (8, 12) and not c["excluded"]:
            assert c["nodes"] == (2 if c["cores"] == 8 else 3) and c["mem_per_node_gb"] <= chw.max_node_memory_gb
        if c["application"] == "matmul_mpi" and c["cores"] > 12:
            assert c["excluded"]
    assert r["constraints"]["nodes"] == 3 and "node(s)" in r["explanation"]


def test_recommend_excludes_candidates_that_do_not_fit_a_node(cfg, chw, tmp_path):
    pred = Predictor(cfg, chw, models_dir=tmp_path / "none")
    r = recommend(pred, "matmul_omp", 12000, cfg, chw)        # 3 x 1.07 GB x 1.5 > 6.8 GB node budget
    assert not r["valid"] and "NO VALID" in r["explanation"]


# ---------------------------------------------------------------- dataset
def test_cluster_runtime_matrix(cfg, chw):
    assert PROFILES["cluster"]["workers"] == "auto"
    assert auto_workers(chw) == ([1, 2, 4], [1, 2, 4, 8, 12])
    rt = runtime_matrix("cluster", cfg, chw, False)
    assert max(e.workers for e in rt if e.application == "matmul_omp") == 4
    mpi12 = [e for e in rt if e.application == "matmul_mpi" and e.workers == 12]
    assert mpi12 and all(e.nodes == 3 for e in mpi12)
    assert all(e.memory_gb <= chw.max_memory_gb for e in rt)
    assert all(e.threads <= 4 for e in risk_memory_matrix("cluster", cfg, chw, False))


def test_old_csv_without_nodes_column_still_loads(cfg, tmp_path):
    from hpcadvisor.synthetic import make_synthetic
    raw = make_synthetic(sizes=[500, 1000], reps=1).drop(columns=["nodes"])
    raw.to_csv(cfg.path("raw_dir") / "legacy.csv", index=False)
    d = load_raw(cfg)
    assert set(d["nodes"]) == {1} and "nodes" in RAW_COLUMNS
    cleaned, rep = clean(d)
    assert rep["multi_node_rows"] == 0 and "log_nodes" in cleaned.columns


# ---------------------------------------------------------------- dashboard on a cluster
def test_dashboard_shows_cluster_and_multi_node_recommendation(cfg, chw):
    from hpcadvisor.web.app import create_app
    app = create_app(cfg, hw=chw, sync_local=True)
    app.config["TESTING"] = True
    c = app.test_client()
    assert "3 compute node(s)" in c.get("/status").get_data(as_text=True)
    with c.session_transaction() as s:
        s["csrf"] = "tok"
    r = c.post("/advisor", data={"application": "matmul_mpi", "input_size": "3000", "cpu_cores": "12",
                                 "memory_gb": "8", "csrf_token": "tok", "goal": "fastest"})
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "<th>nodes</th>" in html and "#SBATCH --nodes=3" in html
