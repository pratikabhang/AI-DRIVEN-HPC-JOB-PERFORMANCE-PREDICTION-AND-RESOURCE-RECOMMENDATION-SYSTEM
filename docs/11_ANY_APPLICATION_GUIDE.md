# Any application: register, profile, predict, recommend, submit, learn

The advisor is no longer tied to matrix multiplication. **Any command-line program** (C, Fortran, Python, a vendor binary - anything you
can start with a command line) can be registered. Matrix multiplication is now just one of the registered examples.

## 1. The idea in one picture

```
 register spec  ->  PROFILE (real runs, chosen automatically)  ->  train models  ->  predict / recommend / submit
 (JSON file)        cheap runs first, then where the model is        runtime + memory     |
                    least certain; stops at the target accuracy      + intervals          v
                                                                         track every job: prediction vs actual -> gated retraining
```

**No model can know a program it has never seen.** The system therefore *measures* your application: a profiling campaign runs it
(locally or through `sbatch`) on a small, automatically chosen set of inputs and resource sizes, learns how its runtime and memory scale,
reports the **measured cross-validated error**, and only then predicts. Every prediction carries a 90 % interval and a confidence
level, and is flagged when it extrapolates beyond what was profiled.

## 2. Quick start

```bash
make examples                 # builds 4 example programs: stencil2d, montecarlo_pi, nbody (C/OpenMP), fft_bench (Python/NumPy)
make build                    # (optional) the matmul benchmarks - registered as matmul_omp / matmul_mpi
make apps-register            # registers examples/specs/*.json into apps/
make apps-profile APP=nbody   # real runs; prints progress; stops when the target accuracy is reached
make apps-list                # accuracy of every application
hpcadv app recommend nbody bodies=6000 steps=40 --all     # runtime, interval, memory, risk, cores, nodes, every candidate
hpcadv app run nbody bodies=6000 steps=40                  # runs it with the recommended resources and compares with the prediction
make run                      # dashboard -> Applications
```
On the SLURM cluster (`[scheduler] mode = "slurm"`) the profiling runs and the jobs go through `sbatch`; on a laptop (`HPCADV_SCHEDULER=local`)
they run directly. Everything else is identical.

## 3. Register your own application

Create `apps/my_solver.json` (or `hpcadv app add my_solver.json`):

```json
{
  "name": "my_solver",
  "description": "CFD solver, hybrid MPI+OpenMP",
  "command": ["/shared/apps/my_solver/bin/solver", "--cells={cells}", "--steps={steps}", "--scheme={scheme}", "--threads={threads}"],
  "parallelism": "hybrid",
  "params": [
    {"name": "cells",  "kind": "int",    "min": 100000, "max": 20000000, "scale": "log", "role": "size"},
    {"name": "steps",  "kind": "int",    "min": 10,     "max": 2000,     "scale": "log", "role": "size"},
    {"name": "scheme", "kind": "choice", "choices": ["upwind", "weno5"]}
  ],
  "runtime_regex": "Total wall time: ([0-9.eE+-]+) s",
  "success_regex": "Simulation finished",
  "modules": ["openmpi/4.1.6"],
  "profile_time_limit_sec": 600
}
```

| Field | Meaning |
|---|---|
| `command` | program + arguments as a **list** (never a shell line). Placeholders: `{param}` for your inputs, `{threads}`, `{ranks}`. Relative paths are relative to the project directory. |
| `parallelism` | `serial` (1 core) · `openmp` (threads, one node) · `mpi` (ranks, may span nodes) · `hybrid` (ranks x threads) |
| `params` | the inputs that change the cost. `min`/`max` = range to profile (predictions outside it are flagged). `scale`: `log` for sizes that span orders of magnitude, `linear` otherwise. `role`: `size` (changes the amount of work) or `option`. `choice` for discrete options (solver, scheme). |
| `runtime_regex` | optional; one capture group = seconds the program reports itself (the **last** match wins). Without it the measured wall time of the command is used. |
| `success_regex` | optional; the output must match, otherwise the run counts as FAILED (catches silently wrong runs). |
| `env`, `modules` | restricted character sets; modules are loaded in the job script. |
| `max_threads`, `max_ranks` | limit the resource search for your application. |

**Choose the ranges honestly**: the profiled range is the range the model is validated on. Profile up to the largest input you will really run
(the campaign avoids runs predicted to exceed 60 % of `profile_time_limit_sec`, so you do not pay for the giant corner cases).

### Security model
The advisor executes commands, so: the command is a token list that is **never passed to a shell**; every placeholder value is validated
(numbers inside the declared range, choices from the list) before substitution and each token is quoted in the job script; shells, `sudo`, `env`, `ssh`
are refused as executables; the executable must live under the project, `/opt`, `/usr`, `/home`, `/srv`, `/software` or `[generic].allowed_roots`;
the dashboard **cannot register applications unless you set `[generic] allow_web_registration = true`** (default: off) - registering is
equivalent to running commands, so enable it only on a trusted network. There is no login in the dashboard: use an SSH tunnel.

## 4. Profiling: how it chooses the runs

1. **Cheap start.** A scrambled Sobol design over *all* inputs and resource choices, limited to the lowest 30 % of each size range, plus the smallest
   and the largest resource setting.
2. **Learn, then ask where it matters.** After every batch the models are trained. The next runs are chosen where a bootstrap committee of models
   disagrees most and where the input space is least covered, divided by the predicted cost.
3. **Widen** the size range in stages (30 → 55 → 80 → 100 %), so the final model is validated on the whole declared range.
4. **Stop** when the cross-validated error is below the target (`[generic] target_mape`, default 10 %) *and* the extrapolation error is below 1.5x the
   target, or when the budget is spent (`profile_max_runs`, `profile_max_minutes`). The stop reason is always printed.
5. Runs shorter than `min_runtime_sec` (start-up noise) are recognised: they are not repeated, count only 25 % against the budget, and make the
   campaign move to larger inputs. Failing configurations are recorded (they teach the failure risk) and not repeated.
6. **Repetitions are interleaved** (rep 0 of every configuration, then rep 1, ...). Slow machine-speed drift then averages out in the per-configuration median
   instead of looking like a real effect. On a shared VM this reduced the error of an application from 11.7 % to 9.3 % with identical data volume.

## 5. The models

* Targets: `ln(runtime)` and `ln(peak memory per process)`. Strong scaling, size scaling and most cost laws are power laws, i.e. **linear in log space**.
* Candidates: geometric mean, power law (ridge), power law + constant (start-up / memory baseline), power law with interactions, with squares,
  power law + boosted-tree residual correction, gradient boosting, random forest.
* Selection: **grouped cross-validation** (all repetitions of one configuration stay together) **and an extrapolation test** (train on the cheapest 70 %
  of the size range, test on the largest 30 %); score = average of the two. Then a **parsimony rule**: the simplest model whose score is within 25 %
  of the best wins - flexible models must earn their place (a quadratic won on CV once and overshot 2x in an unprofiled corner; this rule prevents it).
* Training uses the **median of the repetitions** per configuration (cleaner labels); *error and intervals are measured against individual runs*, so
  the numbers you see are what a single real job experiences.
* **Intervals**: split-conformal on the winner's out-of-fold single-run residuals (distribution-free). They widen by 15 % per doubling outside the profiled
  range and with the distance to the nearest profiled configuration ("novelty").
* **Failure risk** = 1 - (1 - P(time limit)) x (1 - P(memory limit)), each probability read from the model's own residual distribution at the requested limit.
  It is as trustworthy as the residual distribution; it is *not* a classifier of organic failures (those need history, see section 7).
* **Memory**: peak RSS per process is measured with `/usr/bin/time` on every rank (install the `time` package on all nodes). Memory per node =
  `memory_safety_margin` x predicted upper peak x ranks on that node + overhead, rounded up to a memory tier and checked against the node budget.
* **Confidence**: `high` = median CV error <= 10 %, extrapolation error <= 20 %, inside the profiled region; `medium` <= 20 %; otherwise `low`.

## 6. Recommendation, submission and learning from every job

The recommender enumerates every (ranks, threads) combination the hardware allows (OpenMP/threads never leave a node; MPI ranks span nodes, placed by
`[cluster] placement`), predicts runtime, interval, memory and risk for each, and excludes candidates that exceed cores/nodes/memory, the risk threshold
or your deadline (judged on the **upper** estimate). Goals: `balanced` (fastest with >= 70 % efficiency), `fastest`, `cheapest` (core-seconds).
Wall time = max(1.5 x prediction, upper estimate) + 30 s, rounded to whole minutes. Every excluded candidate shows why; if nothing is valid it says so.

`Submit` stores the prediction first (immutable), runs the job (sbatch or local), records runtime and peak memory as a new training run and shows the
error and whether the actual value fell inside the interval. After `auto_retrain_after` finished jobs the models are retrained; the new model replaces the
active one only if it is **not worse on the runs the old model never saw** (otherwise it is stored as rejected).

## 7. SLURM history report (any application, no profiling needed)

```bash
make history-report SINCE=2025-01-01        # sacct export + report      (needs slurmdbd)
# or in the dashboard: SLURM history -> upload the sacct file
```
Per job-name family: runtimes (median/p95), time-limit use, requested vs peak memory, CPU efficiency, timeouts, OOM; concrete suggestions
("limit oversized: 31 % used - 4h20m would cover p95 + 30 %", "memory oversized", "low CPU efficiency on 64 cores", "N jobs hit the time limit"),
and the share of core-hours that were idle. Suggestions appear only with at least 5 completed jobs of a family.

## 8. Measured results (what we actually observed)

All measured **on the 1-vCPU shared virtual machine used for development** - real executions, no simulation. Because that machine has one core,
these runs test how the models learn *input scaling*; the *parallel resource dimension* (threads/ranks/nodes) is exercised by the unit tests with a known
scaling law and must be measured by **you** on the cluster (`make apps-profile APP=...`). The shared VM also drifts in speed over minutes
(lag-1 autocorrelation of the residuals 0.5-0.7), which sets a noise floor of roughly 5-10 % for compute-bound codes and more for memory-bound ones.

| Application | Kind | Runs used | CV error mean / median | Extrapolation error |
|---|---|---|---|---|
| montecarlo_pi (OpenMP) | compute, trivial scaling | 40-48 | 3.2-5.0 % / 2.2-3.5 % | 4.5-10.5 % |
| nbody (OpenMP) | compute, n^2 x steps | 147 | 9.3 % / 8.7 % | 7.1 % |
| fft_bench (Python/NumPy) | serial, n log n | 122 | 9.2 % / 7.6 % | 8.9 % |
| stencil2d (OpenMP) | memory-bandwidth bound | 147 | 18.9 % / 14.4 % | 19.3 % |

* A job **outside** the profiled range (montecarlo_pi, 1500 M samples vs profiled maximum 1386 M) was flagged with two warnings, predicted 8.09 s and ran
  in 8.71 s (error 7.1 %), inside the 90 % interval [6.3, 11.9] s.
* On a **known synthetic law** with 3 % injected noise (T = a + c n^1.5 steps / threads^0.85), 78 runs gave a mean error of **5.3 %** on 150 unseen
  configurations (90th percentile 11 %), and the 90 % intervals covered the truth.
* The stencil result shows the honest limit: a memory-bound code on a noisy shared VM stays near 15-20 %; the system reports that (confidence `medium`/`low`)
  instead of hiding it. Dedicated, exclusive nodes (`[cluster] exclusive_benchmarks = true`) are much quieter.

**What you can and cannot expect.** With enough profiling runs on a quiet node, regular compute codes reach single-digit percent error and the
advisor will say so; irregular codes (adaptive meshes, convergence-dependent iteration counts, data-dependent branching) have a noise/structure floor that no
input-size model removes - for those the interval is wide and the confidence is `low`, which is the correct answer. The advisor does not guess about
inputs it was not given: if the cost depends on something that is not a declared parameter (a mesh file, a physics option), add it as a parameter.

## 9. REST API (JSON)

| Endpoint | Purpose |
|---|---|
| `GET /api/v2/apps` | applications, inputs, run counts, model accuracy |
| `POST /api/v2/apps/<name>/predict` | `{"values": {...}, "goal": "fastest", "deadline_sec": 600, "risk_threshold": 0.05}` -> best candidate + all candidates |
| `POST /api/v2/apps/<name>/submit` | `{"values": {...}, "ranks": 4, "threads": 8}` |
| `POST /api/v2/apps/<name>/profile` | `{"target_mape": 8, "max_runs": 100}` (asynchronous) |
| `GET /api/v2/apps/<name>/campaign` | progress of the last campaign |
| `POST /api/v2/jobs/<id>/refresh` | poll a job |
| `POST /api/v2/history/analyse` | `{"sacct": "<text>"}` -> report |

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `executable ... not found` | build it first (`make examples`, `make build`) or give an absolute path under an allowed directory |
| campaign: "N runs were shorter than 0.02 s" | raise the `min` of the size inputs; start-up noise cannot be modelled |
| `no trained model` | run the profiling campaign (needs `min_runs_to_train` = 10 successful runs) |
| confidence `low`, wide interval | more profiling runs (`--max-runs`), narrower input range, or a missing input parameter |
| no memory model | install the `time` package on **all** nodes (peak RSS comes from `/usr/bin/time`) |
| MPI application fails across nodes | `make cluster-check`; set `mpi_launcher`; see `docs/10_CLUSTER_GUIDE.md` |
| profiling on the cluster is slow | each run is a real `sbatch --wait` job; lower `profile_reps`, the ranges or `profile_time_limit_sec` |
