# ADR-014 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| medium | 25 - 45 person-days | low | low / low | 45 % |

We prototyped the reading of the ADR that can work: a powsybl DC backend (pypowsybl 1.16.1, openloadflow DC security
analysis) behind the contract the DC optimizer already calls (`compute_symmetric_batch`), reached from the jitted GA
loop through `jax.pure_callback` and selected by a new `solver_backend` parameter. It matches the jax solver to about
1e-12 MW on splits, disconnections, PST taps, a node-breaker grid, busbar outages as N-1 cases and cross-coupler flows,
and it runs a full DC optimization epoch, but on the same CPU it is 460 - 1,700x slower per topology (case57 to
case1354), and even a cheaper pypowsybl route would leave a gap of about 100 - 300x. The java API and the CPU/GPU
boundary turned out not to be blockers; the per-action precomputation of the jax solver is, so we recommend rejecting
the ADR as stated and keeping only the solver seam for ADR-013. On the relative scale of the
[overview](../experiment-overview.md) the ADR is medium: nothing is unknown, and a harmonized contract, decoupling the
optimizer from the jax static information and a powsybl backend with feature parity together cost 25 - 45 person-days
across four packages. The risk is low, because the backend already matches the jax solver; only the size of the seam
is uncertain. We widened the review's upper bound from 40 to 45 because the seam estimate never became firm (no GPU
benchmark, and ADR-013 built a second, different seam in parallel that has to be reconciled). If we follow the
evidence and build only the seam, the review puts it at about 8 - 14 person-days, which is easy.

Impact on the other reworks is low: only its solver seam matters, as the entry point for ADR-013. Impact on the aim of
this ADR is low: the powsybl backend works and matches the jax solver, but at 460 - 1,700x slower it is no usable
alternative solver for the optimizer.

## Learnings and caveats

- The ADR asks for the jax solver behind the powsybl loadflow contract. That direction is not viable: powsybl providers
  are java SPI classes that take one network per call and have no notion of a batch or an action index, so we would
  need a new java component or design work with the powsybl community, which we did not estimate. This was argued but
  not prototyped. The inverse direction, a ToOp contract that powsybl implements, works with existing pypowsybl APIs
  and needs no upstream work. Of the ADR's three indications, the first two (java API, CPU/GPU boundary) are not
  blockers and the third (precomputed information per action) is decisive.
- The value of a powsybl backend is very likely nil. The gap to jax does not shrink with grid size (603x at 1,364
  buses); on case9241 one topology with 1,000 contingencies would take about 100 - 145 s, against about 1.3 s for dense
  jax and 0.3 - 1.1 s for the ADR-013 sparse prototype, and a DC optimization run scores 10^5 - 10^6 genotypes. Threads
  gave 1.8x at two threads and nothing beyond on the loaded machine.
- ADR-013 depends on ADR-014 and is the only real consumer of its outcome, the seam. As built, a non-jax backend still
  loads the jax static information with its dense PTDF, and mutation, descriptors and PST genes read the jax action set
  and `nodal_injection_information`. A backend for grids that jax cannot hold therefore needs a slim optimizer context
  built from the stored action set. We should plan that decoupling together with ADR-013, not as part of a powsybl
  backend.
- Two different optimizer seams now exist on two local branches, and neither contains the other. ADR-014 adds
  `solver_fn: SymmetricBatchSolverFn` to `compute_overloads`, `scoring_function` and `initialize_genetic_algorithm` plus
  `LoadflowSolverParameters.solver_backend`. ADR-013 adds a `batch_fn` with a different signature (no injections
  argument), a `ptdf_backend` switch (`dense`, `sparse`, `sparse_streamed`) and a streamed variant that returns only the
  worst-k contingencies instead of the full N-1 matrix. The harmonized contract has to be designed once for both and
  has to allow backends that do not return the full N-1 matrix.
- The seam has more than one entry point. The GA uses `compute_symmetric_batch`, `dc_bruteforce` uses
  `run_solver_symmetric` with `aggregate_output_fn` callbacks (relevant for ADR-015), and `validate_loadflow_results`
  and the `convert_to_jax` self-check call jax directly. The metric inputs `branch_limits`, `reassignment_distance`,
  `n_sub_relevant` and the PST start taps live in `DynamicInformation` and have to move into a solver-independent metric
  context.
- The contract refactor reshapes the inputs of the jitted GA hot path (`scoring_function` inside `lax.fori_loop`) and
  needs a GPU no-regression benchmark. The machine had no GPU, so this, the device-to-host round trip of the
  `pure_callback` per GA iteration and the distributed (pmap) behaviour, which the prototype refuses, are unverified.
- Semantic differences between the solvers are silent and only showed up in comparisons against jax: the slack
  convention for outages (15 - 180 MW off with distributed slack), contingencies that powsybl drops when the topology
  already disconnected the element, `ComponentStatus` against `ComputationStatus`, openloadflow solving only the main
  island, transformer orientation (signed flows are untested) and multi-outage islanding. The last one is an open bug
  on the branch: the review found a two-branch contingency on case57 that islands a bus and is still reported as a
  success. Any supported backend needs a standing cross-check suite against jax on realistic CGMES grids with
  multi-outages and busbar outages.
- Busbar outage rows are named `bb_outage_case_<i>` by `update_static_information` and can only be matched to the N-1
  definition by position. Real ids change how the static information and `SolverConfig.contingency_ids` are produced,
  which touches a persisted format and the importer. The busbar outage penalty mode is not implemented for powsybl.
- In bus-branch grids every topology costs a network deepcopy (12 ms on case57, 1.2 s on case9241) plus dataframe
  updates (about 45 ms on case57), because only node-breaker grids can use variants. Making this cheaper probably means
  modelling splits as switches at import time, which couples to ADR-004, ADR-006 and ADR-016; pypowsybl also has no
  remedial action type for moving a terminal between buses in bus-branch grids.
- Multi-timestep is nearly free for jax but multiplies the powsybl cost by the number of timesteps, so a powsybl
  backend works against ADR-009 and ADR-010. Injection combinations (ADR-015) would need a synthetic asset topology per
  combination. Phase angles (ADR-012) come natively from openloadflow, but only at its throughput.
- The security analysis returns one dataframe row per contingency and monitored branch, which reached 5.6 GB RSS on
  case1354 and 10.9 GB on case9241 before we stopped it. A supported backend must stream, aggregate or use the
  sensitivity analysis.
- Two small wins are independent of the decision and could go into `validate_loadflow_results` and the DC checks of
  the AC validator: reusing one `SecurityAnalysis` object and reading `p1` is about 9x faster than
  `run_contingency_analysis_powsybl` on case57, and the DC sensitivity analysis with contingencies matches the security
  analysis to about 1e-11 MW while being 4 - 8x faster on case300 and case1354 (reviewer probe). `dcFastMode` only helps
  when no branches are monitored.
- All timings come from a shared 16-core machine without GPU at load 20 - 60, under `nice -n 15` with two XLA threads;
  treat them as orders of magnitude. Ratios measured within one process are more reliable. The GPU advantage of jax
  comes on top and was not measured. Versions: pypowsybl 1.16.1, jax/jaxlib 0.8.3.

## Experiment state

The branch `experiment/adr-014-dc-in-powsybl` (head `9d614d4e`, local only, not pushed) lives in the worktree
`/home/gk5557/Projects/ToOp/.claude/worktrees/adr-014`; the implementer's notes are in
`docs/experiments/adr-014/NOTES.md` and the raw results in `docs/experiments/adr-014/results/` on that branch.

Implemented: `PowsyblBatchSolver`, `make_powsybl_compute_symmetric_batch` and the folder loader
`load_powsybl_batch_solver` in `packages/dc_solver_pkg/src/toop_engine_dc_solver/powsybl_solver/batch_solver.py`, with
a raw and a ToOp result path and options for `dcFastMode`, cross-coupler flows and busbar outages as N-1 cases; the
optimizer seam (`solver_fn`, `LoadflowSolverParameters.solver_backend`, `get_solver_fn` in `algo_setup`);
`UnsupportedByPowsyblError` for injection combinations, the busbar outage penalty, more than one timestep and
distributed runs; 18 new test cases against jax; benchmark, profiling and thread-probe scripts.

Remaining: the cleaned-up harmonized contract, decoupling from the jax static information, the busbar outage penalty
and real busbar ids, multi-timestep, injection combinations and bruteforce, distributed runs, process parallelism,
faster topology application, a bounded-memory result path, multi-outage islanding, validation on a realistic grid,
and the docs, `.c4` and glossary updates.

Unreviewed work: none on this branch. ADR-014 got no second round, so there are no commits after the round-1 head, no
`wip:` commit and the worktree is clean. The ADR-013 seam we compared against is on `experiment/adr-013-sparse-ptdf`,
partly in its unreviewed round-2 `wip:` commits.

Assessment: an Opus implementer ran round 1, and an independent Opus reviewer reviewed it on 2026-11-30, re-ran 11 of
the new tests and the case57 benchmark, found it conclusive and asked for no further round (its three requests were
optional). We finalized this report on 2026-11-30 from the reviews, NOTES.md and the git history of both branches,
without running tests or benchmarks.

Reproduce from the worktree root after
`export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2`:

- Throughput: `nice -n 15 uv run python docs/experiments/adr-014/benchmark_powsybl_vs_jax.py --grid case57
  --batch-size 16 --jax-batches 5 --powsybl-topologies 32`, and the same with `--grid case300` or `--grid case1354`
  (batch sizes in NOTES.md).
- Security analysis profile: `nice -n 15 uv run python docs/experiments/adr-014/profile_powsybl_sa.py --grid case300`.
- Tests: `nice -n 15 uv run pytest packages/dc_solver_pkg/tests/powsybl_solver/test_batch_solver.py
  packages/topology_optimizer_pkg/tests/dc/genetic_functions/test_powsybl_solver_backend.py` (about 6 minutes).
