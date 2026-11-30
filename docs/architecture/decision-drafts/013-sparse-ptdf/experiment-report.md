# ADR-013 experiment report

## Summary

| Route | Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- | --- |
| 1: abstractions around the low-level routines | hard | 30 - 60 person-days | high | low / high | 40 % (whole ADR) |
| 2: Woodbury solver rebuild in Rust | hard | 55 - 110 person-days | high | low / high | not prototyped |

The experiment built a CPU sparse-LU counterpart for every routine that touches the dense PTDF (BSDF, MODF, LODF,
N-0, N-1, multi-outages, injection outages, busbar outages incl. the skeleton retry, PST taps) and a sparse-first
preprocessing that never builds the full dense PTDF, and checked all of it number by number against the dense jax
path. The reviewed round 1 showed that the mathematics is sound (2e-10 relative or better) and that memory grows
linearly (1.87 GB at 46k buses against 5.5 GB for one dense topology at 9k buses). An unreviewed round 2 then ran the
DC optimizer on the sparse backend behind a switch, completed the end-to-end run on case9241, measured process
scaling and a powsybl baseline, and started on the Woodbury versus LU-update question. The grade stays hard: route 1
alone is above 30 person-days, it crosses package boundaries and changes the stored static information, and no
measurement shows that a CPU sparse backend gives a useful search throughput at Europe scale. On the same CPU the
sparse batch is still about 15 % slower than the dense one at 9k buses, there is no GPU baseline, and the experiment
did not answer whether rank-(k+1) Woodbury updates per N-1 case beat LU updates (Bennett, Forrest-Tomlin), which is
the question the revised ADR asks. Route 2 was not prototyped at all; its estimate is a desk estimate.

Impact on the other reworks is low: no other ADR builds on it. Impact on the aim of this ADR is high: it is the only
route to grids well above 10k buses, because the memory grows linearly (1.87 GB at 46k buses against 5.5 GB for one
dense topology at 9k), although a useful search throughput is not shown yet.

## Learnings and caveats

- **Effort basis.** Route 1 starts from the round-1 review's 35 - 60 person-days. Round 2 prototyped, unverified,
  several items the review priced (optimizer bridge, shared base columns, PST path, busbar-outage penalty mode,
  streamed N-1, residual fallback, part of the dense operator port), so we lower the low end to 30; the high end stays
  at 60 because the throughput, GPU and Woodbury questions are open. Route 2 saves the dense operator seam and the
  Python sparse implementation, but adds a Rust rewrite of the PTDF routines and the N-1 orchestration, a compiled
  extension with bindings, wheels and CI, and the shared loadflow interface of ADR-014; preprocessing, persistence,
  optimizer integration, at-scale validation and docs remain as in route 1. It is a desk estimate without any Rust
  prototype, hence the wide range.
- **Woodbury versus LU update is not answered.** The prototype's main path is already a design without LU updates:
  one base factorisation, every topology as a low-rank correction of the operator, and the base columns of all
  outaged branches solved once per batch, because they do not depend on the topology (sharing them made the
  integrated batch 2.9x faster). A Bennett rank-1 LU update and a rank-(k+1) Woodbury N-1 kernel exist side by side
  only in the last unreviewed wip commit (`sparse/lu_update.py`). They are tested for correctness on case14 with
  disconnections and on a small indefinite matrix, but nothing was timed. The LU-update route covers only
  disconnections there; bus splits would need a bordered factorisation or a pre-allocated bus B node. Structurally the
  LU-update route needs one solve per outage and topology with the updated factors, while the Woodbury route shares
  the base columns across all topologies, which favours Woodbury; we count the missing measurement as risk.
- **The ADR's link between Woodbury and a Rust rebuild does not hold as stated.** The Woodbury-style formulation runs
  behind a Python operator next to the unchanged jax aggregation, metrics and repertoire code, so choosing Woodbury
  does not by itself force route 2. What a Rust rebuild could still buy is a faster kernel and less Python overhead
  per topology, which the experiment did not measure. Route 2's binding to a shared loadflow interface depends on
  ADR-014, whose text leans towards rejection; route 1 needs nothing from ADR-014.
- **Plan sparse-first preprocessing as stage 1.** It is independently useful for the GPU solver on regional problems
  and the cheapest valuable slice (we estimate 4 - 8 person-days). On case9241 region 0 it lowered the peak memory of
  preprocessing from 4.25 to 1.49 GB and skipped the 15.6 s `compute_ptdf`; the full stage took 111 s against
  138.6 s, because network data extraction (42 - 44 s) and bridging branches (34 - 35 s) dominate, not the PTDF.
- **Action enumeration is a scale blocker independent of the PTDF.** The round-1 hang on case9241 was the default
  `action_set_clip` of 2^23 for stations with 37 and more branches; with 1024 the stage takes 14 - 22 s. The clipped
  enumeration is unseeded and therefore not reproducible (pre-existing). The round-1 claim of a 17x faster action
  filter was JIT compilation; in steady state the dense and the sparse filter both cost about 2.5 - 2.7 ms per action.
- **Speed is not the sparse win on CPU at 9k buses; memory is.** The integrated sparse batch reached 0.90
  topologies/s against 1.02 - 1.06 for the jitted dense batch on case9241 region 0, because both materialise the N-1
  matrix. A streamed N-1 aggregation exists in a wip commit but was never timed, and it is exact only for a subset of
  the metrics. The N-1 work stays n_failures x n_monitored per topology and timestep on any backend (about 3 s per
  topology at 46k buses with 1000 outages and all branches monitored, one core), and time series (ADR-009, ADR-010)
  multiply it. Base solves are close to half of the sparse N-1 time, so a faster kernel still matters; CHOLMOD, KLU
  or PARDISO would be a new dependency with a licence check against MPL-2.0.
- **Parallel scaling is sublinear.** Forked processes over topology chunks after one shared base solve gave 2.15x at
  4 processes at load 23 - 26, and about 2.0 - 2.1x in a rerun at load 8 - 15, against 1.35x for a thread pool. We
  should not plan on linear core scaling until it is measured on an idle machine; parallelism within one topology,
  which the ADR names as an advantage of the Woodbury route, was not measured.
- **The powsybl DC solver is no alternative for the inner loop.** The OpenLoadFlow DC security analysis took 20 s
  (`dcFastMode`) to 40 s per topology for 1000 outages on case9241pegase with `threadCount` 2, against about 1 s in
  ToOp. It stays the validation reference. `threadCount` must be passed as a security analysis parameter.
- **Optimizer coupling is small but real.** `compute_symmetric_batch` runs inside a jitted `lax.fori_loop` with
  optional `jax.pmap`; round 2 bridged it with a `pure_callback` host batch behind a `ptdf_backend` switch on
  `initialize_genetic_algorithm` (79 added and 19 removed source lines in topology_optimizer_pkg, wip included). The
  notes report the same repertoire as dense on case14 and Oberrhein up to one fitness tie (unverified). The kafka
  worker, `run_solver` and a `LoadflowSolverParameters` field are not wired. On a GPU the callback would move the
  batch across the device boundary every iteration, so the sparse backend is a CPU backend and a deployment question.
- **Hot-path regression risk is bounded on CPU only.** `lodf` and `bsdf` read the PTDF through a dense operator
  interface and no longer form the dense `pedf`; compile time and runtime show no systematic difference within the
  noise of about 30 % on CPU. The GPU effect and the port of the other routines (multi_outages, disconnections,
  busbar_outage, contingency_analysis, pst) are open.
- **Persisted format and migration.** `static_information.hdf5` stores the dense ptdf today. The operator from
  preprocessing has to be stored next to it, because the operator rebuilt from the static information is exact only
  for unreduced grids without PSTs. This needs a `folder_structure.py` entry, `inputs.py` validation, the
  `ptdf_size_bytes` statistic and the `03-storage`, `05-importer`, `12-parameters` and DC optimizer `.c4` views, and it
  couples to ADR-005 and ADR-016 (stored imports and action sets). Existing stored data stays loadable only if the
  dense ptdf remains present or optional.
- **Numerics.** The susceptance matrix is indefinite on realistic grids (16 negative susceptances in case9241pegase).
  Round 2 added a residual probe with a fallback to pivoting LU; tiny pivots, not zero diagonals, are the failure
  mode. Bennett's update has no pivoting and only records the smallest pivot ratio.
- **Side findings worth taking regardless.** The dense busbar-outage penalty failed under beartype with
  `clip_bb_outage_penalty=True` (fixed on the branch in `32b833cd`); `example_grids.case9241_pandapower` marks the
  slack as a relevant substation; the sparse module must sit under the jaxtyping import hook, or dimension names leak
  from the jitted caller into the host callback.
- **Coupling with other ADRs.** ADR-012 (phase angles) edits the same solver files, but the sparse base yields angles
  almost for free. ADR-014 and any change to the scoring loop touch the same lines in `scoring_functions.py`.
- **Code shape.** `sparse/ptdf_operator.py` has grown to 1455 lines that mix operator, persistence, formulas and
  batch orchestration, and `compute_symmetric_batch_sparse` duplicates the dense orchestration. We expect a
  restructuring, not a merge of the branch.
- **Hardware.** The machine had no GPU and was heavily shared (load 8 - 75 on 16 cores, noise about 30 %). All dense
  numbers are float64 CPU jax, so the crossover near 6k buses says nothing about GPU dense against sparse CPU. The
  go / no-go per grid size needs a GPU run by the owner (`benchmark_sparse_ptdf.py --keep-platform`).

## Experiment state

- Branch `experiment/adr-013-sparse-ptdf`, local only and not pushed, in the worktree `.claude/worktrees/adr-013`.
  Notes in `docs/experiments/adr-013/NOTES.md`, raw results in `docs/experiments/adr-013/results/`.
- Implemented: the sparse operator and all PTDF routines incl. both busbar outage modes and the PST optimisation
  path, sparse-first preprocessing with the sparse action filter, operator persistence functions (HDF5, pickle), the
  residual check with pivoting fallback, the optimizer host batch behind a switch, a streamed N-1, `lodf` and `bsdf`
  on a dense operator interface, Bennett and Woodbury kernels for disconnections, and benchmarks for all of it.
- Remaining: the Woodbury versus LU-update timing, the operator port of the other dense routines, worker and
  parameter wiring, persistence in the folder structure, a timed streamed batch at scale, process scaling on an idle
  machine, the GPU comparison, a faster sparse kernel, an end-to-end run at 20 - 50k buses, docs, glossary and
  `.c4` updates, and anything of route 2.
- Unreviewed: round 2, 17 commits after the round-1 head `479849f0` up to `bf762c98`. The commits `a74ae138`
  (streamed N-1, sparse busbar-outage penalty mode) and `bf762c98` (`lu_update.py`) are wip with hooks skipped.
  NOTES.md predates them, still lists those items as missing, does not mention the LU-update kernels or the low-load
  scaling rerun, and has a placeholder line in its test list.
- Assessment: an Opus implementer ran rounds 1 and 2; a Fable reviewer graded round 1 on 2026-11-27 and re-ran its
  tests and key benchmarks. On 2026-11-30 we folded in the unreviewed round 2 by reading its commits and notes,
  without running tests or benchmarks, and assessed against the ADR text as revised on 2026-11-30.
- Reproduce: the commands under "Reproduce" in NOTES.md, with `JAX_PLATFORMS=cpu`, fixed BLAS and XLA thread counts
  and `nice -n 15`. The key ones are `benchmarks/benchmark_sparse_ptdf.py` (dense against sparse up to
  `tile5:case9241pegase`), `benchmark_sparse_end_to_end.py --action-set-clip 1024`,
  `benchmark_sparse_process_scaling.py --processes 1 2 4`, `benchmark_powsybl_dc_security_analysis.py`,
  `benchmark_ptdf_operator_dense.py --baseline-rev ae0071ff`, and the tests in `packages/dc_solver_pkg/tests/sparse`
  and `packages/topology_optimizer_pkg/tests/dc/genetic_functions/test_sparse_ptdf_backend.py`.
