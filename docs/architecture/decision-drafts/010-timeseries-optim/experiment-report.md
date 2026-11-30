# ADR-010 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| hard | 50 - 100 person-days | high | low / high | 20 % |

We tried both experiments the ADR asks for. The representation experiment compared low-rank updates against PTDF
copies on CPU (oberrhein, case300 and case1354 at T = 24 and T = 96) and built a production-grade DC core on the way:
the structural change of every timestep is a list of timestep outage branches relative to a union base grid, applied as
a low-rank update inside a lax.scan over timesteps that reuses a structure until the outage list changes and reduces
each timestep to metrics inside the loop. It matches an independent DC solve to 1e-10 MW and leaves the single-timestep
hot path unchanged. Low-rank wins on memory, runtime is the same on CPU, and the real memory problem is the N-1 result
stacked over time, not the PTDF. The strategy experiment (core timesteps then walk against all timesteps jointly) was
prepared in an unreviewed second round - an experiment script and a merge into switch-over points - but never run, so
there are no results. The grade is hard because the full ADR is well above 30 person-days, the strategy question and
the GPU runtime are open, and the importer for real per-timestep grids, the largest and least certain block, exists
only as a test without an implementation. The ADR is also ordered behind ADR-009 (and through it ADR-002 and ADR-011),
which constrains the order but adds no difficulty.

Impact on the other reworks is low: no other ADR builds on it. Impact on the aim of this ADR is high: time-series
optimization is a business requirement, and the low-rank core handles structural changes between timesteps with less
memory than PTDF copies at the same CPU runtime; the open strategy question decides how good the results get.

## Learnings and caveats

- The representation decision is low-rank on a union base grid. PTDF copies cost T x PTDF in memory (2.0 GiB for
  case1354 at T = 96, about 25 GiB analytically for a 5k-bus grid) and are not faster on CPU. The ADR's instinct towards
  copies is refuted on memory, and its worry that generating the timestep PTDFs dominates holds only when every
  timestep is recomputed, in which case it applies to copies equally.
- The memory problem is the N-1 result stacked over time: 10.6 GiB XLA temp at T = 24 for case1354 with 16 topologies,
  against 0.86 GiB when each timestep is reduced inside the loop. Every multi-timestep path, including the topology
  looper and bruteforce (ADR-015), must reduce per timestep; run_solver_symmetric still returns the stacked N-1.
- The scan with timestep outages needs 1.83x the XLA temp memory of a constant-structure series (1574 against 858 MiB on
  case1354, B = 16), because the carry holds a second set of per-topology PTDFs and LODFs. We should plan for roughly
  half the batch size per GPU.
- Runtime has to be planned for the worst case: four structures in consecutive blocks cost about 1.4-1.7x a
  constant-structure series on CPU, a distinct structure in every timestep 3.4-4.1x, independent of the representation.
  Going from 2 to 10 outages per timestep adds about 20 percent.
- Hardware: the machine had no GPU, and it was shared at load averages of 13-67, so wall times varied by up to 2x. All
  runtime ratios are CPU-only; whether a sequential scan keeps the GPU busy and whether lax.cond is free there is
  unknown. The lax.cond structure reuse degrades to recomputing every timestep as soon as something vmaps over the
  scoring function, and the pmap path is untested. Memory figures are hardware independent. Round 2 added a
  compile-only mode to the benchmark, but the memory figures for B = 64 and 256 and a ready-to-run GPU command that the
  review asked for were not produced.
- Both strategies need the same solver primitive (metrics per topology and timestep), so the representation decision
  does not wait for the strategy decision. The walk keeps today's GA cost on 2-3 core timesteps. The ADR's joint
  strategy needs a new genotype with a topology per segment and roughly T / T_core times the DC work per iteration
  (reasoning, not measured); it would add 15-25 person-days. The joint scoring on the branch optimizes one topology over
  all timesteps, which is not the ADR's joint strategy.
- The walk is unproven. select_core_timesteps is a peak heuristic that cannot tell structurally different congestions
  apart, and neither the result quality nor the time until the AC stage gets its first strategy has been measured. If
  the walk turns out too weak, part of the joint strategy becomes necessary, which is the main reason for the wide upper
  end of the effort range.
- The ADR's "merging decision" is a small host-side problem. Round 2 (unreviewed) solves it exactly as a Viterbi search
  over the walked candidates with a penalty per switch-over, with the unsplit topology as a candidate valid everywhere.
- The powsybl backend is single-timestep and commands carry one grid folder per timestep, each imported separately. A
  union base grid needs a joint DC preprocessing over all timestep grids and a decision on where the multi-timestep
  static information lives in the folder structure and in StartOptimizationCommand. This changes a persisted format and
  a message contract. Both backends still return an all-False maintenance mask from get_branches_in_maintenance.
- Structural change is modelled only as branch outages. The round-2 importer test (unverified, the merge module it
  imports does not exist) expects a line out of service, a missing injection and a busbar reassignment in a relevant
  substation with closed couplers to be representable, but an opened busbar coupler not, in a relevant and a
  non-relevant substation alike. If that holds, every coupler switching change between timesteps needs a second
  mechanism (a per-timestep bus split or a separate static information). Branch parameter changes such as transformer
  taps and per-timestep N-1 definitions have no representation either. We should profile a real day of day-ahead data
  for how often each change occurs before designing the importer; that data has to come from the data owners.
- ADR-009's experiment found that action indices are timestep-local: independently preprocessed timesteps yield
  different action sets as soon as one switch differs. The DC stage needs one action set for all timesteps and the
  importer must align elements across timesteps. ADR-010 is therefore ordered after ADR-009, which waits for ADR-002
  and ADR-011. Result messages and storage of strategies with validity intervals belong to ADR-009; consumers outside
  this repository (backend, frontend) have to follow that contract.
- The union base grid is not a real operating point, so its unsplit flow and AC-DC mismatch belong to no timestep. A
  round-2 test (unverified) shows that the solver needs no change: with the mismatch measured in the timestep's own
  structure, the low-rank update reproduces the AC N-0 of that timestep exactly, while the base-grid mismatch that the
  backends compute today is off by more than 0.01 MW. The importer must therefore run an AC and a DC reference
  loadflow per timestep grid.
- A maintenance outage that islands the grid makes every topology fail in that timestep. Round 2 rejects such timestep
  outage branches in validate_static_information; this is a guard, not a policy, and the importer still has to handle
  these cases with ADR-009's policy for missing or changed elements.
- Every DynamicInformation with more than one timestep and no busbar outages now takes the scan path with tuple metric
  semantics, so existing multi-timestep inputs change behaviour (the transport metric is summed instead of averaged).
  The single-timestep path is unchanged.
- Known solver gaps under timestep outages: busbar outages raise NotImplementedError, cross-coupler flows come from the
  base structure, multi-outages that contain an out-of-service branch are not handled, PST optimization runs on the
  base grid flows, top_k_overloads and case_indices are reported for the first timestep only, and n0_n1_max_diff,
  overload weights and the busbar-outage baseline are still taken from the first timestep.
- Coupling with other ADRs: voltage-angle differences of ADR-012 must be computed in the timestep structure; the
  outage list also works as rank-k updates of a sparse factorization (ADR-013), whereas copies would multiply the
  dense memory by T; a maintenance schedule known ahead of time fits ADR-005, and a structural change that arrives
  later must at least be detected; an action on a branch in maintenance has no effect in that timestep, so stored
  action sets (ADR-011, ADR-016) must stay valid across timesteps.
- GridFile.coupling (loose, tight, none, marked as not used) already anticipates shared-PTDF timesteps; ADR-010 should
  define it or remove it.
- The HDF5 change is additive (three optional datasets that load as None when absent). The branch does not update
  docs/glossary.md (Timestep still says "not fully implemented"), docs/dc_solver or
  docs/architecture/model/03-storage.c4.
- Fixtures: main has no multi-timestep powsybl fixture with structural changes. The ADR-009 branch has a node-breaker
  one, and round 2 aligned node_breaker_folder_powsybl with that branch's signature so both can merge; ADR-010 should
  reuse it instead of building a second one.
- Benchmark limits: 16 topologies, a synthetic load profile scaled from one snapshot, random outages of N-1-safe
  branches, and a case1354 grid without congestion (mean maximum N-1 loading of 1.8 percent). The timings say nothing
  about optimization quality. The round-2 strategy script creates congestion with artificial N-1 limits instead.
- The ADR text contains no decision yet. It should be rewritten with low-rank on a union base grid and the reduction
  inside the time loop as decisions, the walk as the working assumption, and the strategy comparison, the GPU
  confirmation and non-outage structural changes as open points.

## Experiment state

The branch is experiment/adr-010-timeseries-optim (local only, not pushed) in the worktree
.claude/worktrees/adr-010; the implementer's notes are docs/experiments/adr-010/NOTES.md there and still describe round
1 only. Round 1 implemented the DC core (timestep outage branches, low-rank update with structure reuse, reduction
inside the time loop, time-varying N-0 and N-1 limits, HDF5 persistence and validation), per-timestep metrics in the
optimizer, the maintenance mask through preprocessing, two walk helpers and the representation benchmark. Round 2 is
unreviewed: commits 8bc4cc01 to cf843c2d add the merge into switch-over points, the strategy experiment script, the
islanding guard and the per-timestep mismatch test; the two "wip:" commits on top refine the script and split
preprocess() so that timestep network data can be merged before preprocessing, and add test_timestep_merge.py, which
imports a timestep_merge module that does not exist and therefore fails. What remains is the strategy run, the whole
importer path, the GPU benchmark, the solver gaps, the worker integration, result messages and the docs.

The assessment comes from the round-1 review by Fable on 2026-11-27, which re-ran the new tests and the key
measurements on CPU and checked accuracy against an independent numpy solve. On 2026-11-30 we folded in the unreviewed
round 2 by reading its commits, without running tests or benchmarks; it does not change the grade or the scope, but the
open strategy experiment and the missing importer prototype widen the upper end of the effort range from 85 to 100
person-days.

To reproduce the representation measurements, run from the worktree root with JAX_PLATFORMS=cpu and the thread
settings of NOTES.md: `prepare_grids.py $G case300 oberrhein case1354`, then `bench_timeseries_ptdf.py
$G/case1354/static_information.hdf5 --timesteps 24 --structures 4 --runs 2 --strategies constant scan_const scan
lowrank_t lowrank_s first_s copies_t copies_s` (both scripts in docs/experiments/adr-010; the full command list is in
NOTES.md). The strategy experiment would run as `strategy_experiment.py <static_information.hdf5> --timesteps 24
--batch-size 16 --joint-iterations 30 --seeds 0 1`, but it has never been executed.
