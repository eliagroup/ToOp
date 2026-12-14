# ADR-012 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| easy | 13 - 25 person-days | low | low / medium | 75 % |

We carried the voltage angle across each opened busbar coupler and each disconnected branch as an extra PTDF row, so
that BSDF, LODF, MODF and all N-1 case types update it without changes to their code, and fed it into new DC metrics
(`max_va_diff_n_0/n_1`, `critical_va_diff_count_n_0/n_1`, `va_diff_penalty`), the static information and both the
Map-Elites and the bruteforce optimizer. The angles are exact against two independent DC references, the flows stay
bit-identical with the angle rows switched on, and the feature is opt-in. DC tracks AC well on the transmission-like
example grids, but it underestimates the AC angle by roughly 10 - 15 % there and by 30 - 60 % on the MV grid
Oberrhein, so the DC limit needs a margin that nobody has calibrated on real grids yet. On the relative scale of the
[overview](../experiment-overview.md) the ADR is easy: the angles are exact, the flows unchanged, the change only adds
to one persisted format and one message contract across three packages (dc_solver_pkg, interfaces_pkg,
topology_optimizer_pkg), and nothing changes in the hot path while the flag is off. The risk is low because the feature
is opt-in; what stays open is the calibration against AC, the product decision on what the DC check replaces, and the
GPU cost, which we could not measure.

Impact on the other reworks is low: nothing waits for it; ADR-013 only has to follow it or go together with it. Impact
on the aim of this ADR is medium: the DC stage can reject topologies with large angles before AC and the angles are
exact against DC references, but DC underestimates the AC angle by 10 - 15 % on transmission grids (30 - 60 % on the MV
grid), so the DC limit needs a calibrated margin.

## Learnings and caveats

- The approach is much less invasive than the ADR feared: extra PTDF rows plus one BSDF entry per split, no change to
  the LODF, MODF, busbar outage or N-1 algorithms, `calc_bsdf` keeps its signature, every new argument has a default
  and no existing test had to change. `compute_va_diff` and `base_mva` are static `SolverConfig` fields, so switching
  the flag recompiles, but the n_splits + n_disconnections angle rows introduce no new dynamic shape.
- The ADR's premise that the AC validator filters on phase angle is only partly true. AC rejection on voltage angle is
  off by default (`ACGAParameters.enable_critical_voltage_rejection = False`); when it is on, it is relative (split
  count <= 1.1 x unsplit count at 20 degrees) and only covers monitored switches. The DC check is absolute and per
  opened element. We need a product decision on which criterion the DC check implements, and the ADR text should say
  so.
- The ADR's assumption that the opened switch carries the highest impact does not hold on powsybl grids: 41 % of the
  AC va_diff rows are reclosing angles across the outaged branch of an N-1 case, with larger peaks (53 against 22
  degrees on case57). Round 1 prototyped the DC reclosing angle (r about 0.98 against powsybl); the unreviewed round 2
  removed it from the production path and documents it as deliberately not computed. The owner has to confirm that
  scope cut; bringing it back is about 1 - 1.5 person-days.
- DC systematically underestimates AC: DC/AC slope 0.78 - 0.97 on the transmission-like grids and 0.4 - 0.7 on
  Oberrhein (high R/X). "DC above the limit" is almost never wrong (precision about 1.0), but with the AC limit it
  catches only 33 - 100 % of the AC violations at 10 degrees. AC non-converged cases are excluded from every comparison
  (297 of 1539 N-1 cases on case57 in the notes), so the figures are biased towards mild topologies.
- Round 2 (unverified) derives the DC limit in one place, `dc_va_diff_limit_from_ac`, as 0.8 x the AC
  `critical_va_diff_degree`, applied by a `StartOptimizationCommand` validator. The factor 0.8 is a placeholder from the
  example grids and would not be enough on an Oberrhein-like grid. Calibrating it needs real 50Hertz/Elia grids and AC
  runs, including the non-converged cases, and is the largest single uncertainty of the rework.
- The optimizer reacts to the penalty, but the payoff is not shown on a grid with real overloads. Round 2 (unverified)
  reran case57 with three seeds at a limit of 8 degrees: the median DC `max_va_diff_n_1` of the pushed topologies drops
  from 39 - 61 to 7.7 - 8.0 degrees, the largest AC va_diff of the three best pushed topologies drops from 21 - 60 to
  7.6 - 9.1 degrees, and the best DC overload energy rises from 19.1 - 25.1 to 60.8 - 62.1 against 68.7 unsplit. No
  branch exceeds 100 % loading in AC in any of these runs, not even unsplit, so the overload side is measured against
  artificial limits only. On Oberrhein the angles stay below 2.5 degrees and the penalty changes nothing. Weight and
  limit need tuning on a real grid before the penalty helps rather than hurts.
- Stored data: the static information HDF5 gains the attributes `compute_va_diff` and `base_mva` and the dataset
  `va_diff_limit`. Files preprocessed before the change load with `base_mva=None` and raise when angles are requested,
  so existing preprocessed folders must be re-preprocessed. pandapower grids use `sn_mva` (1.0 on the Oberrhein
  fixture), so a silent default of 100 MVA would be wrong by a factor of 100.
- Contracts: two optional fields in `BatchedMEParameters`, one new `OtherMetric` literal and, from round 2, a
  cross-parameter rule in `StartOptimizationCommand`; all additive, but the `.c4` model must show them. The DC metrics
  reuse the AC metric names `max_va_diff_n_0/n_1` and `critical_va_diff_count_n_0/n_1` with different semantics, and
  both arrive in `Topology.metrics.extra_scores`; we must rename or document them before release, which neither round
  did.
- AC-side gaps: a branch disconnected as a topological measure (`in_service=False`) never appears in the AC va_diff
  results, so AC cannot check what the DC penalty checks. In limit-violation mode (ADR-007) the AC va_diff metrics are
  missing and the acceptance check skips the voltage checks, so there is no angle check at all. The two AC engines
  differ: powsybl reports raw bus angle differences, pandapower subtracts PST shifts when one side of the switch is
  dead.
- PSTs: coupler angles with static non-zero taps are exact (reviewer probe). Round 2 (unverified) adds tests for
  runtime taps (`nodal_inj_start_options`) against an exact reference and against pandapower `rundcpp`, and documents
  the row of a disconnected PST as the bus angle difference minus its own shift, which is the synchrocheck angle and
  matches pandapower but differs from powsybl by that shift. That semantics choice needs confirmation.
- Edge cases: a busbar outage that de-energises one side of an opened coupler still yields a DC angle, while AC has
  none; this is not masked yet. Round 2 (unverified) adds tests for multi-outages, injection outages, busbar-outage
  penalty mode and `n_sub_relevant == 0`. Failed topologies produce garbage angles, which the success flag masks like
  the flows, so they do not leak into the fitness.
- Ordering with other ADRs: do ADR-012 before ADR-013 or plan them together, because the angle rows ride on dense
  rank-1 PTDF updates and a sparse formulation would need its own solves for them. ADR-014 would deliver bus angles
  directly and could replace the mechanism if its contract exposes them. ADR-007 makes the DC check the only angle
  check, which raises the value of ADR-012. ADR-015 removes the duplicated optimizer wiring. Per-element angle limits
  belong in ADR-001; the branch uses one global limit. ADR-003 and ADR-010 need nothing extra (PTDF rows, timestep
  axis). Nothing here waits on another ADR.
- Hardware: every measurement is CPU-only, the largest grid has 316 buses and 411 branches, and the machine had no
  GPU. Temporary memory grows by 4.5 % on case57, 0.6 % on case300 and 11.6 % on Oberrhein at batch 64 (reviewer at
  the round-1 head; the notes' 2.4 % for case57 is stale), and the Oberrhein growth is unexplained. An earlier scatter
  doubled the batched PTDF memory until it was rewritten as a select, so XLA fusion decides the cost and it has to be
  re-measured on GPU at production grid size and `batch_size_bsdf`. CPU timings on the shared machine are noise.
- Upstream: none needed. Two side findings, both unverified and not blocking: pypowsybl `run_dc` returned unchanged
  bus angles after `update_lines(connected1=False, connected2=False)`, and `BranchResultSchema.check_side` fails
  outside the tests, so running the AC contingency analysis by hand needs `PANDERA_VALIDATION_ENABLED=False`.
- Not mergeable as is: the branch carries experiment scripts and pickled `.npy` files under `docs/experiments/adr-012`,
  a stray ruff comment in `bsdf.py` and a `TMPDEBUG` print from round 2 in `test_compute_batch.py`, and `docs/`, the
  glossary and the `.c4` model are not updated. It should go in as 2 - 3 reviewable PRs.

## Experiment state

The branch `experiment/adr-012-phase-angles-in-dc` is local only and not pushed; the worktree is
`/home/gk5557/Projects/ToOp/.claude/worktrees/adr-012`, and the implementer's notes are in
`docs/experiments/adr-012/NOTES.md` there. The round-1 head is `8a0a9695`. Round 2 sits in two unreviewed wip commits,
`afa46fd2` (interrupted by the usage limit) and `ada0feac` (interrupted when the session was killed, hooks skipped);
NOTES.md does not describe it.

Implemented: the angle rows for splits and disconnections in N-0 and all N-1 case types, the DC metrics and penalty,
persistence in the static information, wiring into both optimizers, the memory fix, validation against AC on example
grids, a CPU cost measurement, and the multi-seed optimizer run. Round 2 adds, unverified, the single source for the DC
limit, the PST runtime-tap and edge-case tests, and removes the reclosing-angle prototype. Remaining: calibration on
real grids, the GPU benchmark, the busbar-outage masking, the DC/AC metric naming, the Oberrhein memory, the AC-side
gaps, docs, glossary, `.c4` and ADR text, and the cleanup into PRs.

Assessment: an Opus implementer ran round 1 and a Fable reviewer graded it on 2026-11-27 (medium, 15 - 23
person-days, medium risk, 70 % covered), with targeted tests passing at `8a0a9695`. On 2026-11-30 we folded in the
unreviewed round 2 by reading its diffs and result files, without running tests; because it is unverified, we lowered
the lower end of the effort range by 2 person-days and raised the upper end by 2, and raised the scope to 75 %.

Reproduce from the worktree root with the environment prefix given in NOTES.md (`JAX_PLATFORMS=cpu`,
`PANDERA_VALIDATION_ENABLED=False`, two XLA threads): `docs/experiments/adr-012/validate_va_diff_ac.py` and
`validate_va_diff_contingency_analysis.py` for DC against AC, `benchmark_va_diff.py` for memory and time, and
`optimizer_effect_va_diff.py --grids case57 oberrhein --seeds 0 1 2 --epochs 6` for the optimizer effect; the results
land in `docs/experiments/adr-012/results/`. The targeted tests are `packages/dc_solver_pkg/tests/jax/test_va_diff.py`,
the va_diff tests in `test_compute_batch.py`, and `tests/interfaces/messages/test_commands.py` in
topology_optimizer_pkg.
