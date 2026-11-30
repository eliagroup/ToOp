# ADR-003 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| hard | 40 - 90 person-days | high | low / high | 45 % |

The experiment prototyped all three phases of curative actions on the powsybl path. Phase 1, the AC bruteforce, works
end to end: a node/breaker curative action set (switch, PST tap and generator delta actions and their combinations)
is evaluated as one powsybl operator strategy per pair of contingency and action inside the preventive security
analysis, ranked by ToOp against its own limit, carried in two new optional result tables and used by the AC validator
for metrics and an opt-in acceptance. A second, unreviewed round added spikes for phase 2 (curative states in the jax
DC solver and a projection of switch actions onto DC actions) and phase 3 (checkpoint prefixes as operator strategies),
closed most phase 1 gaps the review found, and found two new problems: three winding transformers had no limits in the
contingency lib on main, and large PST tap moves often do not converge as operator strategies. We keep the grade hard.
Phase 1 on its own is medium at about 14-25 person-days from the branch, but phase 2 needs a projection of
switch-level actions into the DC action space, a preselection or combination search and validation on a real
node/breaker grid and on GPU, none of which the toy-grid spikes settle. The whole ADR therefore stays well above 30
person-days, with a wide range because the round 2 figures are unverified.

Impact on the other reworks is low: only the curative parts of ADR-006 and the action format of ADR-016 touch it. Impact
on the aim of this ADR is high: curative actions are a new capability that no other rework delivers, and phase 1 already
works end to end in AC.

## Learnings and caveats

- We should plan phase 1 as its own deliverable (medium, about 14-25 person-days from the branch) and treat phases 2
  and 3 as separate items with their own decisions. The ADR only says that phase 2 "might" be needed and leaves phase 3
  for "a later implementation".
- The ADR's open integration question is answered: operator strategies in the same security analysis work through
  pypowsybl 1.16.1, and no logic on the java side of powsybl is needed. An operator strategy costs about as much as one
  more contingency and about 3-4x less than a naive re-run per state. ToOp has to rank the curative states itself,
  because the four condition types of pypowsybl judge against the network limits and not against the limit ToOp
  optimizes for, so `on_violation` is only a pre-filter.
- The increased-violations threshold gates that pre-filter. With the pypowsybl default flow threshold only 2 of 40
  overloaded contingencies on case1354 were evaluated, and the violation table path even counted one state as secured
  that is not. The branch therefore changes the default security analysis parameters of
  `run_contingency_analysis_powsybl` and warns about such parameters. This is a behaviour change outside the feature.
- The cost scales with the number of curative states, on every validated topology including the worst-k contingencies
  stage. On case1354, 400 curative states add 4.4x the preventive N-1 loadflow time on the violation table path and
  8.6x on the monitored element path (re-measured at low load, threadCount 1). The ADR's "10 actions for 10 CO/CBs" is
  100 states, roughly 1-2 s per validated topology at this grid size. A switch strategy costs 1.3-1.45x a redispatch
  strategy, and a synthetic grid with 2000 extra switches doubled the cost of every strategy. A real node/breaker TSO
  grid with thousands of switches was never measured.
- Ordering with ADR-007: the violation table path should be the default for curative evaluation. It is about 3x cheaper
  per curative state and about 1000x smaller in output (0.1 MB against 113 MB for 400 states). The opt-in re-run
  fallback for non-converged states exists only on the monitored element path, so it has to be ported first.
- Ordering with ADR-001, ADR-006 and ADR-016: the curative action set is a stand-alone pydantic json file in the grid
  folder, and the importer stub only validates and writes that contract. The operator input format should come out of
  the CRAC and remedial action work, otherwise the persisted format has to be migrated. The frontmatter
  `depends_on: []` understates this.
- The ADR text needs corrections. "Works only on node/breaker grids" is too strict: PST tap and generator delta
  actions work on any powsybl grid and switch actions ran on a bus/breaker grid with breakers; the real restriction is
  powsybl only, pandapower grids are refused. The ADR also does not define what a generator delta means, when an
  action "secures" a contingency, or what an "electric effect" of a checkpoint is. The branch proposes the first two in
  the ADR text; the third is open.
- Generator deltas are ambiguous under ToOp's default slack distribution (proportional to generation P). Operator
  strategies and re-runs from scratch differ by up to 37.5 A per state on case1354, and they agree when the slack is
  distributed by P max. We have to decide the semantics before operators author redispatch actions.
- Three winding transformers had no prepared limits in either contingency lib path, so on main the preventive metrics
  also ignore their overload. The fix on the branch changes preventive results on every grid with monitored three
  winding transformers, and the full contingency analysis and AC validator suites were not run after it. We should land
  it as a separate fix ahead of phase 1, with its own regression check, including the artificial N-1 limits of the
  importer.
- Large PST tap moves often do not converge as operator strategies, because openloadflow warm-starts them from the
  contingency state. On case30 with two PSTs only 2-6 % of the moves of more than 8 taps converged, against 67-74 % as
  re-runs from DC values; on case1354 with inserted PSTs every move converged. The gap depends on the grid and has to
  be measured on a real one. The fallback costs one full AC loadflow per failed state (about 20x per state on case30),
  so it needs a budget, and the warm start is a question for openloadflow upstream.
- More pypowsybl gaps: operator strategy results carry no three winding transformer rows and no connectivity result,
  so ToOp reads the transformers from the violations and checks lost load and generation topologically on a network
  variant per contingency with switch openings, at an unknown cost on large grids. `ViolationType` and
  `OperatorStrategyResult` are only importable from the private `pypowsybl._pypowsybl`. Multi-stage operator strategies
  are flattened by openloadflow, and the branch threshold condition of the json route is judged on the state of the
  previous strategy, so neither a sequential checkpoint evaluation nor a condition on ToOp's own limit is available.
- Phase 2 does not need the rejected "ToOp actions" option as the input format, but it does need it as an internal DC
  representation. The prototype projects switch actions onto disconnections and stored station splits by matching the
  electrical buses of the touched voltage levels. It mapped 150 of 150 stored splits back on two test grids, but 43 %
  of the single switch toggles of the complex test grid have no DC representation, mostly because the disconnectable
  set is restricted, injections are disconnected or the buses are no stored split. This couples phase 2 to ADR-004
  (station layout as asset topology), ADR-016 (extendable action sets) and ADR-013 (the PST tap path of the solver).
  The powsybl DC route of ADR-014 runs the same operator strategies but saved less than 2x per state.
- The DC ranking is usable only as a preselection. On the test grids it agrees well with AC (Spearman 0.99 for splits
  and disconnections, a median of 0.90 for PST taps with the re-run fallback), but the best DC action makes AC worse in
  single contingencies, because DC ranks in MW and ignores the reactive current of large tap moves. A preselection
  should hand several actions per contingency to AC (a top 5 on case30). All DC throughput figures (about 22,000 states
  per second on the 7-node grid, about 360,000 for PST taps on case30) are CPU-only on toy grids, as the machine has no
  GPU.
- Phase 3 multiplies the work: a contingency whose primary action has c checkpoints and s candidate secondary actions
  needs c x (1 + s) more strategies, and evaluating only the primary actions already doubled the curative cost on
  case1354. One strategy per checkpoint prefix is enough for steady-state limits (applying the stages in sequence
  changed currents by at most 2.35 A). The one-level contract with unique elements per combination can not express a
  PST moved in steps, so phase 3 changes the persisted format.
- The contract changes are additive but need coordination. `ACGAParameters` gains `curative_acceptance`,
  `curative_condition`, `curative_roles` and `curative_rerun_non_converged`, `RejectionCriterion` and `OtherMetric` gain
  literals, and `PREPROCESSING_PATHS` gains the curative action set file. Strictly validating consumers have to upgrade
  before producers emit the new values. The new result tables are optional parquet files, so stored results load
  without migration. The `.c4` model is partly updated (storage, AC validator, relations, parameters) but
  `02-messaging.c4` and the docs pages of the contingency analysis and the AC validator are not, and nothing was
  rendered.
- Open product decisions, which need the owner or TSO input before phase 1 is done: the GA fitness is unchanged and
  only the opt-in acceptance uses the post-curative overload; only securing actions change the post-curative metric, so
  a partial reduction counts for nothing; it is undecided whether cured contingencies still count for the worst-k
  contingencies; the independence rule of the secondary action (element, bay or substation) and operator-given
  priorities are guesses; generation tripping is rejected as a curative effect.
- The branch touches five packages and has to be split into reviewable PRs. Every new `LoadflowResultsPolars` field
  breaks tests that use `Mock(spec=LoadflowResultsPolars)`, and the operator strategy ids `<contingency>|<action>` can
  collide when ids contain `|`.
- All timings come from a shared machine with load averages between 3 and 86 on 16 cores and no GPU. Only figures taken
  in the same run should be compared.

## Experiment state

The branch `experiment/adr-003-curative-actions` is local only and not pushed. It lives in the worktree
`/home/gk5557/Projects/ToOp/.claude/worktrees/adr-003`, is based on `9c21534d` and adds about 8200 lines over 49 files;
the implementer's notes are in `docs/experiments/adr-003/NOTES.md` there. Round 1 ends at `8c591f93` (38 commits) and
covers phase 1: the contract, both contingency lib paths, the ranking and roles, the result tables, the runner and the
AC validator metrics and acceptance. Round 2 adds 21 commits up to `6e552393` (2026-11-27) and 22 commits up to
`44872d4d` (2026-11-30): the phase 3 checkpoint spike, the phase 2 DC spikes and the switch action projection
prototype, the three winding transformer fix, voltage, lost load and lost generation in "secures", the end-to-end
runner test, the importer stub, the strategy cap, the PST convergence fallback, glossary terms, `.c4` entries and an
ADR section. The last commit, marked `wip:`, only extends `probe_curative_translation.py` with an AC evaluation of the
stored splits on the complex grid and records no results. Still missing are the operator input format, the fallback on
the violation table path, checkpoint results in `LoadflowResultsPolars`, the pandas conversion, the product decisions
above, and any measurement on a real node/breaker grid or a GPU. The notes are partly inconsistent: their remaining
work still lists the validator wiring of the fallback that a later commit did.

The grade comes from the round 1 review by a Fable reviewer on 2026-11-27, which verified the tests and the main
measurements on `8c591f93`. Round 2 was never reviewed. We folded it in on 2026-11-30 from the commits, the diffs and
the notes, without running tests or benchmarks. Its claims are therefore unverified, which is why we lowered the floor
of the effort range only moderately, kept the ceiling and kept the risk high.

The key measurements can be reproduced from the worktree root with `JAX_PLATFORMS=cpu OMP_NUM_THREADS=2
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2 nice -n 15 uv run python
docs/experiments/adr-003/<script>`:

- `benchmark_curative.py --contingencies 40 --actions 10 --threads 2 --violation-table --compare-paths` for the cost per
  curative state and the agreement of both paths, and `--threads 1` without `--skip-rerun` for the naive re-run.
- `benchmark_validator.py` for the per-topology overhead in the AC validator.
- `benchmark_switch_cost.py --operated 10 --fillers 2000 --contingencies 20 --threads 2` for the switch action cost.
- `benchmark_checkpoints.py --grid case1354 --threads 2` and `probe_multistage.py --grid pst --threads 2` for phase 3.
- `benchmark_dc_curative.py --threads 2`, `benchmark_dc_curative_pst.py --threads 2 [--rerun-non-converged]` and
  `probe_curative_translation.py --grid complex` (with `TMPDIR` set to a scratch folder) for phase 2.
