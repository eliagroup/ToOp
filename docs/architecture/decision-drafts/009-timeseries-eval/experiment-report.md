# ADR-009 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| medium | 25 - 45 person-days | medium | medium / high | 55 % |

We prototyped the AC time-series evaluation of a strategy in the two modes walk and full, with an element policy for
missing and changed elements, metric aggregation over timesteps, sparse strategies with an explicit `Topology.timestep`
and a new `StrategyEvaluationResult`. The reviewed round 1 showed that the questions the ADR calls difficult have
working answers: the core timestep's action set is applied to every timestep grid, and a check on each grid detects
missing elements and changed station assignments before any N-1 analysis. The unreviewed round 2 fixed the walk bug,
covered bus-breaker grids, added absent and new asset options, wired the evaluation into the AC worker on kafka and
wrote the docs. On the relative scale of the [overview](../experiment-overview.md) the ADR is medium: the estimate of
25 - 45 person-days sits in the medium band, the change is additive and stays out of the DC hot path, and the open
scale question needs a measurement rather than a new idea. The ADR also cannot ship before ADR-002 (job type for the
human trigger) and before its topology representation is reconciled with ADR-011, which constrains the order but adds
no difficulty. The risk is medium because the scale question stayed inconclusive: the round-2 numbers on a 6,470-bus
grid, taken under load, point to memory as the binding constraint, and nobody has reviewed round 2 yet.

Impact on the other reworks is medium: ADR-010 builds on its strategy concept and on aligning elements across timesteps.
Impact on the aim of this ADR is high: it delivers the time-series evaluation the business requires, and the questions
the ADR calls difficult have working answers.

## Learnings and caveats

- **Action indices are timestep-local.** When each timestep is preprocessed on its own, the action sets diverge as soon
  as one switching state differs (with another starting selector, 2 of 10 actions keep their index and the topology's
  own action is absent even by content). The evaluation must apply the core timestep's action set to every timestep
  grid. Non-core timesteps then need only the import (grid file, N-1 definition, loadflow parameters), which round 2
  exposes as `PreprocessParameters.import_only`. ADR-010 needs the same single action set for the DC stage.
- **The ADR's worst case is real, but narrower than written.** Replaying only the switch diff of the core timestep
  silently realizes another station assignment when the starting selector differs. Replaying the full state of all
  couplers and selectors of every touched bus group realizes the core assignment; bay breakers must not be carried,
  because they would close a breaker that is open for maintenance. The action indices encode exactly this today. The
  storage row model is already per timestep, so the rework sits in the messages, the AC worker (one grid file), the
  runners (timestep was hard-coded to 0) and the consumers, not in the database.
- **Ordering with ADR-011.** Its current proposal (diff against the starting bus groups, a canonical form that drops
  no-op rows, one exporter per timestep) loses what a replay on another timestep needs. We have to settle the
  representation before ADR-011 fixes its hash and message format, otherwise the topology storage is refactored twice.
  With action indices, ADR-009 can ship before ADR-011.
- **Ordering with ADR-002.** The human trigger needs a job type with priority. Round 2 runs the job in the kafka AC
  worker as `EvaluateStrategyCommand`; moving it to ADR-002 replaces the idle-loop dispatch, while the job body and the
  messages stay. Cancellation, a dedicated progress heartbeat (it reuses `OptimizationStatsHeartbeat`), the result
  filter on the command and partial results when a worker dies are missing. Given the memory per process, fanning the
  timesteps of a day out over several AC workers through the queue is the likely production design and should be
  decided together with ADR-002.
- **Scale is the main open risk (round 2, unverified, load average 24-42 on 16 cores).** On the 6,470-bus node-breaker
  grid a loaded timestep takes about 330 MB (the reviewer measured about 290 MB; round 1's extrapolation of 120 MB for
  10,000 buses is refuted), one unfiltered N-1 result with 50 contingencies and 7,426 monitored lines adds 1.3 GB, and
  RSS grows with the OpenLoadFlow thread count without being returned (8.5 GB after the threadCount 4 run). Python
  threads over timesteps scaled at least as well as OpenLoadFlow threads (24.6 s against 32.7 s for 4 timesteps). An
  unrestricted N-1 of that grid extrapolates to about 30 minutes per timestep and topology, so a day of 96 timesteps
  needs the N-1 area and parallel workers, and `max_loaded` is required. Not measured: the result filter, per-process
  runners with `n_processes > 1`, and any number on an idle machine.
- **Element policy.** Missing elements reject a timestep as `not-applicable` without an N-1 analysis, a changed station
  assignment is rejected or evaluated, and (round 2) absent and new assets are rejected or ignored, on node-breaker and
  bus-breaker powsybl grids. The defaults are strict, and real days will hit absent and new assets often. Tolerances,
  switching-distance changes and the meaning of "significantly worse" in walk mode need operator input. Pandapower has
  no realization check (applicability `unchecked`), which is only safe while its chronics change injections; chronics
  hold only active power.
- **N-1 definition across timesteps.** Round 2 decided that each timestep keeps the N-1 definition of its own import.
  powsybl silently drops a contingency whose element the grid lacks (no row, no error); round 2 reports these as
  `uncomputed_contingencies`, but whether such a timestep counts as valid is open. Aggregated metrics therefore sum
  over slightly different contingency sets, and the summed fitness of strategies with different validity windows is
  not comparable.
- **Non-converging timesteps.** Removing a load from the test grid already makes its AC loadflow fail on slack
  distribution, so real days will have such timesteps. Since round 2 they become an `error` rejection of that timestep
  instead of aborting the whole evaluation; round 1 still aborted on a bus-breaker grid with a missing coupler.
- **Contract changes.** `StrategyEvaluationResult` joins `ResultUnion`, `EvaluateStrategyCommand` joins the `Command`
  union, and `Topology.timestep` and `PreprocessParameters.import_only` are new optional fields. All are additive, but
  consumers and workers built against the old unions fail to parse the new types, so they must be upgraded before the
  backend sends the command. No stored data needs a migration and dense strategy hashes are unchanged. Round 2 adds a
  second storage layout (one loadflow object per timestep, `store_per_timestep`) next to the one object per strategy
  that `BaseDBTopology.stored_loadflow_reference` documents; we have to pick one or let consumers read both. The
  consumer work in the backend and frontend lies outside this repository and is not estimated.
- **Coupling with other ADRs.** ADR-010 reuses the aggregation over timesteps, the walk, the timestep-labelled runners
  and the fixtures, and has to turn the still single-topology strategies of the AC and DC optimizers into real
  strategies. ADR-007 and ADR-016 overlap with how action sets and per-timestep loadflows are stored.
- **Test data.** There is no multi-timestep powsybl grid on `main` and no real day of a grid with changing switching
  states anywhere. The branch's synthetic fixtures (5-bus node-breaker, case57 bus-breaker) are the only ones with
  switching and element changes between timesteps, and its copied timestep folders are valid for the AC stage only.
- **Docs.** Round 2 added a docs page, glossary entries and edits to seven `.c4` files; the LikeC4 model was not
  validated (no CLI on the machine) and `11-relations.c4` has no new relations.
- **Hardware.** This ADR needs no GPU (AC only). All timings come from a shared 16-core CPU machine at load average
  19-52 and are upper bounds.
- **Pre-existing bugs found on the way.** Both tests of `compute_n_1_dc` are skipped on `main`, which hid a `NameError`
  in the first session (the branch adds a case14 test); `PandapowerRunner.run_ac_loadflow([0], [])` on case14 raises a
  pandera `SchemaError`.

## Experiment state

Branch `experiment/adr-009-timeseries-eval` (local only, not pushed) in the worktree
`/home/gk5557/Projects/ToOp/.claude/worktrees/adr-009`; the implementer's notes and measurement scripts are in
`docs/experiments/adr-009/` there. Nothing is uncommitted.

Implemented: walk and full evaluation of a strategy with the element policy, metric aggregation over timesteps,
timestep-labelled runners, `Topology.timestep` with backward-compatible hashing, `StrategyEvaluationResult`, a
realization check for node-breaker and bus-breaker powsybl grids, pandapower timesteps from chronics, lazily loaded
runners, and from round 2 the `EvaluateStrategyCommand` in the kafka AC worker with per-timestep progress, per-timestep
storage, import-only timesteps, `uncomputed_contingencies` and a first version of docs, glossary and `.c4` edits.
Remaining: the import orchestration of a day, the ADR-002 job type with cancellation and a dedicated progress heartbeat,
the result consumers, scale on a real day on an idle machine (result filter, per-process runners, a `max_loaded`
default, N-1 area), the operator policy, the ADR-011 representation, reactive power for pandapower chronics, realistic
test data with an end-to-end test on a real kafka broker, and the LikeC4 validation.

Round 1 ends at `b1895f6c` (2026-11-27 16:08 UTC). A Fable reviewer graded it on 2026-11-27 (hard, 25-40
person-days, medium risk, 45 %) and re-ran the targeted tests. Round 2 is the 17 commits `af07cae7`..`88429ced`
(2026-11-27 17:07-18:09 UTC, about 1,750 added lines in 30 files) and is unreviewed; its own runs report 106 targeted
tests passing, with the kafka-backed tests failing at setup on a port held by another agent's broker. We folded round 2
in on 2026-11-30 from the diff and the notes, without running tests: we credit its scope below face value, keep the
grade, widen the effort range at the top and raise the risk for the open scale question.

To reproduce the key measurements, run from the worktree root with `JAX_PLATFORMS=cpu` and 2 threads per library
(`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMBA_NUM_THREADS`), preferably on an idle machine:

```bash
uv run pytest packages/topology_optimizer_pkg/tests/ac/test_timeseries_evaluation.py -p no:randomly
uv run pytest packages/dc_solver_pkg/tests/postprocessing/test_topology_realization_powsybl.py -p no:randomly
uv run pytest packages/topology_optimizer_pkg/tests/ac/test_ac_optimizer_worker.py -k evaluate_strategy -p no:randomly
uv run python docs/experiments/adr-009/compare_action_sets.py <empty folder>
uv run python docs/experiments/adr-009/scale_large_grid.py <case6470rte_node_breaker.xiidm> 50 4
uv run python docs/experiments/adr-009/absent_contingency.py <node-breaker timestep folder>
```
