# ADR-008 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| medium | 20 - 38 person-days | low | high / medium | 60 % |

We executed the cleanup list item by item on a local branch, one commit per item, and measured the items that need a
decision first. Round 1 removed ten items (ac loadflow service, jax `topology_looper`, `batching.py`, `config.py`, DC
benchmarks, QDax, PowerFactory import, DACF lists, the importer limit functions, unused metrics, optimizer benchmarks,
the CLI) and moved the optimizer interfaces into the interfaces package; the review found the DC hot path untouched
and the node-breaker example grid importing identically. An unreviewed round 2 then added the test grid package (which
removes the dc_solver -> importer import cycle), the importer-only pandapower drop, a UCTE drop dry run, a prototype of
the functional runner API, and two measurements that settle open points: the skeleton busbar outage retry should stay,
and dropping the border/DSO limit factors changes real optimization results. We keep the grade at medium: the bundle
crosses all six packages and breaks kafka message and stored-file contracts, but no external upstream work is needed
and, with the skeleton retry kept, nothing in the hot path changes. The UCTE drop is blocked on a bus/breaker import
without an ADR; if it has to ship inside this ADR, or if pandapower is dropped completely, treat the ADR as hard. On
the relative scale of the [overview](../experiment-overview.md) the risk is low: the items are removals and moves, the
review found the hot path untouched and the import identical, and the open points (border and DSO limit factors, UCTE)
are decisions rather than technical problems.

Impact on the other reworks is high: its branch overlaps 13 of the 15 other branches, and landing its moves first
(optimizer interfaces, kafka client, test grid package, the end of the import cycle) shrinks what every later rework has
to touch. Impact on the aim of this ADR is medium: maintenance and the ty integration get easier, with no change users
would notice.

## Learnings and caveats

- Where the effort sits: landing the existing branch as about a dozen reviewable PRs (rebases, contract coordination,
  migration note) is the largest block, followed by the UCTE drop (5-8 d after the bus/breaker import exists) and the
  production version of the functional runner API with the removal of `RealizedTopology` (2-4 d after a design
  discussion, measured by a prototype). The low end assumes the round-2 timings hold (test grid package 1.5-3 d,
  importer-only pandapower drop 0.5-1 d, where the review expected 4-6 d and 1.5-3 d); the high end allows for the
  review's estimates and for the unreviewed state of round 2. Not included: the bus/breaker import itself, a full
  pandapower drop and the clearance of the internal test grids.
- ADR text error: `get_branches_including_limits_and_dangling_lines` cannot be dropped, because the artificial limits
  build their limit table with it. It moved into `artificial_limits.py` together with `create_current_limits_df`.
- ADR text is ambiguous on pandapower. In the importer it is nearly dead code, and round 2 removed it as a pure
  deletion (4379 lines); pandapower grids still reach the DC solver through `PandaPowerBackend` and the contingency
  analysis, so the academic path keeps working. A full drop is a separate project (about 20k source and 17k test lines,
  8-15 d plus feature work): pandapower is the only home of SpPS, cascades and relays, switch results, PST-grouped
  va_diff and the only multi-timestep import, so it has to wait for ADR-009/010 and a product decision.
- Skeleton busbar outage: the "to be discussed" item is settled as "keep". Under 1000 split topologies on three test
  grids the retry solves 2.7-19.5 % of the relevant busbar outages and changes the busbar outage penalty of 10-58 % of
  the topologies, so dropping it would change the optimizer objective rather than clean up. The second
  `compute_multi_outage` call costs about 47 % of a CPU batch on the complex grid; making it cheaper is a 1-2 d
  follow-up that touches the hot path and couples with ADR-013. No production grid and no GPU were measured, and the
  measurement is unreviewed.
- Border/DSO limit factors: removing them is a behaviour change, not a cleanup (unreviewed measurement). On the complex
  BE/NL grid three limitless BE/NL tie lines are no longer non-worsening branches and the tie line to CH loses its
  loadflow-based limits; on the UCTE border grid the optimization limits of the border tie lines rise 13 to 19 fold.
  Operators who set the factors get different results, so this needs a release note, and ADR-001 (per-element limits
  in the N-1 definition) is the place to bring the tightening back if it is still wanted. The enum values
  `OperationalLimit.DACF_PERMANENT_N_1` and `LOADFLOW_BASED_N_0/1` remain and belong with ADR-001 as well.
- UCTE drop: blocked on the bus/breaker import, which has no ADR draft. ADR-001 expects `merge_ucte_cgmes` to stay, and
  the UCTE exporter is the only write-back path, so both are out of the estimate. The dry run found 56 in-scope UCTE
  tests, of which only 5 also run on CGMES/XIIDM and about 36 need a bus/breaker XIIDM replacement grid with re-derived
  masks; UCTE branches in dc_solver, grid_helpers and interfaces (id type `ucte`, `UCTERegionType`, `GridModelType`)
  come on top. `UcteImporterParameters` is a member of the preprocess command union, so it is a kafka contract change.
- Several "drop" items are really "move, then drop": `LongRunningKafkaConsumer` (now in grid_helpers, which gains
  confluent-kafka and a kafka container fixture), `StoredLoadflowReference`, `run_solver_symmetric` and the batch
  slicing (still used by the bruteforce optimizer, ADR-015), `AllGridElementsSchema`, and `benchmark_utils.py`, which
  is the notebook pipeline and became `toop_engine_topology_optimizer.pipeline`.
- Contract breaks to announce together: `lf_service` messages gone; `MetricType` loses the underload_energy and
  transport values; `schema_format` accepts only `ContingencyImportSchema`; `white_list_file`, `black_list_file`,
  `border_line_factors` and `dso_trafo_factors` are rejected when set instead of silently ignored; `ImportResult` loses
  `n_white_list*`; module paths move (optimizer messages, pipeline, test grids, runner API), the wire format of the
  moved messages is unchanged. The checked-in `importer_auxiliary_data.json` of the node-breaker test grid still carries
  the removed list fields. A draft migration note is in the notes.
- The PowerFactory CSV was the only CSV format that could select busbar, generator and load contingencies; after its
  removal they need the input N-1 definition JSON.
- Test grid package: it is a seventh workspace package (`toop_engine_test_grids`) with two dependency levels, raw grids
  on top of grid_helpers and preprocessed grids behind an extra that pulls in the importer and the DC solver. The
  runtime import cycle is gone and guarded by a test; a dev-only cycle remains. Everything that says "six packages"
  (AGENTS.md, installation docs, CI, release versioning, c4 model) needs an update. The internal test grids the ADR
  mentions are not in the repository and need clearance by the data owner first.
- Functional runner API: the contingency-lib call shape plus action indices has 15 arguments and needs a settings
  object to pass the ruff limits; callers that loop over topologies want a prepared-grid value that keeps the branch
  limit cache; the two runners disagree on "no action" (pandapower reports switching distance 0, powsybl None).
  `RealizedTopology` cannot go for powsybl alone, because the bus-branch powsybl path produces it too, so its full
  removal is coupled to the UCTE drop and ADR-004.
- Ordering: by our count on 2026-11-30 (without lock files) the branch shares changed files with 13 of the 15 other
  experiment branches, most with ADR-002 (40 files), ADR-011 (37), ADR-001 (36), ADR-015 (24) and ADR-009 (23). We
  should land the pure moves (optimizer interfaces, kafka client, pipeline rename, test grid package) first or right
  after a release, before the feature ADRs, and coordinate `base_storage.py` (it stays in the optimizer because the
  interfaces package has no sqlmodel) with ADR-002.
- Worth landing early: round 2 made the kafka test container name and port configurable
  (`TOOP_TEST_KAFKA_CONTAINER_NAME`, `TOOP_TEST_KAFKA_PORT`), so parallel sessions can run the kafka tests; the DC
  solver's kafka fixtures and its `kafka`/`confluent-kafka` dependencies turned out to be unused.
- The DC solver benchmarks were deleted (with `parse_batch_size_finder.ipynb`) rather than moved as the ADR says, and
  the moved hydra runner `ms_benchmark.py` does not work; we should confirm deletion.
- Pre-existing issues found on the way: the GA `METRICS` table is incomplete, so multi-timestep runs raise a `KeyError`
  for `cumulative_overload_*`, `top_k_*` and the busbar outage metrics; both checked-in `static_information.hdf5`
  files no longer load (missing `non_worsening_mask`); an importer kafka test writes `initial_loadflow_test/` into the
  repository root; the 300 s per-test timeout is too tight for the slowest GA test on a loaded machine.
- The round-2 wip commit also contains a regenerated `data/complex_grid/grid.xiidm` (new case date and slightly
  different bus voltages and angles). It looks like a side effect of a run that writes into the checked-in data; it has
  to be dropped before landing and the writer found.
- Hardware: the machine had no GPU and was shared (load 15-76 on 16 cores); all timings are noisy CPU wall-clock
  values. The skeleton retry cost and any optimization of it need a GPU run and a production grid.

## Experiment state

The branch `experiment/adr-008-cleanup-2026` (local only, not pushed) lives in the worktree
`.claude/worktrees/adr-008` on top of `9c21534d`; the implementer's notes and measurement scripts are in
`docs/experiments/adr-008/` there. Implemented: the ten round-1 items (up to `0e75ff51`), and in round 2 the c4, docs,
CI and AGENTS.md fixes the review asked for, the test grid package, the importer-only pandapower drop, the configurable
kafka test fixture, the removal of the dead DC solver kafka fixtures and a powsybl-only prototype of the functional
runner API with the switching distance in place of `RealizedTopology` in the optimizer. Measured only: the UCTE dry run
(reverted), the skeleton busbar outage retry and the border/DSO limit factor change. Remaining: the UCTE drop, a
decision on the full pandapower drop, the production runner API for both runners and the removal of
`RealizedTopology`, making the skeleton retry cheaper, the internal test grids, the leftover limit enum values, small
follow-ups (benchmark leftovers, `main()` rename, GA `METRICS` table, code tour key, DC solver kafka dependencies) and
the docs, glossary, c4 and changelog updates.

All 16 commits after `0e75ff51` are unreviewed, including the wip commit `8e1b4960`. Their test claims are unverified:
full dc_solver suite 542 passed, 0 failed; full optimizer suite with kafka 291 passed and one timeout that passes when
run alone; importer 173 passed; grid_helpers, contingency and interfaces 1159 passed; strict docs build green. The
worktree run after the runner prototype commit was not recorded, and the notes still say the branch has no wip commit.

Assessment: an Opus implementer ran round 1, and a Fable reviewer graded it on 2026-11-27 (medium, 22-36 person-days,
medium risk, 45 %). On 2026-11-30 we (Opus) folded in the unreviewed round 2 from the git history and the notes,
without running tests. To reproduce the key measurements, with `JAX_PLATFORMS=cpu` and two threads as in the notes: the
skeleton retry with `build_node_breaker_grid.py <dir>` and then `bb_retry_share.py --topologies 1000 --batch 50
--repeats 3 <dir>/<grid>/static_information.hdf5`; the limit factor change with `border_limits_effect.py <dir>
[--factors] [--ucte]`, once on a `git archive 9c21534d` snapshot on `PYTHONPATH` and once on the branch, then
`--compare`; the pandapower footprint with `pp_footprint.sh` and `pp_features.sh`.
