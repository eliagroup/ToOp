# ADR-004 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered |
| --- | --- | --- | --- | --- |
| medium | 25 - 45 person-days | medium | low / low | 30 % |

We prototyped the node-breaker asset topology classification in Java on powsybl-core 7.4.3 (about 620 code lines). It
writes the `MasterAssetTopology` JSON, and Python validates it with the existing pydantic model. Next to it we built
a lean Python port without pandas, networkx and pandera (about 370 lines). Both match production on 7 synthetic and
fixture grids. Java also matches on the ENTSO-E SmallGrid conformity grid and on 90 voltage levels of a 6,470-bus RTE
node-breaker grid. Run through the CGMES import and the DC preprocessing, both give the same runtime bus groups,
relevant node mask and action set as production. The experiment also shows that the ADR's performance premise is
wrong. The graph walk is only 1-2 % of the cost, and the rest is table plumbing per voltage level. The lean Python port
is 80-130x faster without any Java. We grade on technical difficulty only and do not count the acceptance of the API
by the powsybl maintainers as a risk. On that basis the ADR is medium: the algorithm is proven, there is one production
call site, the DC hot path is untouched and no persisted format changes, only file contents. The effort of 25 - 45
person-days includes 12 - 20 person-days of Java and pypowsybl binding work that we would contribute to powsybl, and
it sits at the upper end of medium. The risk is medium because the rework deliberately changes master data and action
sets on CGMES grids with internal connections or load-break switches, and nobody has measured yet how much that
changes on real TSO exports.

Impact on the other reworks is low: ADR-005 becomes less urgent once the asset topology is fast, and the move would
invalidate the switch index that ADR-016 builds on. Impact on the aim of this ADR is low: the speed-up is real (minutes
per import on large grids), but it comes from leaving pandas, networkx and pandera, which the lean Python port delivers
for 8 - 13 person-days without powsybl, and the adoption gain is partial because a ToOp mapping layer stays.

## Learnings and caveats

- **The performance goal does not need Java.** Production spends about 160-220 ms per relevant voltage level, almost
  all of it on turning pypowsybl tables into validated graph data (pandas, networkx, pandera). Turning pandera
  validation off alone saves 36-50 %. On complex_grid the lean port cuts the asset topology share of the import from
  55-69 % to about 2 %. The ADR text should say this, and the cheap route A (lean port in grid_helpers, implementer
  estimate 8-13 person-days, easy to medium) can go first, independent of the upstream question.
- **The 67 % import share is specific to complex_grid**, where the AC N-1 analysis is tiny. The robust number is the
  absolute cost: a grid with several thousand relevant voltage levels spends minutes per import on asset topology (over
  20 minutes for 6,470). This feeds ADR-005, which becomes less urgent for this stage once route A or the Java route
  lands. Action enumeration was not covered.
- **A generic upstream API keeps a ToOp layer.** A powsybl API should not carry ToOp's `_FROM`/`_TO` lookup ids, bus
  group ids like `VL_a`, bay ids, coupler naming or `MasterAssetTopology` schema. A good upstream API is generic (bays
  or cells), so a ToOp mapping layer and part of the rules stay in Python anyway. The benefit of moving it into powsybl
  is therefore partial.
- **powsybl already has the generic part.** The single-line-diagram `ImplicitCellDetector` reproduces ToOp's bays and
  busbar couplers on all test grids, and on CGMES_Full it agrees with the ports, not with production. The smallest
  upstream change is option (d): expose these cells as data in pypowsybl and keep the ToOp rules on top. The class is
  internal to the layout code, though. Its bays contain ToOp's bays rather than equal them, empty-bay remnants show up
  as INTERN cells, and its rules may change for drawing reasons. Whether it is stable enough as a data contract is
  unproven.
- **Exposure options without upstream approval are costly.** We can build our own pypowsybl native wheel in CI (option
  b, at least 8-12 person-days plus upkeep), which becomes cheap only if ADR-014 builds one anyway. Or we can run a JVM
  sidecar, which needs Java in the docker images and an XIIDM round trip. Loading the 21 MB 6,470-bus grid alone took
  5.3 s. Nothing was built against pypowsybl, so all exposure estimates are unverified.
- **Fix latency moves upstream.** Once the classifier lives in powsybl, a classification fix waits for a pypowsybl
  release (about quarterly). The experiment found four production bugs in exactly this code, so this cost is real:
  - Busbars or assets that hang on internal connections are misclassified. On CGMES_Full, production finds 0 couplers
    where the ports and the SLD cells find 5.
  - A bay with a load-break switch makes production drop the whole station.
  - The "prefer an open breaker" branch in `get_breaker` is dead code.
  - The breaker that names a series-breaker coupler is picked by CPython set order.
- **The rework changes behaviour, so parity cannot be the acceptance criterion.** Master data and action sets change for
  CGMES grids with internal connections or load-break switches. The size of the change on real TSO exports is unknown:
  the internal-connection bug only shows in multi-busbar stations, and the single-busbar SmallGrid and MiniGrid
  conformity data show no difference. We need real 50Hertz or Elia CGMES data before we commit to a rollout plan. Parity
  on 1.5-breaker, ring-busbar and Nordic layouts and tie-breaking in meshed bays (Java walks breadth-first, Python uses
  weighted Dijkstra) are also untested.
- **Pin the coupler naming first, as its own change.** Coupler ids and their order within a bus group feed
  `StoredActionSet.coupler_open` and the planned ADR-016 and ADR-006 references. Pinning a real rule renames one coupler
  that `test_create_complex_grid_battery_hvdc_svc_3w_trafo_asset_topo` asserts today, so the owner has to decide it.
  The bus group order must also follow `get_relevant_voltage_levels`. Note that the experiment's compare.py sorts
  couplers before diffing, so coupler order parity is not asserted yet.
- **No persisted format changes, only contents.** `asset_topology_master_data.json` and `action_set.json` keep their
  schema. Stored artefacts have to be regenerated through re-imports with a release note, not migrated.
- **Integration is narrow.** There is one production call site (the CGMES branch of
  `preprocessing.get_master_asset_topology_artifact`). The dc_solver and the exporter only call
  `materialize_runtime_bus_groups_from_network_state` on master data (2 ms per bus group on Java output), which stays in
  Python. The DC hot path is untouched.
- **The ADR overstates the pandapower cost.** The pandapower import uses its own extraction (`station_extraction.py`)
  and never calls `network_graph`, so nothing breaks for pandapower. We only lose the idea of one shared rule set, and
  ADR-008 may drop pandapower anyway.
- **Keep the bus-breaker path in Python.** ADR-008 replaces the UCTE importer with a bus/breaker import, which still
  needs `get_bus_breaker_master_asset_topology` or an equivalent. It is simple table logic.
- **The Java prototype has gaps a real implementation must close:**
  - A second busbar on the same contracted node is dropped.
  - The walk is breadth-first instead of weighted.
  - `Main` iterates in network order instead of the caller's voltage-level order.
  - Out-of-service busbars are ignored in the coupler side selection.
  - Data-quality logs are missing, and it is not yet decided which data errors drop a station.
  - The region and name defaults differ: region `None` instead of an empty string when a substation has no country.
  The lean port additionally falls back to the voltage-level id where production keeps an empty bus group name (90
  diffs on the RTE grid).
- **Test churn is large.** About 9,500 test lines cover `network_graph`, `powsybl_station_to_graph` and related
  modules. They have to be ported to JUnit (route B) or replaced by rule tests on the lean port (route A).
- **Hardware and toolchain.** The machine had no GPU, but this stage is CPU-only, so that does not matter here. GraalVM
  Java 25, Maven and powsybl-core 7.4.3 plus SLD 5.6.0 are cached locally, and the worktree uses pypowsybl 1.16.1. All
  timings ran on a shared machine (load 18-64, nice 15, 2 threads), so only the ratios are robust.

## Experiment state

The branch `experiment/adr-004-asset-topology-in-powsybl` is local only and not pushed. It lives in the worktree
`.claude/worktrees/adr-004`, with head `71e22ec5`. The code is in `experiments/java-asset-topology/` and covers:

- the Java classifier with 5 JUnit tests;
- the Python bridge over a subprocess;
- the lean Python port;
- the parity, end-to-end and SLD tests (40 pytest cases).

The notes and the benchmark scripts are in `docs/experiments/adr-004/`. No production code changed. Still missing:

- any pypowsybl exposure and the upstream design discussion;
- the remaining rules and metadata defaults;
- validation on real TSO grids;
- importer integration and removal of the Python implementation;
- the bus-breaker decision;
- the rollout of the behaviour changes;
- docs, glossary and `.c4`.

The assessment rests on one independent review of round 1 by Opus on 2026-11-30. It re-ran the experiment tests and
added its own parity runs on the SmallGrid and MiniGrid conformity data and on the RTE grid. There is no round-2 work
for ADR-004: the branch has no commits after the round-1 head, so we had nothing unreviewed to fold in. We finalised
the assessment on 2026-11-30 without running tests. The review graded hard with medium risk at 25 - 45 person-days,
mainly because the ADR needs the powsybl maintainers to accept a new API. When we regraded all ADRs on technical
difficulty only, we graded medium and kept the review's risk, effort range and scope. The review's requests stay open:
three-way parity on a real TSO grid, porting the missing rules, and the API design with the powsybl maintainers.

To reproduce, run these in the worktree (each with `nice -n 15` and 2 threads):

- `uv run pytest experiments/java-asset-topology/tests -q` and `mvn -o -q test` in `experiments/java-asset-topology`
  for parity and JUnit;
- `uv run python docs/experiments/adr-004/bench_import_share.py basic_node_breaker complex_grid`, with
  `ADR004_BACKEND=lean` for the lean port, for the import share;
- `uv run python docs/experiments/adr-004/bench_java_vs_python.py complex_substation_layout ring100 ring300` for the
  speed of the three implementations.

The reviewer's conformity and RTE grid parity scripts were left in a temporary session folder and may be gone.
