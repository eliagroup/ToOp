# ADR-005 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered |
| --- | --- | --- | --- | --- |
| medium | 18 - 36 person-days | medium | low / medium | 55 % |

We split the import on the pypowsybl path into an ahead-of-time stage and an operational stage. The ahead-of-time stage
stores the master asset topology, a switching area fingerprint and the DC action enumeration. The operational stage
reuses them once two guards have found the structure unchanged: an id-based check in the importer and digests of what
the enumeration read in the DC preprocessing. Otherwise the run raises `TopologyChangedError` or, if the command asks
for it, falls back to a full run. Round 1 showed that the cut needs no change to the `NetworkData` or
`StaticInformation` models and that the guards fail safe. It also showed that on the small test grids almost all of the
saving is jax compilation, and that ordinary day-to-day changes such as a tap step blocked reuse. The unreviewed round 2
relaxed the guards so that tap steps, limit changes and (in deferred mode) maintenances away from the relevant stations
are reused, made
the stored format several hundred times smaller, and measured that with 200 to 500 relevant stations the enumeration
and the node-breaker master asset topology become real computation of tens of seconds each. The grade stays medium: the
change crosses three packages and adds kafka messages and stored files, but all of it is additive and opt-in, needs no
upstream work and stays out of the hot path. We keep the risk at medium and widen the effort range at the top, because
the payoff in operation depends on how often real D-2/D-1 grid pairs pass the guards, which nobody could measure, and
because the round-2 guard relaxations have not been reviewed.

Impact on the other reworks is low: no other ADR builds on it. Impact on the aim of this ADR is medium: with 200 - 500
relevant stations the reused enumeration and master asset topology save tens of seconds each in the time-critical
window, but nobody measured how often real D-2/D-1 grid pairs pass the guards, and the lean asset topology port of
ADR-004 would shrink part of the saving.

## Learnings and caveats

- **The persistent jax compilation cache is the largest saving on small grids, and it does not need ADR-005.** It needs
  equal shapes, not equal topology. On complex_grid the cache alone takes the full import from 59.3 s to 31.8 s
  (verified in the review). Round 2 reports 93-94 % cache hits across fresh processes on CPU and the operational run at
  40-41 % of a cold one. We should ship the cache first as its own change of about 2-3 days, and ask why `load_grid`
  calls `jax.clear_caches()` on every call. The cache must be warmed on the same hardware, jax version and XLA flags as
  the operational run, so a CPU worker cannot warm it for a GPU worker. Sharing it between worker instances is untested.
- **The ADR's premise holds only for grids with many relevant stations.** On the test grids the warm enumeration takes
  a second or so, and without the cache the operational run keeps 58-98 % of today's time. Round 2 measured, on case1354
  with 200 and 500 relevant stations and 70-80k actions, 21-47 s warm for the bsdf/lodf filter against 2.3-3.7 s for the
  reuse, and about 0.2 s per relevant station for the node-breaker master asset topology (40 s at 200, 83 s at 500).
  These are synthetic grids: the DC side was bus-breaker, the master asset topology node-breaker, and no production-size
  node-breaker grid ran end to end.
- **ADR-004 competes for the importer half of the saving.** The ADR-004 report measures the same asset topology cost
  (160-220 ms per relevant voltage level) and a lean Python port that is 80-130x faster. If that lands first, the
  importer half of ADR-005 saves little and the value is mostly the DC enumeration and its filter. We should decide the
  order of ADR-004 and ADR-005 before planning the importer work.
- **Design ADR-005 and ADR-016 together and settle the ADR-016 format first.** The stored enumeration is an index-based,
  DC-internal action set. Stored by station id and branch ids, it would become an ADR-016 stored action set, the guard
  would become ADR-016's feasibility check, and `ReorderedBackend` would no longer be needed. The ADR-016 report notes
  that ADR-005 can use its switch-state format, but that the existing bus-breaker export bug blocks a clean UCTE round
  trip.
- **Building before ADR-001 means building the guards twice.** The declared dependency is real: the fingerprint and the
  digests compare mask-derived data (relevant buses, outage masks) as a stub. When ADR-001 defines the relevant stations
  and the N-1 definition, the ahead-of-time stage must take the same input and the guards must compare it. The ADR-001
  report adds that generating the N-1 definition from areas needs the slack bus and hence an AC loadflow, so only an
  explicit definition is injection-independent. A check of the structural importer parameters is also still missing.
- **The guard policy decides whether the feature pays off, and the round-2 policy is unreviewed.** The review verified
  that the round-1 guards refused a PST tap step, a generator disconnected anywhere and a line maintenance on any
  monitored or N-1 branch. Round 2 reports a tested reuse matrix: tap steps, a limit change, a generator outside the
  switching area and a line maintenance in the N-1 area outside the control area (deferred mode only) are reused, a
  moved slack and any change at a relevant station are refused. The relaxation rests on the argument that the bridge
  lookup and the bsdf/lodf filter test connectivity, not flows, so both guards now ignore PTDF, PSDF, susceptances and
  injection types. The filter detects a split numerically (thresholds 1e-5 for the BSDF, 1e-11 for the LODF), so a
  marginal action could flip with a tap step. This needs a review and a check on real grid pairs.
- **A moved slack refuses reuse everywhere,** because the importer excludes the slack bus from the relevant stations.
  If the operational grids place the slack through the loadflow, reuse could be rare. The slack should be fixed by
  configuration for the ahead-of-time import to pay off.
- **The ahead-of-time grid must be a forecast with the operational structure**, for example a D-2 file or an early DACF
  version with the same outage plan and unit connections. A grid without injections does not work for UCTE, where
  pypowsybl creates no load element for a node without load, so zero injections are structure. The ADR's idea of one
  enumeration on the fully connected grid without maintenances works only for maintenances away from the relevant
  stations; at relevant stations it is neither built nor priced.
- **The deferred mode is the viable one.** Its guard compares only the station-local views of the relevant stations, by
  id. Round 2 also runs the global filters ahead of time and stores their result, so the operational run repeats them
  only if the global structure changed, at about 15 s extra at 200 stations. The strict mode refuses any line
  maintenance.
- **The "even better" per-station reuse is cheaper than the review assumed, if round 2 holds.** Where the guards refuse,
  9 of 10 stations would be reusable. On the DC side this saves only seconds, because the filter must rerun on the
  whole set anyway; re-enumerating without the filter instead of raising is enough. On the importer side the master
  data is structure only, so round 2 keeps it for state changes at relevant stations when the fallback is on, and only
  construction needs a per-station recomputation, which a diagnostic shows can be merged by id.
- **The stored format must stay compact.** The round-1 verbose JSON was about 9.6 kB per action. Round 2 stores only
  the separation sets and branch actions and realises the stations again operationally: 1.3 MB and 0.02 s to load at
  69-70k actions against 589 MB and 65-96 s for the verbose JSON, plus about 2.4 s to realise. The format has a version
  (3) and refuses other versions; there is no migration.
- **Element order is part of the structure.** The pypowsybl UCTE writer sorts the nodes and the order of paired tie
  lines is not stable, so two files of the same grid give different index orders. `ReorderedBackend` handles a pure
  reordering, including phase shifters, for `PowsyblBackend` only, and the results come out in the ahead-of-time order.
  Round 2 reports that the stored action set and N-1 definition after a reordered UCTE reuse equal a full run and that
  the AC runner gives the same AC N-1 flows for reused actions on complex_grid. The AC optimizer loop, the
  postprocessing and the export were not run end to end. Optionally, we can ask powsybl for a stable element order.
- **The operational `StaticInformation` can differ slightly from a full run.** `filter_inactive_injections` depends on
  injection values. Round 2 filters after the reuse away from the relevant stations, but zero injections at relevant
  stations stay in the solver (the actions are asserted equal).
- **The fallback can make the worst case slower than today.** An importer refusal after the initial loadflow reruns the
  whole import. Without the fallback a refusal reaches the client as a generic `ErrorResult`. Round 2 adds a reuse
  report to the success result, so a fallback is visible, but a distinct result for a refusal is still missing.
- **Contracts and docs:** the change adds `StartAheadOfTimePreprocessingCommand`, `AheadOfTimePreprocessingResult`,
  optional fields on `StartPreprocessingCommand` and `PreprocessingSuccessResult`, a heartbeat stage and the stored
  `ahead_of_time/` files. All are additive. The branch updates the glossary, the importer and DC preprocessing pages and
  the `.c4` model (unreviewed). If ADR-002 moves the importer commands to postgres, the new command moves with them.
- **CI and hardware:** the new DC test module takes about 9 minutes on two CPU workers and needs slimming or a nightly
  job. Every timing is CPU-only on a shared 16-core machine at load average 3-59, so ratios are good to about ±20 % at
  best. On a GPU the split between compilation and computation differs, and nothing was checked on a GPU.
- **The ADR text is thin.** It does not say which grid stands in for the operational one ahead of time, who triggers
  the ahead-of-time run, what refusal rate is acceptable, or whether pandapower must be covered (only pypowsybl is
  split). These decisions drive most of the remaining effort.

## Experiment state

The branch `experiment/adr-005-importing-ahead-of-time` is local only and not pushed. It lives in the worktree
`.claude/worktrees/adr-005` on base `9c21534d`; the round-1 head is `c25eb540` and the current head `9d98c276`. The
notes are in `docs/experiments/adr-005/NOTES.md`. Implemented on the pypowsybl path (CGMES/XIIDM and UCTE):

- the importer split with the switching area fingerprint, which compares only the structure where states do not
  matter;
- the DC enumeration split with strict and deferred digest guards and the stored filter result;
- the compact, versioned JSON + npz storage;
- the worker command and result, the optional fallback, the reuse report and the optional cache warm-up;
- `ReorderedBackend`, inactive-injection filtering after the reuse, and the glossary, docs and `.c4` updates.

Still missing: the structural importer parameter check and the ADR-001 integration, the ADR-016-aligned id-based
format, orchestration outside the worker (who triggers the run, retention, a distinct refused result), a cache shared
between workers and checked on GPU, the per-station recomputation and re-enumeration without raising, the pandapower
path, the fully connected grid variant, end-to-end AC optimizer and export runs, and validation on production-size
grids and real D-2/D-1 pairs.

The 24 commits after `c25eb540` are unreviewed, including two `wip:` commits (`3f11a6be`, `093fbabf`) that a later
session of the same round reviewed itself and kept. The round-2 implementer reports 30 passing DC ahead-of-time tests on
`093fbabf`, 67 on the final DC state and 59 in the importer regression; the kafka/docker tests, the full package suites
and ty were not run. The assessment rests on one independent review of round 1 by Fable on 2026-11-27, which reran the
targeted tests and the split benchmarks. Opus implemented both rounds. We folded in the unreviewed round 2 on 2026-11-30
by reading the commits, the guard and worker code and the notes, without running tests or benchmarks. Compared with the
review, we kept the grade and the risk, raised the scope from 45 % to 55 % for the round-2 code, and raised the upper
effort bound from 34 to 36 person-days to include the pandapower path while keeping the review's budget for the adaptive
variant, since the cheaper round-2 pricing is unreviewed.

To reproduce the key measurements, run these in the worktree, each with `nice -n 15`, `JAX_PLATFORMS=cpu` and two
threads:

- `uv run pytest packages/dc_solver_pkg/tests/preprocessing/test_ahead_of_time.py -n 2` for the guards and the reuse
  matrix (about 9 minutes);
- `uv run python docs/experiments/adr-005/measure_ahead_of_time_split.py [--deferred] [--jax-cache] complex_grid
  basic_node_breaker ucte_example` for the split on the test grids;
- `uv run python docs/experiments/adr-005/measure_enumeration_at_scale.py 50 200 500 [--verbose]` and
  `measure_node_breaker_master_topology.py 50 200 500` for the payoff at scale;
- `uv run python docs/experiments/adr-005/measure_compilation_cache_across_processes.py` for the cache and
  `measure_station_reuse.py` for the per-station spike.
