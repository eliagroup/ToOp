# ADR-001 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| medium | 18 - 35 person-days | medium | high / high | 55 % |

The experiment implemented step 1 of the ADR on the powsybl import path. The importer reads only the input N-1
definition, the view and N-1 area logic moved into an area helper in front of the importer, a monitored element can
carry its own double limit band, and the importer writes no masks but an id-based remedial action scope that the DC
powsybl backend now requires. An unreviewed second round added prototypes of the chosen option (an N-1 definition
overwrite that adds, alters and removes entries of the area-generated definition), the breaking `AreaSettings` split,
ingress translators for the CSV and PowerFactory contingency lists, a selectable reduction range, the docs and a first
slice of the pandapower path. On five test grids the new chain reproduces the legacy N-1 definition, master asset
topology and action scope; the one material difference is the network reduction, which needs an owner decision. We
grade it medium because the work crosses five packages and breaks both the `StartPreprocessingCommand` contract and
the stored import folder, while it runs at import time only, leaves the JAX hot path untouched and has neither a
research question nor an upstream blocker for step 1. The effort counts from the base commit for one experienced ToOp
developer, including tests, docs and review; the reviewed branch holds about 5 days of it, and the implementer claims
about 8.5-10.5 days after round 2. The low end assumes the cheaper overwrite and pandapower items that round 2
suggests, the high end keeps the review's estimate because round 2 is unreviewed.

Impact on the other reworks is high: ADR-005, ADR-006 and ADR-015 build on its N-1 definition and remedial action scope,
and ADR-007, ADR-012 and ADR-016 have to fit its limit bands and formats. Impact on the aim of this ADR is high: precise
and reusable operational configuration is what the area settings cannot deliver, and step 1 already reproduces the
legacy results on five test grids.

## Learnings and caveats

- Much of the ADR already exists on main: `MonitoredElement` has `optimized`, `non_worsening` and `weight`, the
  artificial limits follow the design details, the importer accepts an authoritative input N-1 definition, and the DC
  powsybl backend and the AC validator read the N-1 definition. Step 1 mainly moves the area fallback out of the
  importer into the ingress.
- The ADR asks whether dropping the masks needs its own ADR. The N-1 masks already had no reader on the powsybl path;
  the cost sits in the four action masks (relevant substations, disconnectable lines and transformers, controllable
  PSTs), which are the "R" of the CRAC and cannot be derived from an N-1 definition. ADR-001 does not define them. The
  branch's `remedial_action_scope.json` is a stopgap whose format (bus-view ids versus station or busbar ids, PST tap
  ranges, cross coupler limits, n0/n1 factor) belongs to ADR-006, which depends on ADR-001, and has to fit the stored
  action sets of ADR-016 and the PST work of ADR-012. We either decide these together or keep the action masks until
  then. ADR-015 depends on ADR-001 and ADR-016 and comes after both.
- The ADR text leaves out what the importer still needs besides the input N-1 definition: the control area, the
  cutoff voltage, the border and DSO limit factors and a rule for the network reduction. The "remove" part of an
  overwrite turned out to be easy inside ToOp; it is only hard as part of a CRAC shared with ORAO.
- Several behaviour changes need an owner decision before the implementation starts, and release notes plus a check
  with existing input-definition users afterwards:
  - Network reduction. A range around every definition element keeps 22 instead of 12 voltage levels and 41 instead of
    21 DC branches on the reduced test grid, and the N-1 artificial limit of the non-worsening DSO transformer
    `2W_MV_HV_1` rises from 98.3 A to 566.5 A (DC N-1 flow 64.6 to 269.5 MW). The unreviewed round 2 makes the range
    selectable (`network_reduction_definition_range`, where `0` is said to reproduce the legacy numbers exactly). The
    larger DC problem matters for GPU memory and runtime on real grids; the machine had no GPU, so nothing was measured.
  - The border and DSO limit factors now apply to whatever the definition flags non-worsening; the per-element double
    limit band probably supersedes them.
  - The importer appends the busbars and couplers of the relevant stations to input definitions too.
  - The overwrite rules of the prototype: removals, then alterations, then additions; the detail wins; ids that the
    general rule did not produce are ignored, and the importer later drops unknown ids with a warning.
  - With a PowerFactory contingency list the area's tie line outages no longer survive and multi-outages are kept
    (18 versus 17 contingencies, mask path versus translator, on the UCTE border grid); the CSV list gives identical
    results.
- Contingency list files do not translate on their own. Today they replace only sections of the area masks, so a
  translator emits sections that replace those of the area rule, and the add/alter/remove overwrite cannot express that
  without listing every id; the branch needs a separate "replace section" merge. The Belgian N-1 format is not in this
  repository, so no translator for it exists.
- The `AreaSettings` split breaks the message contract. On the branch (unreviewed) the view and N-1 area and the border
  weights move to `AreaHelperSettings` inside the importer parameters, and an old payload that still sets a moved field
  is rejected instead of silently dropped. It touched 6 src files, 42 tests, 7 fixtures and 1 helper in 14 test files,
  4 notebooks and the quickstart. The external sender of `StartPreprocessingCommand` has to migrate in the same release.
  A payload no longer tells whether the areas were used; the stored `input_nminus1_definition.json` is the authority.
- The stored import folder changes: no `masks/` on the powsybl path, a new `remedial_action_scope.json` and, with an
  overwrite, `nminus1_definition_overwrite.json`. Since round 2 the DC powsybl backend raises without a scope, so the
  round-1 mitigation "old folders keep working through the mask fallback" no longer holds; existing preprocessed
  folders need a re-import or a migration step.
- The pandapower path has no production caller (the worker's `power_factory` branch is never taken, `make_pp_masks` is
  called only from tests) but carries 7 builders and 268 tests. Round 2 (unreviewed) prototyped the pandapower DC
  backend readers for a definition and a scope with `unique_pandapower` ids and migrated the case14 builder with 60
  tests passing unchanged; the implementer therefore lowers the migration from 4-6 to 1.5-2.5 days, based on the
  smallest of the 7 grids. If ADR-008 retires pandapower first, this item and the 268 mask tests disappear and the
  round-2 pandapower prototypes (about one day) are thrown away. A trap for the migration: DC preprocessing writes an
  N-1 definition without id type into pandapower folders, which would start to drive the outages of the next run once
  the reader accepts it.
- `NetworkMasks` (38 fields) stays a cross-package type after the branch: interfaces defines it, the importer uses it
  for statistics, border limits and the master asset topology, and grid_helpers' `get_relevant_voltage_levels` takes
  it. Removing it means reworking these consumers and the 1108-line `area_masks.py`, or making it private to the area
  helper. The relevant substations are not redundant with the master asset topology on CGMES grids, which also holds
  the stations of outaged busbars.
- ADR-005 (importing ahead of time, depends on ADR-001): an explicit input N-1 definition is injection-independent,
  the area helper is not for a grid without a slack terminal, where it still runs the importer's AC loadflow (a DC
  loadflow picked another slack bus in a test). The overwrite and the translators run in the ingress before the
  import, so a later overwrite needs a re-import or a cheap re-apply step; the importer API now takes a loaded grid.
- Import time: round 1's second grid load in the area helper was +6 % to +47 % on tiny grids. The unreviewed round 2
  shares the parsed grid, measures the helper overhead on case9241 at 2.9-3.9 s instead of 8.4-9.0 s and a full import
  of case1354 at 68-69 s new versus 65-71 s legacy with an identical definition. No production-size node-breaker or
  CGMES grid was measured, and all timings come from a shared machine at a load average of 18-78.
- The area helper still duplicates parts of the importer's grid preparation (step order and reduction call); round 2
  shares the three-winding conversion and the CB list step. The two copies can drift.
- Id-based files are more robust than positional masks: pypowsybl's UCTE import returns tie lines in a different order
  between processes, so comparisons by branch index across imports are unreliable. The scope still stores bus-view ids
  for relevant nodes and leg ids for converted three-winding transformers; a user-facing format should name voltage
  levels, stations or busbar sections and the original ids.
- Masks cannot mark an element as both optimized and non-worsening, while the N-1 definition and the artificial limits
  support it.
- Test churn: about 24 % of the tests (477-490 of 2020-2042) and 84 of 243-244 fixtures depend on areas, masks or the
  example builders. The kafka test fixtures use a fixed container name and host port 9092 and kill any container of
  that name; round 2 made the name configurable (`TOOP_TEST_KAFKA_CONTAINER_NAME`), but kafka tests still cannot run in
  parallel across checkouts, and the `xdist_group` marks are ignored with pytest 9.2. This matters until ADR-002
  replaces kafka.
- The branch is one large diff (73 commits, 43 package files, +4989 / -1861 lines including a 1080-line move). Since a
  human reviews every PR, we plan it as 6-8 PRs: double limit band; move of the area logic; importer reads only the
  definition; scope and DC backend; builders and fallback removal; overwrite and translators; `AreaSettings` split;
  docs.
- Outside every estimate: the UI concept for displaying artificial limits and computing loading on the fly (a change
  of the loadflow results contract that needs its own decision), the long-term unified CRAC API with ORAO including a
  "remove" overwrite (depends on the ORAO team and the powsybl remedial action API, ADR-006), the terminology rename
  that the design details defer, and TATL.
- Pre-existing bug found on the way: `compute_initial_metrics` returns integer counts for a definition without
  outages, which beartype rejects, so a base-case-only definition cannot be imported.

## Experiment state

The branch `experiment/adr-001-crac-rework` is local only and not pushed; it lives in the worktree
`/home/gk5557/Projects/ToOp/.claude/worktrees/adr-001`, is based on `9c21534d` (main plus docs-only commits) and was at
`ced834c4` when we wrote this report. The implementer's notes and scripts are in `docs/experiments/adr-001/`.

Implemented on the powsybl path: the per-element double limit band, the importer reading only the input N-1
definition, the area helper as an ingress step with a shared grid load, the importer without masks, the required
remedial action scope in the DC powsybl backend, the 9 hand-written powsybl builders on the scope, the selectable
reduction range, the breaking `AreaSettings` split, and the glossary, importer and DC preprocessing pages, notebooks and
`.c4` model. Prototypes: the N-1 definition overwrite, the CSV and PowerFactory translators, and the pandapower readers
with the case14 builder. Remaining: the owner decisions above, the remedial action format with ADR-006 and ADR-016,
slimming `NetworkMasks`, the other 6 pandapower builders and the pandapower importer (or retiring pandapower), the
PowerFactory busbar matching and the deletion of the old contingency list mask functions, the Belgian format, the
migration of the external command sender, LikeC4 validation of the `.c4` edits, a full dc_solver suite run after
round 2, a production-size grid and the PR split.

Round 1 (up to `8ad9f35f`) was reviewed by a Fable reviewer on 2026-11-27, which reran the targeted tests (139 and 14
passed), the parity check and its own DC backend dump. Everything after it is unreviewed: 51 commits, the round-2
commits up to `b2073333` from 2026-11-27 and later sessions from 2026-11-30 (`b016c45c` to `ced834c4`), one of which
was lost without notes before a third session reran its tests and wrote them up. Its test claims (kafka worker tests,
the topology_optimizer suite with 304 passed and 3 skipped, the importer and interfaces suites, parity reruns) are the
implementer's own; the full dc_solver suite last ran in round 1. Claude Opus 5.5 folded round 2 into this report on
2026-11-30 by reading the commits and the notes, without running tests.

To reproduce the key measurements, extract the legacy sources with `git archive 9c21534d packages`, put them first on
`PYTHONPATH` for the legacy side, and run the scripts in `docs/experiments/adr-001/` with `JAX_PLATFORMS=cpu` and two
BLAS threads: `parity_check.py` (dump legacy and new, then compare) for the five-grid parity, `reduction_semantics.py`
for the reduction numbers, `helper_timing.py` and `import_timing.py` for the timings on case9241 and case1354,
`contingency_list_parity.py` for the translators and `count_coupling.py` for the test coupling. The exact commands are
in `NOTES.md` next to each result.
