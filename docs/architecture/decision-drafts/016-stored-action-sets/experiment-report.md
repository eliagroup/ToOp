# ADR-016 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| easy | 18 - 32 person-days | low | medium / high | 60 % |

The experiment defined a stored format for predefined actions (target switch states, with busbar assignments as a
fallback, a trusted flag and an extend flag), taught the importer to read it and translated it into the DC action set
during preprocessing, with the enumeration either skipped or extended. The key question - can switch-based node/breaker
actions be mapped back into the bus-group form of the DC stage without loss - is answered with yes for every action the
DC action model can represent: the translation is the inverse of the existing switch export, and a round trip through
the production export reproduced the branch actions, injection actions and the jax action set on the complex grid
(127 of 127 actions with busbar outages, 133 of 133 with alternative busbar coupler switches). Everything outside the DC
model is rejected with one of 15 machine-readable reasons. On the relative scale of the
[overview](../experiment-overview.md) the ADR is easy and its risk low: the key question is answered on the complex
grid, the work only adds fields to persisted files and kafka messages across four packages (interfaces, importer,
dc_solver, topology_optimizer), and the jax hot path is not touched. We widened the upper end of the effort range from
the review's 28 to 32 person-days because the reviewer's follow-up requests stayed open: the acceptance rate of real
operator files, the busbar coupler bay semantics and the cost at thousands of actions per station were never measured.

Impact on the other reworks is medium: ADR-015 takes its trusted actions from it, ADR-006 needs its switch-state
application for foreign actions, and ADR-005 and ADR-011 can reuse its format and functions. Impact on the aim of this
ADR is high: operators can pass in their own action sets, and the translation is lossless for every action the DC action
model can represent (127 of 127 and 133 of 133 on the complex grid).

## Learnings and caveats

- **Ordering with other ADRs.** ADR-016 comes before ADR-015, which consumes `ActionSet.trusted_action_ids` and
  `predefined_action_ids` (nothing reads them yet). ADR-005 can use the switch-state format as its stored artifact, and
  ADR-011 can reuse `apply_switch_states` and `electrical_action_from_bus_group`. ADR-004 (asset topology in powsybl)
  would invalidate the switch index and the switch application the translation is built on, so we should decide the
  order of ADR-004 and ADR-016 first.
- **The format is coupled to ADR-001, ADR-003 and ADR-006.** A predefined action covers one bus group only, while
  ADR-003 (curative) needs multi-station actions that mix splits, disconnections and setpoints. ToOp counts
  disconnections and PST taps as topology actions, and the branch drops both. Either we design the grouping and these
  action types now, or we accept a later format change. Thanks to the converter layer, a later change (for example to
  the ADR-006 remedial-action API) touches the interface module and a converter, not the translation.
- **No upstream work is needed for OpenRAO input.** `pypowsybl.rao.Crac` in pypowsybl 1.16.1, which the repository
  already pins, reads CRACs and returns all elementary action types, instants with their kind, and usage rules. The
  hand-written OpenRAO JSON converter on the branch should be replaced by it: it checks outdated key names, so a network
  action that mixes switches with PST, generator, load or shunt actions can be translated partially, and it filters
  preventive actions by the instant id `preventive` instead of the instant kind.
- **Rolling upgrade.** The persisted `ActionSet` uses `extra="forbid"`, so an older DC optimizer or AC validator fails
  on the new `action_set.json`; the readers have to be deployed first. `BaseImporterParameters` ignores unknown fields,
  so an older importer worker silently enumerates instead of using the predefined set. That quietly produces wrong
  output, so we should add a version or capability check.
- **The simplification decides what operators may reference.** Operator files are written against the full asset
  topology, but the translation works on the simplified bus groups. In the complex grid, 32 of the 286 switches in the
  relevant substations disappear in the simplification, so actions that close one of them are rejected. Stations with
  fewer than four branches are never relevant substations, so their predefined actions are always rejected. Both cases
  end in generic reasons (`unknown_switch`, `bus_group_not_relevant`) that do not name the responsible simplification
  or relevance filter, so operators need dedicated reasons.
  How many actions of a real operator file survive is the largest open quality question.
- **Busbar coupler bays are modelled with one open flag.** Closing one switch of a coupler bay counts as closing the
  coupler, even if another switch of the bay stays open. The AC stage applies the operator's switches unchanged, so DC
  and AC can disagree in that case. This is plausible from the code but untested, and fixing it may need a change in the
  bus-group model rather than only a new rejection reason.
- **Predefined actions bypass the enumeration's limits.** The reassignment limits and `action_set_clip` do not apply,
  and in skip mode neither do the importer's blacklists and `relevant_station_rules`. In skip mode only the predefined
  stations are relevant substations, which moves the busbar outages of all other stations to the non-relevant busbar
  outage path. Its effect on N-1 results of a real grid was not compared. The docs have to state these choices.
- **Orientation is an undocumented contract.** A predefined action must be oriented exactly like `make_action_repo`
  orients it, ties included, or duplicate detection and round-trip equality fail. The rule belongs in
  `switching_distance.md` or `preprocessing.md`.
- **Hidden coupling in the filters.** Every preprocessing step that filters actions must also filter the parallel list
  `NetworkData.predefined_action_ids`; today only `remove_relevant_subs` and the articulation filter do, and
  `extract_action_set` raises on misalignment. We should replace the list with per-action metadata before more filters
  are added.
- **Existing export bug outside this ADR.** `get_changing_switches_from_changed_bus_groups` silently skips assets
  without an asset bay, so bus-breaker grids (case57, case300, UCTE) lose every asset move in the switch export. The
  `BusbarAssignment` fallback covers the import side but is a ToOp-only extension that OpenRAO cannot express. The bug
  blocks a clean export and re-import round trip for ADR-005 on UCTE grids.
- **Small unconditional changes in shared code.** The bridge-lookup and BSDF/LODF filters became mask functions,
  `remove_relevant_subs` now also filters `separation_sets_info` (a latent misalignment fix), and node-breaker
  `apply_topology` always goes through the operator-switch path. The targeted regression tests passed, but the full
  package suites were never run.
- **No performance argument for skip mode on small grids.** The translation costs about 1 ms per action plus about 1 s
  once per process, and skipping the enumeration barely changes `load_grid` (complex grid 30.8 s versus 30.3 s in one
  run, 57.6 s versus 43.5 s under heavy load in another). The cost of extend mode with thousands of actions per station,
  including the BSDF/LODF filter, is unknown; the case1354 run was aborted.
- **Hardware caveat.** The machine had no GPU, and every timing comes from a shared CPU at a load average of 25 - 77
  with two threads and `nice -n 15`. The timings only show orders of magnitude.
- **Docs and model.** `docs/dc_solver/preprocessing.md`, the pypowsybl importer docs, `switching_distance.md`, about
  five new glossary terms (predefined action set, predefined action, busbar assignment, trusted action, import
  report) and the `12-parameters`, `03-storage`, `02-messaging` and `11-relations` `.c4` files need updates; none were
  made.

## Experiment state

The branch `experiment/adr-016-stored-action-sets` is local only and not pushed; it lives in the worktree
`/home/gk5557/Projects/ToOp/.claude/worktrees/adr-016`, and the implementer's notes are in
`docs/experiments/adr-016/NOTES.md` there. The branch has 41 commits and about 3,700 added lines in 43 files over main.

Implemented: the format with rejection reasons, import report and an OpenRAO switch-action converter
(`toop_engine_interfaces/predefined_action_set.py`); the DC translation with the enumeration's feasibility filters,
duplicate detection, skip and extend mode and the busbar outage bookkeeping (`preprocess/predefined_actions.py`); the
new `ActionSet` fields `predefined_action_ids`, `trusted_action_ids` and `predefined_switches`, used by the switch
export and by node-breaker AC `apply_topology`; the importer parameter `predefined_action_set_file`, which travels in
the kafka preprocess command; and `PreprocessingSuccessResult.predefined_action_report`.

Remaining: predefined disconnections and PST tap ranges, a CRAC reader on `pypowsybl.rao.Crac`, a kafka end-to-end run
from the importer through the DC optimizer to the AC validator, carrying the chosen predefined action ids into the
topology and result messages and the AC summaries, an exact bus-level relevant substation rule and the pandapower mask
path, per-action metadata and a split of the 900-line module, the coupler bay semantics, docs, glossary and `.c4`, a
large-grid measurement, and splitting the diff into 3 - 4 PRs.

Assessment: an Opus reviewer graded round 1 on 2026-11-30 (branch head `6d1d5f7a`) and reran the targeted tests and two
own probes. ADR-016 got no second implementation round: the branch head is still the reviewed commit and the worktree
is clean, so there is no unreviewed work. We wrote this report on 2026-11-30 without running tests and only widened the
effort range for the open review requests.

Reproduce from the worktree root, with `JAX_PLATFORMS=cpu`:

```bash
nice -n 15 uv run python docs/experiments/adr-016/roundtrip_measure.py \
  complex_grid_battery_hvdc_svc_3w_trafo_data_folder --bb-outages
nice -n 15 uv run pytest -n 0 packages/dc_solver_pkg/tests/preprocessing/test_predefined_actions.py \
  packages/importer_pkg/tests/pypowsybl_import/test_predefined_action_set_import.py
```

`roundtrip_measure.py` builds the predefined actions with the module's own inverse; the reviewer's check through the
production export is in `export_roundtrip.py` and `operator_variants.py` in the session scratchpad
(`/tmp/claude-1648924/-home-gk5557-Projects-ToOp/ee94ddc8-241d-4152-8546-53af71ff4aa5/scratchpad/review-adr-016/`),
which a reboot may clear.
