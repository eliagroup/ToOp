# ADR-006 experiment report

## Summary

| Grade | Effort (ToOp side, upstream excluded) | Risk | Impact (others / aim) | Share of the ADR covered |
| --- | --- | --- | --- | --- |
| hard | 28 - 55 person-days | medium | low / medium | 25 % |

The upstream API (powsybl-core #4223) does not exist yet, so we mapped ToOp onto the closest existing shared format,
the OpenRAO JSON CRAC 2.11 with RaoParameters and RaoResult, in both directions on the complex node-breaker grid. The
mapping mechanics work: OpenRAO loads and runs the exported CRAC, the RaoResult reads back into a ToOp `Topology` whose
DC flows match the OpenRAO flows within 0.1 MW on more than 400 CNECs, and a CRAC read back into an N-1 definition
drives the importer to the same contingencies, branch roles and 360 artificial limits. We grade on technical
difficulty only and do not count the acceptance of upstream changes as a risk. The grade is hard for two reasons.
Pointing fitness and overload in the same direction breaks the kafka result contract and stored results and touches the
GA hot path, and the ToOp side alone is 28 - 55 person-days. On top comes work in powsybl and pypowsybl that the
experiment did not size: #4223 covers only remedial actions, so the monitored elements, objective and constraints the
ADR calls no-brainers need a second API, both need pypowsybl bindings, and OpenRAO and TopRAO have to adopt them before
TopRAO can disappear. The risk is medium: the mapping mechanics work and the threshold problem has a known fix
(ADR-001's double-limit bands), while the fitness change was not prototyped and needs a regression check of the GA on
GPU. The range is the review's itemised 28 - 45 person-days, widened at the top because the objective registry, the
threshold policy, a genuinely foreign CRAC and the native API swap were never tried and no second round followed.

Impact on the other reworks is low: only the remove overwrite of ADR-001 and a later format change of ADR-016 wait for
it. Impact on the aim of this ADR is medium: a shared format lets ToOp exchange problems and results with other RAOs,
but the semantic mapping stays in ToOp whatever the transport, so only about a fifth of the glue disappears.

## Learnings and caveats

- Removing TopRAO is not a ToOp deliverable. It needs #4223 to be designed, reviewed and released (open since
  2026-11-09, no comments, remedial actions only), a second upstream proposal for monitored elements with hold/cap
  (MNEC) semantics, objective types and constraints, pypowsybl bindings for both plus a release we can pin, adoption by
  OpenRAO, and the retirement of TopRAO by its owning team. TopRAO is not in this repository and nobody compared its
  contingency translation or parameter defaults. This upstream work and its waiting time dominate the schedule and are
  not in the effort range, so we should plan the ToOp side as preparation work, not as the ADR.
- The ADR text is wrong about the no-brainers. Contingencies and plain monitoring already have powsybl-core APIs
  (contingency lists, `StateMonitor` / `add_monitored_elements` with `ContingencyContextType.ALL`, limit reductions),
  and ToOp already uses `add_monitored_elements` in `contingency_analysis_powsybl.py`. What is missing upstream is MNEC
  semantics, the objective, constraints and rules with overwrite and remove. The upstream proposal should extend those
  existing APIs instead of the CRAC, and the ADR should state that #4223 covers remedial actions only.
- Only part of the glue disappears. The format work (JSON layout, versions, id prefixes, parameter defaults) goes away
  with a native API; the implementer puts it at about a fifth of the adapter, which nobody recounted. The semantic
  mapping stays in ToOp whatever the transport: we monitor by rule while the CRAC needs explicit pairs, double limits
  and the non-worsening rule survive only as precomputed thresholds, we can only take topological actions we enumerated
  ourselves, and the objectives disagree (weighted sum of overloads against worst margin).
- A shared API needs rule-based monitoring. A flow CNEC costs 338 - 352 bytes, and on the test grid the CRAC is about
  60 times the N-1 definition (2.07 MB against 35 KB). 2000 monitored branches times 3000 contingencies would be about
  6 million CNECs and 2 GB of raw JSON, or about 70 MB gzipped (30 times measured), so the real limits are OpenRAO's
  in-memory model and the generation time, not transport. This is the ADR-001 decision on general rules with specific
  overwrites, and it is the item to bring to the powsybl discussion.
- Threshold semantics are asymmetric. The egress writes post-rule artificial limits, while the importer ingress expects
  permanent limits and applies the rule again. A naive round trip tightens limits silently: 40 -> 16 -> 10.1 A for a
  lightly loaded non-worsening branch with default `DoubleLimits`, 80 -> 64 -> 51.2 A for an optimized branch with a
  lower bound of 0.8. The ingress test that passes reuses the grid's own permanent limits, so the threshold ingress is
  untested end to end. It needs a marker for final optimisation limits or ADR-001's per-element double-limit bands, so
  ADR-001 comes first.
- Pointing fitness and overload in the same direction is a breaking change and was not prototyped at all. Fitness is
  `-sum(weight * metric)` in `dc/genetic_functions/scoring_functions.py`, travels in `Metrics.fitness` of the kafka
  results and is stored in `base_storage` and `ac/storage`. The repertoire uses a `-inf` sentinel and `>` comparisons,
  `ac/select_strategy` expects negative values, and `dc_bruteforce`, plotting and benchmarks depend on it: about 22 src
  modules and 25 test files. It needs a versioned contract or a migration of stored results and a regression check of
  the GA hot path on GPU. It does not depend on the upstream API, so we can plan it, together with the objective
  registry, as its own change. This item carries the largest uncertainty in the effort range.
- Exported action ids encode action set indices (`toop-local-<n>`, `toop-disconnect-<n>`), so a CRAC or RaoResult is
  valid only for the exact action set it came from. Production needs an action set fingerprint in the CRAC, which
  interacts with ADR-005 (importing ahead of time) and ADR-016 (stored action sets).
- A shared CRAC must refer to the original grid model, because the importer replaces three-winding transformers by legs
  in the preprocessed grid and drops input contingencies that name legs. The limits come from the preprocessed grid, so
  any egress has to load both.
- Placement: shared models belong in `interfaces_pkg`. The importer depends on `dc_solver`, so the CRAC ingress (which
  uses `local_action_switch_states` from `dc_solver`) can live in the importer or in a step before it that writes
  `input_nminus1_definition_file`; that parameter exists, which keeps the importer contract change additive.
  `rao_result` and `rao_parameters` depend on topology_optimizer message types and stay there. The egress replaces the
  forced-actions JSON of `ac/summary.py` and can build on branch `feat/orao-export-pst-taps`. The change crosses
  interfaces, importer, the AC worker and `dc_solver`, and needs `.c4`, glossary (CNEC/MNEC against optimized and
  non-worsening) and kafka result docs.
- Ordering with other ADRs: ADR-001 (input N-1 definition, `RemedialActionScope`, double-limit bands, rule-based
  monitoring) before the ingress; ADR-016 (`apply_switch_states`) before foreign topological actions, where a grouping
  concept for multi-station actions also changes the persisted action set format; ADR-003 for anything curative (auto
  and curative instants, `Condition`, `ContingencyContext`); ADR-012 for angle CNECs, where pypowsybl's
  `create_voltage_angle_limits` is a native home; ADR-009/010 for time-coupled constraints. The search tree, the GA and
  the repertoire (ADR-014, ADR-015) stay engine internal, as the ADR intends; 33 of 36 `DCOptimizerParameters` fields
  have no counterpart, which is consistent with that.
- OpenRAO's exhaustive search tree is a poor fit for our enumerated action space. With 10 contingencies two PSTs make a
  depth-1 run about 18 times slower (89 s against 4.8 s at 1 CPU), and per the notes a full N-1 with two PSTs did not
  finish in 20 minutes at depth 1 or 43 minutes at depth 3 (not re-run). Chaining ToOp into OpenRAO needs a pruned
  action shortlist, and the shared API needs a compact description of topological freedom ("any split of station X with
  at most N reassignments"), which neither the CRAC nor #4223 has. One split per station is expressed only by abusing
  the operator field with `max-topo-per-tso` limits, which collides with real operators and was never checked at depth
  2 or more; #4223's `ExclusiveOptimizableRemedialActionGroup` is the native home for it.
- Version coupling: pypowsybl 1.16.1 reads JSON CRAC only up to 2.11 and RaoParameters 3.4. The stored
  `loadflow_parameters.json` carries pypowsybl `provider_parameters`, which powsybl JSON rejects.
  `create_operational_limits` is deprecated in favour of `create_loading_limits`, which the importer does not use yet,
  and tie-line limits live on the boundary lines. OpenRAO fails with "Unknown CountryEICode for Country GB" when
  loop-flow parameters are present, and a 0.67 MW slack difference on the two radial lines into the GB island is
  unexplained (both not re-run).
- Small fixes worth doing first, independent of the ADR: `PSTRange.high_tap` is exclusive (`network_data.py` sets
  `low + len(taps)`) while its docstring in `stored_action_set.py` calls it the highest tap, so every exporter is off by
  one; and `ENABLE_BEARTYPE` is checked by truthiness in four package `__init__` files, so `false` still enables it.
- Exporting the whole action space needs a vectorised switch derivation: after the 4 times speedup it still costs about
  9 ms per local action, about 15 minutes for 10^5 actions.
- Validation gaps: the flow match uses `PowsyblRunner`, which runs OpenLoadFlow like OpenRAO does, so the JAX DC solver
  was compared only indirectly; every ingress test is a round trip of our own export, with no genuinely foreign CRAC;
  there are no realistic-size grids and no ToOp-against-OpenRAO optimisation comparison on the same CRAC.
- Hardware: the machine had no GPU and nothing in the experiment touches the JAX DC solver. All measurements are
  CPU-only on a shared machine at load 25 - 57, and the review's re-runs were 1.3 - 1.5 times slower than the notes, so
  treat timings as orders of magnitude. The GPU regression check for the fitness change could not be done here.
- Effort breakdown behind the range (review items, upper ends widened where no round tested the item): placement 2 - 3;
  importer ingress with a threshold policy 3 - 6 (review 3 - 5); foreign actions via ADR-016 and multi-station grouping
  3 - 5, plus 0 - 3 for gaps a genuinely foreign CRAC may reveal; egress 2 - 3; vectorised switch derivation 1;
  objective registry and fitness direction 6 - 13 (review 6 - 10); non-flow monitoring 2 - 3; rule-based monitoring and
  the written proposal 2 - 3; GB issues 0.5 - 1; realistic tests and solver comparison 2 - 4; docs, glossary and `.c4`
  1 - 2; native RA API swap once it exists 3 - 8 (review 3 - 6).

## Experiment state

The branch `experiment/adr-006-powsybl-ra-api` is local only and not pushed; it lives in the worktree
`.claude/worktrees/adr-006` with head `d8adb8fd`, and the implementer's notes are in `docs/experiments/adr-006/NOTES.md`
there. It adds the module `toop_engine_topology_optimizer/ra_api` (`crac_export`, `crac_import`, `rao_parameters`,
`rao_result`, about 1130 lines), 47 tests in `packages/topology_optimizer_pkg/tests/ra_api` and the measurement script
`docs/experiments/adr-006/measure_crac.py`; all 13 files are new and no existing module changed. What remains is
everything except the format mapping: the fitness direction and objective registry, production placement with the
importer parameter and the egress replacing `ac/summary.py`, the threshold policy, foreign and multi-station actions,
non-flow monitoring, the action set fingerprint, the upstream proposal, docs and `.c4`, and the swap to the real API.

There is no unreviewed work. Round 1 was implemented by Opus and reviewed independently by Opus on 2026-11-30, who
re-ran the 47 tests (pass, 215 s serial) and the measurement script and graded hard, 28 - 45 person-days, high risk,
25 %. No second round ran on this branch: on 2026-11-30 we found the head equal to the round-1 head, no `wip:` commits
and a clean tree, without running tests. We kept grade and scope and widened the effort range because the experiment
stayed inconclusive and the review's requests for another round remain open. When we regraded all ADRs on technical
difficulty only, we lowered the risk from high to medium, because the review's high risk rested partly on the outside
teams.

To reproduce the key measurements, run from the worktree root with `nice -n 15`, `JAX_PLATFORMS=cpu` and BLAS threads at
2 (`<dir>` is any scratch folder; the OpenRAO runs are heavy on a shared machine):

```bash
uv run python docs/experiments/adr-006/measure_crac.py build-complex <dir>/complex_grid
uv run python docs/experiments/adr-006/measure_crac.py measure <dir>/complex_grid
uv run python docs/experiments/adr-006/measure_crac.py measure <dir>/complex_grid --rao --contingencies 10 --no-pst
uv run python docs/experiments/adr-006/measure_crac.py measure <dir>/complex_grid --rao --contingencies 10
uv run pytest packages/topology_optimizer_pkg/tests/ra_api -n 0
```
