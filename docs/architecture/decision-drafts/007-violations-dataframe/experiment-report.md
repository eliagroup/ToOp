# ADR-007 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered |
| --- | --- | --- | --- | --- |
| hard | 45 - 80 person-days (20 - 40 in ToOp, 25 - 40 in powsybl) | high | medium / high | about 30 % |

We tried to replace the monitored `.bus_results` / `.branch_results` path with powsybl's limit violation table in the
contingency analysis, the AC validator and the importer, and we sized the powsybl features the ADR asks for from the
openloadflow (OLF) sources. The ToOp switch-over works on the tested grids: the violation table gives the same overload,
artificial limit and DC overload energy metrics as the monitored runner, voltage angle differences come from voltage
angle limits that ToOp creates, and a full N-1 on case1354 runs about 2.7x faster with about 4.9x less memory. The AC
validator already defaults to the violation table on the branch, while the importer still runs monitored. We grade on
technical difficulty only and count the powsybl features the ADR asks for as our own work, without treating their
acceptance upstream as a risk. The ADR is hard because it ends only with the legacy path removed, which needs
voltage-jump detection in openloadflow (5 - 10 person-days) and current limits on switches and terminals (18 - 27
person-days). The second is technically difficult: it needs an IIDM API change, an XIIDM version bump and the CGMES
import, and openloadflow has to compute currents through retained zero-impedance switches, which are not unique in
loops. The ToOp-side switch-over with the legacy fallback would be medium on its own. We keep the risk high and widen
the effort range, because none of the reviewer's requests for another round were done: the hot-path cost of the angle
pairs on real node-breaker grids, the full suites with the flipped importer default and the metric contract are still
open.

Impact on the other reworks is medium: ADR-009 and ADR-010 profit most from the memory saving, ADR-003 from the
violation table, and ADR-012 gains value because the DC check becomes the only angle check. Impact on the aim of this
ADR is high: a full N-1 on case1354 runs about 2.7x faster with about 4.9x less memory, and the gain grows with the
grid.

## Learnings and caveats

- The ADR text is partly wrong. Voltage angle differences are not a powsybl gap: IIDM, OLF and pypowsybl support
  voltage angle limits, and one limit per checked pair matches the monitored runner to 1e-6 degrees above the
  threshold. Switch and terminal limits are not needed for parity with today's powsybl path either, because the powsybl
  runners compute no switch results; they are a new capability (parity with the pandapower cascade). Voltage jumps are
  the only real gap for the switch-over, and the AC validator falls back to the monitored runner for them.
- Upstream work, sized from the OLF sources but unverified: voltage-jump detection in the OLF security analysis about
  5 - 10 person-days (medium risk); switch and terminal current limits about 18 - 27 person-days (high risk - IIDM API,
  XIIDM version bump, CGMES import, OLF currents through retained zero-impedance switches, which are not unique in
  loops, and pypowsybl bindings); smaller pypowsybl items of 1 - 4 person-days each (removing or variant-scoping
  voltage angle limits, applying the limit reduction to tie lines, a public lazy or arrow access to the native security
  analysis result). pypowsybl releases about every 1 - 2 months, so the calendar time until ToOp can use a feature is
  longer than its effort. Neither feature is on the critical path of the switch-over, but both are needed to end the
  ADR.
- The legacy monitored path cannot disappear entirely even after upstream lands: the DC solver validation against the
  full N-1 flow matrix and the pandapower backend (which has no violation table) still need it, unless ADR-008 drops
  them. We should plan ADR-007 as "violation table by default, legacy path kept" and tie the removal to ADR-008.
- The gain grows with the grid: none on case57, 1.4 - 1.7x in time on ieee118 and ieee300, about 2.7x in time and 4.9x
  in memory on case1354 (123.4 s and 10.16 GB against 45.6 s and 2.06 GB, reproduced by the reviewer), and, not
  re-measured, about 3x in time and 1.9x in memory on case9241 with 300 contingencies. All grids were bus-breaker pglib
  grids with 2 - 9 voltage levels. Real node-breaker TSO grids and the end-to-end throughput of the AC validator per
  candidate were never measured.
- The main open risk is in the hot path. Collecting the angle pairs (`get_va_diff_pairs`) takes 2.3 s on case1354 and
  18.2 s on case9241, almost all in a per-bus mask loop (`_bus_terminals`), and it runs for every AC candidate loadflow
  on the violation table. Vectorizing it looks easy, but it must happen before the default is relied on, and we do not
  know how it scales to node-breaker grids with thousands of voltage levels.
- The switch-over changes contracts and persisted content across five packages (interfaces, contingency_analysis,
  importer, dc_solver, topology_optimizer). `LoadflowResultsPolars` gains `va_diff_threshold`.
  `PreprocessResult.initial_loadflow` and the AC topology loadflow references would hold N-1 data only above the limit
  reduction. The AC `extra_scores` lose `voltage_jump_count_n_1` and `max_va_diff_n_1`, `max_flow_*_n_1` reads 0.0 when
  nothing is violated, and `max_va_diff_n_0` is wrong below the threshold. `va_diff_threshold=None` means both
  "complete" and "no angles" and needs an explicit marker before production results are stored. We have to check which
  external consumers need N-1 data below the reduction before flipping the importer default.
- `enable_critical_voltage_rejection` gates the voltage-jump and the voltage-angle rejection together, so turning it on
  puts the AC validator back on the slow monitored path, and the acceptance tests do not exercise the angle-limit path.
  Splitting it into an angle flag and a jump flag is an additive `ACGAParameters` change that the estimate does not
  price yet.
- Voltage angle limits cannot be removed in pypowsybl and are not variant-dependent. The importer runs its security
  analysis on the network it saves afterwards (`preprocessing.py` lines 715 and 750), so storing angle differences in
  the initial loadflow would write the `toop_va_diff_*` limits into the processed grid unless the analysis runs on a
  copy. Node-breaker runner base networks accumulate these limits as well.
- The importer computes at the limit reduction 0.396 from the default double limits, which makes the violation table
  86x larger on case1354 (about a million rows) but still leaner than the monitored tables. The AC optimizer computes
  at 1.0, so the two stored initial loadflows are not directly comparable.
- The code depends on private `_pypowsybl` calls, which are about 25 % faster than the public wrapper at a million rows,
  and on an OLF implementation detail: the DC N-1 overload energy is rebuilt from the DC current, which is exactly
  proportional to P. Both need an adapter and contract tests against pypowsybl upgrades.
- powsybl does not apply the limit reduction to tie lines, so ToOp monitors them for every contingency. ADR-001 roles
  that need the exact N-1 loading need the same per-branch monitoring, which removes the gain for those branches; the
  multi-limit "loading on the fly" wish of ADR-001 fits the violation table badly. ADR-001 and ADR-007 should be
  planned together.
- Ordering: ADR-008 wants to drop the AC loadflow service, which would make flipping the default of
  `get_security_analysis_results` moot. ADR-003 (curative actions) benefits from the violation table, ADR-009 and
  ADR-010 (time series) benefit most from the memory saving, and ADR-014 (DC in powsybl) would reuse the DC overload
  energy reconstruction.
- The full importer, DC solver and topology optimizer suites and the kafka and docker integration tests have never run
  with the flipped defaults. A probe over 16 modules with all three defaults flipped gave 15 failures, all classified
  by the implementer, but the fixture churn after the importer flip is unknown.
- Hardware: everything here is powsybl on CPU, so the missing GPU does not matter. Timings on the shared machine (load
  25 - 57 on 16 cores) vary by 15 - 20 %; memory and row counts are stable.

## Experiment state

The branch `experiment/adr-007-violations-dataframe` is local only and not pushed; it lives in the worktree
`.claude/worktrees/adr-007` at `6175b776`, 42 commits above main, with the implementer's notes in
`docs/experiments/adr-007/NOTES.md`. Implemented: the violation table runner with voltage angle differences from
ToOp-created angle limits and `va_diff_threshold` carried through the loadflow results, `critical_va_diff_count_n_1` on
violation results, the AC validator default `use_limit_violations=None` (violation table for powsybl unless the voltage
rejection needs voltage jumps, monitored for pandapower), recomputing an initial loadflow that cannot feed the
rejection, an opt-in importer path with the same artificial limits and DC N-1 overload energy, tie lines monitored for
every contingency, and a benchmark script. Remaining: the importer and loadflow service defaults, storing angle
differences in the importer, the `_bus_terminals` vectorization, the metric contract, the rejection flag split, the
adapter and contract tests, the duplicate-outage edge case, docs, glossary and C4, a node-breaker TSO benchmark, all
upstream powsybl features and their ToOp integration, and removing the legacy path.

There is no unreviewed work for this ADR: ADR-007 got no second round, and the only `wip:` commit on the branch
(`0793e62b`) predates the round-1 head and was reverted in `ee845edf`. An Opus implementer ran round 1, an independent
Opus reviewer graded it on 2026-11-30 and re-ran 128 targeted tests and the case1354 and case57 benchmarks, all green.
We wrote this final report on 2026-11-30 from that review, the implementer's summary and the notes, without running
tests; we found nothing to fold in and raised the risk and the upper effort bound because all eight review requests
remain open. When we regraded all ADRs on technical difficulty only, grade and risk stayed, now resting on the switch
current problem and the open hot-path cost, and the effort now includes the powsybl work. To reproduce the key
measurement from the worktree:

```bash
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
nice -n 15 uv run python benchmarks/benchmark_violation_table.py --grids case57 ieee118 ieee300 case1354 \
  --modes monitored violations violations_0.9 --threads 2 --repeats 2
nice -n 15 uv run python benchmarks/benchmark_violation_table.py --grids case9241 \
  --modes monitored violations violations_0.396 public --threads 2 --max-contingencies 300
```
