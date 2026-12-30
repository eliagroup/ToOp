# Contingency Propagation

This page describes how contingency propagation currently works in the contingency-analysis package and what is delegated to the backend.

## Scope

There are two propagations to keep apart:
1. The native contingency propagation of powsybl inside the security analysis, used by every production path.
2. The propagation of the DC solver, applied to the N-1 definition before the security analysis, only to compare
   powsybl with the DC solver.

The security analysis runners do neither themselves: they run the contingencies and the parameters as given.

## Powsybl contingency propagation

Both powsybl runners, `run_contingency_analysis_powsybl` (monitored elements) and
`run_contingency_analysis_powsybl_violation_table` ([limit violation table](limit_table.md)), hand the contingencies
to powsybl exactly as they are defined and run the security analysis parameters as they are given. Neither of them
propagates a contingency itself.

`get_default_security_analysis_parameters` switches on the OpenLoadFlow provider parameter `contingencyPropagation`
(`CONTINGENCY_PROPAGATION`). Powsybl then isolates every contingency like a protection system would: starting from the
outaged equipment, it searches the station topology for the circuit breakers that have to open, and simulates
everything between them as tripped. Disconnectors and load-break switches do not interrupt a fault, so equipment
connected through them only is tripped as well. Every production path runs like this: the importer (the initial AC
loadflow and the artificial limits), the AC optimizer and the AC loadflow service.

A contingency whose isolation changes nothing, e.g. the outage of a busbar section nothing is connected to, gets no
result from powsybl. It is `NO_CALCULATION` in the convergence table, in both runners.

The elements powsybl tripped are listed per contingency in the connectivity result, see
[connectivity](limit_table.md#connectivity).

With the propagation, powsybl reports the voltages of node-breaker voltage levels at their busbar sections only. The
voltage angle differences of the outaged branches and the monitored switches are therefore read at the busbar section
each of their buses is connected to through closed switches, see `get_busbar_bus_breaker_buses`. For an outaged branch
that is the angle it would be reclosed onto, across the bay breakers powsybl opened.

## Propagation of the DC solver

The DC solver does not isolate a fault with breakers. It models a busbar outage on its simplified station topology:
the outaged busbar takes along the busbars it reaches through closed disconnectors, and the branches and injections
connected to them are outaged (see `preprocess_bb_outage` of the DC solver). Busbar outages it cannot model, e.g. one
that would split its station, are dropped from its N-1 definition.

`propagate_busbar_contingencies(nminus1_definition, net)` reproduces this outage for powsybl. It expands every busbar
section of a contingency to the busbar sections it reaches through closed disconnectors, stopping at breakers (see
`get_busbar_propagation_map`), and returns a new N-1 definition with the same contingency ids. The propagation depends
on the switch states, so it has to be repeated after every topology change.

It is only used to compare powsybl with the DC solver, e.g. in `validate_loadflow_results` and the DC parity tests.
`PowsyblRunner(dc_solver_propagation=True)` propagates the N-1 definition after the topology changes of every loadflow
and switches `contingencyPropagation` off, so a contingency is never propagated twice:

| Caller | Propagation | `contingencyPropagation` |
| ------ | ----------- | ------------------------ |
| production paths (importer, AC optimizer, loadflow service) | powsybl | `true` |
| importer with `contingency_propagation=False`, AC optimizer with `contingency_propagation=False` | `propagate_busbar_contingencies` | `false` |
| `PowsyblRunner(dc_solver_propagation=True)`, DC parity tests | `propagate_busbar_contingencies` | `false` |

Whoever passes `contingencyPropagation` as `false` is responsible for an N-1 definition that is already propagated.

### Switching the propagation of powsybl off

The propagation of powsybl is the default of the importer and the AC optimizer. It can be switched off with the
parameter `contingency_propagation=False` of the importer (`BaseImporterParameters`) and of the AC optimizer
(`ACGAParameters`). The contingencies are then run as defined, with the busbar contingencies propagated like the DC
solver models them (`propagate_busbar_contingencies`, repeated after the topology changes of every loadflow). An N-1
definition without busbar contingencies is run unchanged.

The artificial limits are derived from the security analyses of the import, so both parameters should be set to the
same value: a grid imported with one setting and optimized with the other measures against limits of a different
outage model. On node-breaker grids, the propagation of powsybl can change the maximum N-1 flow of many branches
and with it the artificial limits.

## Difference between the DC artificial limits and the DC solver

The importer derives the artificial DC limits from a DC security analysis with the propagation of powsybl, like
every other production path, unless its `contingency_propagation` parameter is switched off. The limits describe the N-1 flows of the grid as the contingencies really isolate,
not as the DC solver approximates them.

For branch and injection outages both are the same. For a busbar outage they can differ: powsybl opens the breakers
around the busbar, which can trip more than the DC solver outages, e.g. a feeder that is connected to the busbar
without its own breaker, or a busbar coupled to it by a breaker. The DC solver then computes a busbar contingency
against a limit that was derived from a slightly different outage. This is accepted on purpose: the limits follow the
physically correct isolation, and the remaining difference is a limitation of the DC solver's busbar outage model.
The DC parity tests show where it differs, as they fail without `dc_solver_propagation`.
