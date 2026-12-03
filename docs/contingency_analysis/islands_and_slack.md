# Islands and the slack per contingency

`run_contingency_analysis_powsybl` solves every contingency with the security analysis of OpenLoadFlow. By default
the result holds what that analysis reports. Which [synchronous components](../glossary.md#synchronous-component-island)
are solved is set by the component mode of the load flow parameters, as in powsybl. `PowsyblAnalysisOptions` sets what
is reported beyond that and which slack a contingency is solved with. Everything in it is off by default.

```python
from toop_engine_contingency_analysis.pypowsybl import PowsyblAnalysisOptions, run_contingency_analysis_powsybl

results = run_contingency_analysis_powsybl(
    net,
    n_minus_1_definition,
    job_id="job",
    timestep=0,
    polars=True,
    security_analysis_params=security_analysis_params,  # component_mode=ALL_CONNECTED to solve the islands too
    options=PowsyblAnalysisOptions(fill_no_impact_contingencies=True, slack_by_contingency={"outage of G1": ["G2"]}),
)
```

`get_security_analysis_results` passes the options on to the monitored element runner. The
[limit violation table](limit_table.md) does not support them, and neither does the pandapower backend.

## What the options do

| Option | Effect |
| ------ | ------ |
| `fill_no_impact_contingencies` | Gives a contingency powsybl leaves out the base case values and status. |
| `slack_by_contingency` | Gives a contingency another slack, for a contingency that takes the slack generator out. AC only. |
| `bus_voltage_levels` | Sets the voltage levels whose buses are reported in every contingency. |
| `bus_voltage_levels_by_contingency` | Reports the buses of further voltage levels in single contingencies. |

A setting for a contingency id the N-1 definition does not have is left out with the warning
`powsybl_option_for_unknown_contingency`.

## Other synchronous components

OpenLoadFlow solves the main synchronous component only, unless the component mode of the load flow parameters is
`ALL_CONNECTED`. Then it solves every component in the base case, and each contingency in the components it changes.
It reports a contingency only in those: a contingency in the main component has no rows for an island, and a
contingency inside an island has none for the main component.

An AC analysis with `ALL_CONNECTED` fills these gaps, as nothing changes in a component the contingency is not in.
The result then has, for every solved contingency:

- the rows the security analysis reports,
- the base case rows of the components the contingency has no element in. Nothing changes there, so the base case
  values are the post-contingency values.

A contingency element counts for a component like this: a branch, transformer, injection, busbar section or bus
breaker bus by its own component, a retained switch by the components of its two sides, any other switch by every
component of its voltage level, an HVDC line by its converter stations and a tie line by its dangling lines.

In a component the contingency has an element in, nothing is filled. A bus or branch without a row there was cut off
by the contingency. It is listed in the [connectivity result](limit_table.md#connectivity).

Things to know:

- A component the base case does not solve, e.g. one without a generator, has no base case rows and is not reported.
  A contingency inside it changes nothing that is solved, so it counts as a
  [contingency without a result](#contingencies-without-a-result-of-powsybl).
- The status of a contingency is one status for all components. A contingency OpenLoadFlow cannot solve in one
  component, e.g. the outage of the only generator of an island, is not converged and has no values in the main
  component either.
- A component that a contingency splits off, e.g. behind the only line to it, is lost. OpenLoadFlow keeps the part
  with the slack and lists the rest in the connectivity result.
- Each component has its own voltage angle reference. A monitored switch or branch with its two sides in different
  components has no voltage angle difference.

## Slack per contingency

`slack_by_contingency` maps a contingency id to the slack to use, as injection ids, bus breaker bus ids or bus ids. An
injection stands for the bus it is connected to. OpenLoadFlow builds its buses before it applies a contingency, so the
slack is found whatever the contingency switches. With several ids, each component takes the one that is in it. Ids
that are not connected or not known are left out with a warning.

It is meant for a single slack. OpenLoadFlow does not move the slack when a contingency takes the slack generator
out: the slack bus goes on supplying the power of the lost generator, and the outage changes next to nothing. When
the contingency cuts the slack bus off, OpenLoadFlow picks a new one by its slack bus selection mode. With a
distributed slack the remaining generators take over and no other slack is needed.

Contingencies with the same slack share one security analysis, so the number of analyses is the number of
different slacks plus one. Each analysis solves its own base case with its slack; the base case of the result is
the one with the slack of the load flow parameters. The `vm_basecase_deviation` of every contingency is the deviation
from that base case, so it matches the base case rows of the result and the
[result filter](result_filtering.md) reads one base case for all contingencies. An N-1 definition without a base
case has no such rows: a contingency with a slack of its own then keeps the deviation from the base case of its own
analysis.

The base case rows a contingency with a slack of its own is given, as a
[contingency without a result](#contingencies-without-a-result-of-powsybl) or for an
[untouched component](#other-synchronous-components), are the ones of its own analysis. They are the state with that
slack, so their deviation from the base case of the result can be above zero. Where the base case of the result has
no voltage, e.g. because it did not converge, the deviation is NaN.

## Contingencies without a result of powsybl

Powsybl leaves out a contingency that does not change the network, e.g. the outage of an element that is already
disconnected. By default such a contingency has no result rows and the status `NO_CALCULATION`, as described under
[contingency propagation](propagation.md#powsybl-contingency-propagation). With `fill_no_impact_contingencies` it gets
the base case rows and the status of the base case.

A contingency without elements other than the base case is never passed to powsybl. It always gets the base case
values, the voltage angle differences of the monitored switches included.

## Fewer bus results

Bus results are the largest part of a security analysis result. `bus_voltage_levels` sets the voltage levels
whose buses are reported in every contingency, in place of the ones the translation of the N-1 definition picks.
`bus_voltage_levels_by_contingency` adds voltage levels for single contingencies. They are reported in those
contingencies and in the base case, so the deviation of a voltage from its base case value is there. This holds for
a contingency in a later batch, one with a slack of its own and one without elements, which gets the base case rows
of its voltage levels. As for every bus result, a contingency reports a voltage level in another synchronous
component only as described under [other synchronous components](#other-synchronous-components).

A monitored bus has results only where its voltage level is reported. A monitored bus whose voltage level is in
neither option is logged with the warning `powsybl_monitored_bus_without_bus_voltage_level`.

## Voltage angle difference across a switch the contingency opens

A monitored switch that is closed in the base case and opened by a contingency gets a voltage angle difference in that
contingency. Each side is read at the busbar section it is still connected to with every switch of the contingency
open, see `map_va_diff_to_busbar_section_buses`. A side that reaches no busbar section, e.g. a feeder behind its only
breaker or a coupler side whose disconnector the contingency opens too, has no angle and the difference is empty.
