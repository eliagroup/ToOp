# Contingency analysis from the powsybl limit violation table

`run_contingency_analysis_powsybl_violation_table` in `toop_engine_contingency_analysis.pypowsybl_limit_table`
is the successor of `run_contingency_analysis_powsybl`. It runs the same powsybl security analysis, but it
reads the limit violation table instead of monitoring elements.

It does not replace the monitored element runner everywhere: the table only holds the elements beyond a limit, so
whatever needs the flows of every monitored branch for every contingency keeps `run_contingency_analysis_powsybl`.
That is the importer, which derives the artificial limits from the worst N-1 current of every branch, and the
validation of the DC solver against the full N-1 flow matrix.

## Limit violations

The violation table of powsybl is returned as it is, split in three fields of `LoadflowResults` and
`LoadflowResultsPolars`, all following `LimitViolationSchema` (indexed by `timestep`, `contingency`, `element`,
`side`, `limit_type` and `limit_name` in pandas):

- `branch_violations`: the `CURRENT`, `ACTIVE_POWER` and `APPARENT_POWER` violations of branch sides,
- `va_diff_violations`: the `LOW_VOLTAGE_ANGLE` and `HIGH_VOLTAGE_ANGLE` violations, keyed by the voltage angle
  limits defined on the network (see [voltage angle limits](#voltage-angle-limits)),
- `node_violations`: every other violation, e.g. `LOW_VOLTAGE` and `HIGH_VOLTAGE` keyed by voltage level.

The base case violations are in these tables as well, next to the monitored base case results.

### Voltage angle limits

The runner does not change the network, so the voltage angle limits have to be on it before the run. The
preprocessing step `add_voltage_angle_limits(net, limit_by_nominal_v)` of
`toop_engine_grid_helpers.powsybl.voltage_angle_limits` adds one limit per busbar pair whose
[reclosing angle](../glossary.md#reclosing-angle-voltage-angle-limit) matters in the current switching state:

- an open breaker with a busbar on both sides, e.g. a coupler, gives the pair of its two busbars;
- the breakers around an [outage group](../glossary.md#outage-group) with at least one open breaker give one pair for
  every two of their busbars. A line open at both ends gives the pair of its two stations, a line with a tee point
  three pairs.

The id of a limit names what closing the breakers reconnects. The branch of a breaker is the single branch on its side
towards the outage group:

| Pair | Id | Example |
| ---- | -- | ------- |
| breaker with a busbar on both sides | `va_<breaker>` | `va_VL1_BREAKER` |
| the two breakers of one branch | `va_<branch>` | `va_L1` |
| breakers of different branches of one outage group | `va_<branch>__<branch>`, sorted | `va_L8__L9` |
| breaker without a single branch behind it, e.g. in the middle of a coupler with two breakers | `va_<from_breaker>__<to_breaker>` | `va_NL_1_COUPLER_BREAKER_1__NL_1_COUPLER_BREAKER_2` |

Pairs whose ids would collide, e.g. the breakers of a breaker-and-a-half scheme on one line, all get the breaker form
`va_<from_breaker>__<to_breaker>`.


An open coupler gives one pair across the breaker:

```text
     busbar 1 ◄··········· va_CPL ···········► busbar 2
   ══════╤══════                            ══════╤══════
         │                                        │
         │                CPL                     │
         │               ┌───┐                    │
         └───────────────┤   ├────────────────────┘
                         └───┘
```

A line open at both ends gives one pair across its outage group:

```text
     busbar, station 1 ◄······················ va_LINE ······················► busbar, station 2
   ═════════╤═════════                                                      ═════════╤═════════
            │                                                                        │
          ┌─┴─┐                                                                    ┌─┴─┐
          │   │ BRK1                                                               │   │ BRK2
          └─┬─┘                                                                    └─┬─┘
            │                                   LINE                                 │
            └────────────────────────────────────────────────────────────────────────┘
```

A line open at one end only is the same outage group: its live far end does not change the pair, because the pair is
taken between the busbars on the busbar side of each breaker, not at the line end, which powsybl does not compute.

The tee point in `VL_2W_MV_HV_MV_INT` of the test grid `create_complex_grid_with_tee_point` joins three legs without
breakers of their own. With `L82_BREAKER` open, the outage group behind it reaches the breakers of all three legs:

```text
    VL_2W_MV_HV_MV, 110 kV                                          VL_2W_MV_HV_HV, 380 kV
     busbar 1_1                busbar 2_1                            busbar 1_2
   ═════╤═════               ═════╤═════                           ═════╤═════
        │                         │                                     │
      ┌─┴─┐                     ┌─┴─┐                                 ┌─┴─┐
   A  │   │ L82_BREAKER      B  │███│ L92_BREAKER                  C  │███│ 2W_MV_HV_11_BREAKER
      └─┬─┘                     └─┬─┘                                 └─┬─┘
        │                         │                                    (O)
        │ L8                      │ L9                                 (O) 2W_MV_HV_1
        │                         │                                     │
        └─────────────────────────●─────────────────────────────────────┘
                     tee point VL_2W_MV_HV_MV_INT, no breakers
```

Every two of the busbars facing A, B and C form a pair. With `limit_by_nominal_v={0.0: 60.0, 300.0: 30.0}` a pair
with the 380 kV busbar gets the stricter 30 degrees:

| Id | From busbar | To busbar | Limit |
| -- | ----------- | --------- | ----- |
| `va_L8__L9` | A: busbar 1_1, 110 kV | B: busbar 2_1, 110 kV | ±60° |
| `va_2W_MV_HV_1__L8` | C: busbar 1_2, 380 kV | A: busbar 1_1, 110 kV | ±30° |
| `va_2W_MV_HV_1__L9` | C: busbar 1_2, 380 kV | B: busbar 2_1, 110 kV | ±30° |

The busbars 1_1 and 2_1 are coupled in this grid, so the pair A-B shows no angle and no violation until the coupler
opens. The pair B-C is the angle across the live tee point.


Breakers that are not retained in node-breaker voltage levels would otherwise be merged away in the bus-breaker view.
An outage group extends over lines, tie lines and two-winding transformers without a phase tap changer; phase shifters
and three-winding transformers end it. The busbar of a breaker side is the busbar section it reaches through closed
disconnectors, retained or not; an open disconnector cuts the side off and its breaker gets no pair. On bus-breaker
voltage levels every bus is a busbar, represented by an element on it. A pair whose busbars are currently coupled shows no angle and no violation.

`limit_by_nominal_v` maps the lower bound of each voltage band in kV to its limit in degrees, e.g.
`{0.0: 60.0, 300.0: 30.0}`. A pair gets the stricter limit of its two busbars as a window from `-limit` to `+limit`,
and no limit if one busbar lies below the lowest band. `get_voltage_angle_limit_pairs(net)` returns the pairs without
adding them. Powsybl cannot remove voltage angle limits, so add them to a copy of the network if its switching state
changes afterwards.

## Monitored elements

The monitored elements of the N-1 definition are translated exactly like for `run_contingency_analysis_powsybl`.
They are monitored for the base case only, so the base case branch, node and regulating element results and the
branch limits of both runners match.

Powsybl reports the violations of every element with limits. They are reduced to the monitored elements:

| Table | Kept |
| ----- | ---- |
| `branch_violations` | the monitored lines, tie lines, two and three winding transformers |
| `node_violations` | the voltage levels holding at least one monitored bus |
| `va_diff_violations` | all, they come from angle limits defined on the network on purpose |

Apart from that, no row is converted or dropped. A violation of a temporary limit carries that limit. A `loading`
column is added, with a magnitude of 1 at the violated limit:

| Limit type                               | `loading`                                                 |
| ---------------------------------------- | --------------------------------------------------------- |
| `CURRENT`, `ACTIVE_POWER`, `APPARENT_POWER` | `abs(value) / limit`, against the reported limit, which may be temporary |
| `HIGH_VOLTAGE`                           | `(value - nominal_v) / (limit - nominal_v)`, like `vm_loading` |
| `LOW_VOLTAGE`                            | `(value - nominal_v) / (nominal_v - limit)`, negative      |
| `LOW_VOLTAGE_ANGLE`, `HIGH_VOLTAGE_ANGLE` | `value / limit`                                          |

Other limit types have no loading.
`side` keeps the powsybl naming: `ONE`, `TWO` or `THREE` for branch sides, empty for voltage and angle
violations.
Pre-contingency violations carry the base case id. If the N-1 definition has no base case, they are dropped
like the base case rows of the other tables.

## Metrics

`compute_metrics` takes the N-0 metrics from the monitored base case, like for `run_contingency_analysis_powsybl`.
The N-1 branch metrics come from the `CURRENT` violations of `branch_violations` if the results have a violation
table, see `LoadflowResultsPolars.uses_limit_violations` and `get_branch_results_for_metrics`. The monitored runner leaves the table `None`,
the violation runner always sets it, so an empty table means no N-1 overload.

A branch side is reported once its current exceeds its lowest limit times the limit reduction. The artificial limits
are temporary current limits below the permanent limit, so every overload against the permanent or an artificial limit
is in the table. The loading is computed from the reported current against each limit of `branch_limits`.

| N-1 metric | From the violation table |
| ---------- | ------------------------ |
| `overload_current_*`, `critical_branch_count_*` | same as the monitored run |
| `max_flow_*` | same as the monitored run if a branch is reported, 0.0 otherwise, like for a result filter |
| `max_va_diff_n_1`, `critical_va_diff_count_n_1`, `voltage_jump_count_n_1` | `None`, the table has no angle differences of the monitored switches and no voltages within the limits |

Powsybl reports an N-1 violation that already exists in N-0 only if it grew by more than the flow threshold of the
increased violation parameters, i.e. if `post > pre * (1 + threshold)`. `get_default_security_analysis_parameters`
sets the flow threshold to -1, so every N-1 flow violation is reported, also one that is equal to or lower than in N-0.
A negative threshold is outside of the range powsybl documents (positive), but it is not validated. With a threshold of
0 or more, an element overloaded in N-0 that no contingency increases has no N-1 violation, so its N-1 overload is
missing from the metrics. Powsybl's own default is 0.1.

A contingency that changes nothing, e.g. the outage of a busbar section nothing is connected to, gets no result
from powsybl once the contingency is propagated. It is `NO_CALCULATION` in the convergence table and has no
violations, like in the monitored element runner.

## Connectivity

Both powsybl runners fill `connectivity_result` (`ConnectivityResultSchema`) from the `disconnected_elements` powsybl
returns for each contingency: the outaged elements, the elements tripped to isolate them and the elements of any island
cut off. One row per contingency and element.

- `outage_group_id` is the contingency id. Powsybl has no outage groups and does not tell which disconnected element
  belongs to which island, so contingencies that cut off the same island get different ids, and a contingency with
  several elements has one group holding all of its islands.
- The base case and contingencies without a powsybl result (`NO_CALCULATION`) have no rows.
- The table has no timestep column. `select_timestep_polars` keeps it as it is.

Both list what powsybl tripped when propagating the contingency, see [propagation](propagation.md).

## Parameters

The function sets no defaults and does not modify the network or the parameters it is given. The caller owns the
`pypowsybl.security.Parameters`, `get_default_security_analysis_parameters` builds a set that suits both runners. Both
runners run the contingencies and the provider parameter `contingencyPropagation` as given, see
[propagation](propagation.md). The one difference is the slack:

| | `run_contingency_analysis_powsybl_violation_table` | `run_contingency_analysis_powsybl` |
| - | - | - |
| distributed slack | used as given | switched off for DC |

The slack matters for DC: with a distributed slack, powsybl redistributes the injection a contingency loses over
the remaining generators. The monitored element runner and the DC solver distribute the slack in N-0 only and leave
the lost injection to the slack bus. A caller that wants the same for the violation table has to bake the N-0 slack
into the network and pass parameters without a distributed slack, as `PowsyblRunner` does for its DC loadflows.

`current_limit_reduction` scales the permanent and temporary current limits for the detection, so 0.8 reports every
branch side loaded above 80 % of one of its limits. Powsybl does not reduce the limits of tie lines: they are only reported above 100 %,
which leaves the overload metrics unchanged but drops their near-overloads. `branch_limit_cache` takes the prepared branch limits of
`build_branch_limit_cache`, which saves preparing them again for every run on the same network and monitored
branches. A stale cache is ignored.

## In the optimizer

`ACGAParameters.use_limit_violations` (default `False`) switches the loadflows of the AC optimizer to the violation
table. It is passed to `PowsyblRunner(use_limit_violations=True)`, whose N-1 loadflows, AC and DC, then come from
`run_contingency_analysis_powsybl_violation_table`. A caller of the runner
that needs the full N-1 flows, like `validate_loadflow_results`, uses a runner without it.

The AC optimizer measures the fitness and the overload acceptance with the N-1 overload current and ranks the worst
contingencies by current, with or without it, so both runners give the same measure. The initial loadflow of the
importer still comes from the monitored element runner. The voltage
jump and angle difference rejections cannot be checked: `enable_critical_voltage_rejection` is skipped, with one
warning when the optimization starts. Of `ACGAParameters.result_filter`, only `branch_filters.loading_above` is used,
as the current limit reduction.

## Using it

```python
import pypowsybl
from toop_engine_contingency_analysis.pypowsybl_limit_table import run_contingency_analysis_powsybl_violation_table
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters, get_increased_violations_parameters

results = run_contingency_analysis_powsybl_violation_table(
    net,
    n_minus_1_definition,
    job_id="job",
    timestep=0,
    security_analysis_params=pypowsybl.security.Parameters(
        load_flow_parameters=get_cgmes_distributed_slack_parameters(),
        increased_violations_parameters=get_increased_violations_parameters(),
    ),
    current_limit_reduction=0.8,
    method="ac",
    polars=True,
    branch_limit_cache=None,  # optional, see build_branch_limit_cache
)
results.branch_violations.collect()
```

For the lower level calls, `create_powsybl_analysis_limit_table` builds the security analysis from a
`PowsyblLimitTableDefinition` (see `translate_nminus1_for_limit_table`), and `run_powsybl_analysis_limit_table`
runs it. The run returns the native result handle wrapped in `SecurityAnalysisResultPolars`, whose accessors
read each table as a polars lazy frame. The pypowsybl result
wrapper is bypassed on purpose: it builds a pandas multi-index of the violation table in its constructor. This uses
the private `_pypowsybl` bindings, so it is the place to look first after a pypowsybl upgrade.
