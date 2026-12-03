# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import numpy as np
import polars as pl
import pypowsybl
import pytest
from pypowsybl.loadflow import ComponentMode
from toop_engine_contingency_analysis.pypowsybl.contingency_analysis_powsybl import (
    run_contingency_analysis_powsybl,
    run_powsybl_analysis,
)
from toop_engine_contingency_analysis.pypowsybl.powsybl_helpers import (
    PowsyblAnalysisOptions,
    translate_nminus1_for_powsybl,
)
from toop_engine_contingency_analysis.pypowsybl.raw_results import (
    BRANCH_RESULT_SCHEMA,
    BUS_RESULT_SCHEMA,
    THREE_WINDINGS_RESULT_SCHEMA,
    RawSecurityResults,
    SynchronousComponents,
    fill_untouched_components,
    get_synchronous_components,
    resolve_slack_buses,
)
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_single_slack_parameters
from toop_engine_interfaces.loadflow_result_filter import (
    BranchLoadflowResultFilter,
    LoadflowResultFilter,
    NodeLoadflowResultFilter,
)
from toop_engine_interfaces.loadflow_results_polars import LoadflowResultsPolars
from toop_engine_interfaces.nminus1_definition import Contingency, GridElement, MonitoredElement, Nminus1Definition

ALL_COMPONENTS = pypowsybl.loadflow.Parameters(
    distributed_slack=False, component_mode=ComponentMode.ALL_CONNECTED, dc_use_transformer_ratio=True
)
SINGLE_SLACK = get_single_slack_parameters()


def _security(lf_params: pypowsybl.loadflow.Parameters) -> pypowsybl.security.Parameters:
    """The contingencies as they are defined, on one thread, with the given load flow parameters."""
    return pypowsybl.security.Parameters(
        load_flow_parameters=lf_params, provider_parameters={"threadCount": "1", "contingencyPropagation": "false"}
    )


def _run(
    net: pypowsybl.network.Network,
    definition: Nminus1Definition,
    lf_params: pypowsybl.loadflow.Parameters = SINGLE_SLACK,
    batch_size: int | None = None,
    result_filter: LoadflowResultFilter | None = None,
    **options: object,
) -> LoadflowResultsPolars:
    return run_contingency_analysis_powsybl(
        net,
        definition,
        job_id="j",
        timestep=0,
        polars=True,
        batch_size=batch_size,
        result_filter=result_filter,
        security_analysis_params=_security(lf_params),
        options=PowsyblAnalysisOptions(**options),
    )


def _definition(net: pypowsybl.network.Network, contingencies: list[Contingency]) -> Nminus1Definition:
    branches = [
        MonitoredElement(id=branch_id, name="", kind="branch", type=row.type)
        for branch_id, row in net.get_branches(attributes=["type"]).iterrows()
    ]
    buses = [
        MonitoredElement(id=bus_id, name="", kind="bus", type="BUS") for bus_id in net.get_bus_breaker_view_buses().index
    ]
    return Nminus1Definition(
        monitored_elements=[*branches, *buses],
        contingencies=[Contingency(id="BASECASE", elements=[]), *contingencies],
    )


def _outage(element_id: str, kind: str = "branch") -> Contingency:
    return Contingency(id=element_id, elements=[GridElement(id=element_id, name="", kind=kind, type=None)])


def _group(contingency_id: str, element_ids: list[str], kind: str = "branch") -> Contingency:
    return Contingency(
        id=contingency_id,
        elements=[GridElement(id=element_id, name="", kind=kind, type=None) for element_id in element_ids],
    )


def _branch_i(results: LoadflowResultsPolars, contingency: str) -> dict[tuple[str, int], float]:
    frame = results.branch_results.collect().filter(pl.col("contingency") == contingency)
    return {(row["element"], row["side"]): row["i"] for row in frame.iter_rows(named=True)}


def _vm(results: LoadflowResultsPolars, contingency: str) -> dict[str, float]:
    """The voltage of the buses that have one in *contingency*."""
    frame = results.node_results.collect().filter((pl.col("contingency") == contingency) & pl.col("vm").is_not_nan())
    return dict(frame.select("element", "vm").iter_rows())


def _statuses(results: LoadflowResultsPolars) -> dict[str, str]:
    return dict(results.converged.collect().select("contingency", "status").iter_rows())


def _island_ieee14() -> pypowsybl.network.Network:
    """IEEE 14 with buses 7 and 8 cut off from the rest: a second component, fed by the condenser at bus 8.

    The load at bus 7 gives the island a flow that an outage inside it changes.
    """
    net = pypowsybl.network.create_ieee14()
    net.disconnect("T4-7-1")
    net.disconnect("L7-9-1")
    net.create_loads(id="ISLAND_LOAD", voltage_level_id="VL7", bus_id="B7", p0=5.0, q0=1.0)
    return net


def test_run_contingency_analysis_powsybl_gives_the_base_case_values_when_a_contingency_is_empty() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [Contingency(id="nothing", elements=[]), _outage("L2-3-1")])

    res = _run(net, definition)

    assert _statuses(res) == {"BASECASE": "CONVERGED", "nothing": "CONVERGED", "L2-3-1": "CONVERGED"}
    assert _branch_i(res, "nothing") == _branch_i(res, "BASECASE")
    assert _branch_i(res, "L2-3-1") != _branch_i(res, "BASECASE")


def test_run_contingency_analysis_powsybl_has_no_calculation_when_a_contingency_has_no_impact() -> None:
    net = pypowsybl.network.create_ieee14()
    net.disconnect("L1-5-1")

    res = _run(net, _definition(net, [_outage("L1-5-1")]))

    assert _statuses(res)["L1-5-1"] == "NO_CALCULATION"


def test_run_contingency_analysis_powsybl_gives_the_base_case_values_when_no_impact_contingencies_are_filled() -> None:
    net = pypowsybl.network.create_ieee14()
    net.disconnect("L1-5-1")

    res = _run(net, _definition(net, [_outage("L1-5-1")]), fill_no_impact_contingencies=True)

    assert _statuses(res)["L1-5-1"] == "CONVERGED"
    base, outage = _branch_i(res, "BASECASE"), _branch_i(res, "L1-5-1")
    assert base.keys() == outage.keys()
    assert all(np.isclose(base[key], outage[key], equal_nan=True) for key in base)


def test_run_contingency_analysis_powsybl_gives_an_untouched_component_its_base_case_values() -> None:
    net = _island_ieee14()

    res = _run(net, _definition(net, [_outage("L2-3-1")]), ALL_COMPONENTS)

    base, outage = _vm(res, "BASECASE"), _vm(res, "L2-3-1")
    assert {bus: outage[bus] for bus in ("B7", "B8")} == pytest.approx({bus: base[bus] for bus in ("B7", "B8")})
    assert outage["B3"] != pytest.approx(base["B3"], abs=1e-6), "the main component is solved with the outage"


def test_run_contingency_analysis_powsybl_solves_a_contingency_inside_a_non_main_component() -> None:
    net = _island_ieee14()
    assert get_synchronous_components(net).branch["L7-8-1"] != 0
    definition = _definition(net, [_group("ISLAND_LOAD", ["ISLAND_LOAD"])])

    res = _run(net, definition, ALL_COMPONENTS)

    assert _statuses(res)["ISLAND_LOAD"] == "CONVERGED"
    base, outage = _branch_i(res, "BASECASE"), _branch_i(res, "ISLAND_LOAD")
    # The security analysis solves the island without its load: the line that fed it carries next to nothing
    assert base[("L7-8-1", 1)] > 100.0
    assert outage[("L7-8-1", 1)] < 1.0
    # The main component is untouched by this contingency, so its values are the base case ones
    main = [key for key in base if key[0] != "L7-8-1" and not np.isnan(base[key])]
    assert len(main) > 30
    assert {key: outage[key] for key in main} == pytest.approx({key: base[key] for key in main})


def test_run_contingency_analysis_powsybl_reports_nothing_for_what_a_contingency_cuts_off_in_its_component() -> None:
    net = _island_ieee14()

    res = _run(net, _definition(net, [_outage("L7-8-1")]), ALL_COMPONENTS)

    assert _statuses(res)["L7-8-1"] == "CONVERGED"
    base, outage = _vm(res, "BASECASE"), _vm(res, "L7-8-1")
    assert "B7" in base and "B7" not in outage, "bus 7 is lost with the line, it must not get its base case voltage"
    assert outage["B8"] == pytest.approx(base["B8"])
    assert outage["B3"] == pytest.approx(base["B3"])


def test_run_contingency_analysis_powsybl_fails_a_contingency_that_takes_the_only_source_of_its_component() -> None:
    net = _island_ieee14()

    res = _run(net, _definition(net, [_group("B8-G", ["B8-G"])]), ALL_COMPONENTS)

    # OpenLoadFlow cannot solve the island without its condenser, and the status of a contingency is one for all
    # components: the contingency has no values, in the main component neither
    assert _statuses(res)["B8-G"] == "SOLVER_FAILED"
    assert {"B3", "B7", "B8"} <= _vm(res, "BASECASE").keys()
    assert _vm(res, "B8-G") == {}


def test_run_contingency_analysis_powsybl_takes_a_bus_out_inside_a_non_main_component() -> None:
    net = _island_ieee14()

    res = _run(net, _definition(net, [_outage("B8", kind="bus")]), ALL_COMPONENTS)

    assert _statuses(res)["B8"] == "CONVERGED"
    base, outage = _vm(res, "BASECASE"), _vm(res, "B8")
    # Powsybl takes the branches off the bus: bus 7 is lost with the line, the main component is as in the base case
    assert "B7" in base and "B7" not in outage
    assert outage["B3"] == pytest.approx(base["B3"])
    connectivity = res.connectivity_result.collect().filter(pl.col("contingency") == "B8")
    assert sorted(connectivity["element"]) == ["ISLAND_LOAD", "L7-8-1"]


def test_run_contingency_analysis_powsybl_leaves_other_components_out_when_the_main_component_is_solved() -> None:
    net = _island_ieee14()

    res = _run(net, _definition(net, [_outage("L2-3-1")]), SINGLE_SLACK)

    for contingency in ("BASECASE", "L2-3-1"):
        assert _vm(res, contingency).keys() >= {"B3"}, contingency
        assert not {"B7", "B8"} & _vm(res, contingency).keys(), contingency


def test_run_contingency_analysis_powsybl_keeps_the_rows_the_analysis_reports_when_components_are_filled() -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    # An HVDC line changes both components it links, so the analysis reports both itself
    definition = _definition(net, [_group("HVDC1", ["HVDC1"]), _group("HVDC2", ["HVDC2"])])

    res = _run(net, definition, ALL_COMPONENTS)

    branches = res.branch_results.collect()
    assert branches.height == branches.unique(subset=["contingency", "element", "side"]).height
    assert set(branches.filter(pl.col("element") == "TWT")["contingency"]) == {"BASECASE", "HVDC1", "HVDC2"}


def test_run_contingency_analysis_powsybl_raises_when_a_slack_by_contingency_is_given_for_dc() -> None:
    net = _island_ieee14()
    with pytest.raises(ValueError, match="method='ac'"):
        run_contingency_analysis_powsybl(
            net,
            _definition(net, [_outage("L2-3-1")]),
            job_id="j",
            timestep=0,
            method="dc",
            polars=True,
            options=PowsyblAnalysisOptions(slack_by_contingency={"L2-3-1": ["B8-G"]}),
        )


def test_run_contingency_analysis_powsybl_solves_a_contingency_with_its_own_slack() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [_outage("L2-3-1")])
    lf_params = pypowsybl.loadflow.Parameters(distributed_slack=False, dc_use_transformer_ratio=True, read_slack_bus=False)

    default = _run(net, definition, lf_params)
    moved = _run(net, definition, lf_params, slack_by_contingency={"L2-3-1": ["B8-G"]})
    reference_params = pypowsybl.loadflow.Parameters(
        distributed_slack=False,
        dc_use_transformer_ratio=True,
        read_slack_bus=False,
        provider_parameters={"slackBusSelectionMode": "NAME", "slackBusesIds": net.get_generators().loc["B8-G", "bus_id"]},
    )
    reference = _run(net, definition, reference_params)

    assert _branch_i(moved, "BASECASE") == pytest.approx(_branch_i(default, "BASECASE"), nan_ok=True)
    assert _branch_i(moved, "L2-3-1") == pytest.approx(_branch_i(reference, "L2-3-1"), nan_ok=True)
    assert _branch_i(moved, "L2-3-1") != pytest.approx(_branch_i(default, "L2-3-1"), nan_ok=True)


def test_run_contingency_analysis_powsybl_takes_a_bus_breaker_bus_as_slack_of_a_contingency() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [_outage("L2-3-1")])
    lf_params = pypowsybl.loadflow.Parameters(distributed_slack=False, dc_use_transformer_ratio=True, read_slack_bus=False)

    def currents(slack_id: str) -> dict[tuple[str, int], float]:
        res = _run(net, definition, lf_params, slack_by_contingency={"L2-3-1": [slack_id]})
        assert _statuses(res)["L2-3-1"] == "CONVERGED"
        return _branch_i(res, "L2-3-1")

    assert currents("B8") == pytest.approx(currents("B8-G"), nan_ok=True)


def test_run_contingency_analysis_powsybl_filters_the_results_of_every_slack() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [_outage("L2-3-1"), _outage("L6-13-1")])
    lf_params = pypowsybl.loadflow.Parameters(distributed_slack=False, dc_use_transformer_ratio=True, read_slack_bus=False)

    res = _run(net, definition, lf_params, slack_by_contingency={"L2-3-1": ["B8-G"]})

    assert _statuses(res) == {"BASECASE": "CONVERGED", "L2-3-1": "CONVERGED", "L6-13-1": "CONVERGED"}
    branches = res.branch_results.collect()
    assert set(branches["contingency"]) == {"BASECASE", "L2-3-1", "L6-13-1"}
    assert branches.height == branches.unique(subset=["contingency", "element", "side"]).height


def test_run_contingency_analysis_powsybl_reads_the_deviation_of_another_slack_against_the_base_case_of_the_result() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [_outage("L2-3-1"), _outage("L6-13-1")])
    lf_params = pypowsybl.loadflow.Parameters(distributed_slack=False, dc_use_transformer_ratio=True, read_slack_bus=False)

    res = _run(net, definition, lf_params, slack_by_contingency={"L2-3-1": ["B8-G"]})

    nodes = res.node_results.collect().filter(pl.col("vm").is_not_nan())
    base = _vm(res, "BASECASE")
    for contingency in ("L2-3-1", "L6-13-1"):
        rows = nodes.filter(pl.col("contingency") == contingency)
        assert rows.height == 14, contingency
        expected = {
            element: abs(vm - base[element]) / base[element] * 100.0 for element, vm in _vm(res, contingency).items()
        }
        assert dict(rows.select("element", "vm_basecase_deviation").iter_rows()) == pytest.approx(expected, abs=1e-9)


def test_run_contingency_analysis_powsybl_keeps_the_deviation_of_another_slack_when_there_is_no_base_case() -> None:
    net = pypowsybl.network.create_ieee14()
    with_base_case = _definition(net, [_outage("L2-3-1")])
    without_base_case = with_base_case.model_copy(update={"contingencies": with_base_case.contingencies[1:]})
    lf_params = pypowsybl.loadflow.Parameters(distributed_slack=False, dc_use_transformer_ratio=True, read_slack_bus=False)
    moved_params = pypowsybl.loadflow.Parameters(
        distributed_slack=False,
        dc_use_transformer_ratio=True,
        read_slack_bus=False,
        provider_parameters={"slackBusSelectionMode": "NAME", "slackBusesIds": net.get_generators().loc["B8-G", "bus_id"]},
    )

    def deviations(res: LoadflowResultsPolars) -> dict[str, float]:
        nodes = res.node_results.collect().filter(pl.col("vm").is_not_nan())
        assert set(nodes["contingency"]) == {"L2-3-1"}
        return dict(nodes.select("element", "vm_basecase_deviation").iter_rows())

    res = _run(net, without_base_case, lf_params, slack_by_contingency={"L2-3-1": ["B8-G"]})

    # The deviation from the base case of the analysis with that slack, as there is no base case in the result
    expected = deviations(_run(net, without_base_case, moved_params))
    assert len(expected) == 14
    assert deviations(res) == pytest.approx(expected, abs=1e-9)


def test_run_contingency_analysis_powsybl_filters_another_slack_by_the_deviation_from_the_base_case_of_the_result() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [_outage("L2-3-1")])
    lf_params = pypowsybl.loadflow.Parameters(distributed_slack=False, dc_use_transformer_ratio=True, read_slack_bus=False)
    options = {"slack_by_contingency": {"L2-3-1": ["B8-G"]}}
    unfiltered = _run(net, definition, lf_params, **options).node_results.collect().filter(pl.col("vm").is_not_nan())
    outage = unfiltered.filter(pl.col("contingency") == "L2-3-1").sort("vm_basecase_deviation")
    # A threshold between two deviations that are read against the base case of the result
    threshold = (outage["vm_basecase_deviation"][-1] + outage["vm_basecase_deviation"][-2]) / 2
    result_filter = LoadflowResultFilter(
        branch_filters=BranchLoadflowResultFilter(),
        node_filters=NodeLoadflowResultFilter(vm_loading_above=10.0, vm_basecase_deviation_above=threshold),
    )

    res = _run(net, definition, lf_params, result_filter=result_filter, **options)

    kept = res.node_results.collect().filter((pl.col("contingency") == "L2-3-1") & pl.col("vm").is_not_nan())
    assert kept["element"].to_list() == [outage["element"][-1]]
    assert kept["vm_basecase_deviation"].to_list() == pytest.approx([outage["vm_basecase_deviation"][-1]])


def test_resolve_slack_buses_returns_the_bus_of_an_injection_and_of_a_bus_breaker_bus() -> None:
    net = pypowsybl.network.create_ieee14()

    assert resolve_slack_buses(net, ["B8-G", "B8", "VL3_0", "unknown"]) == ["VL8_0", "VL3_0"]


def test_get_synchronous_components_gives_the_components_an_outage_changes() -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()

    components = get_synchronous_components(net)

    assert components.branch == {"LINE_S2S3": 0, "LINE_S3S4": 0, "TWT": 1}
    assert components.bus["S1VL2_BBS1"] == 1 and components.bus["S3VL1_BBS"] == 0
    # A generator and a retained breaker change their own component, an HVDC line both it links, and a disconnector
    # (not retained, so without bus breaker buses of its own) the components of its voltage level
    assert components.touched_by(["GH1"]) == {1}
    assert components.touched_by(["S1VL2_COUPLER"]) == {1}
    assert components.touched_by(["S1VL2_BBS1_COUPLER_DISCONNECTOR"]) == {1}
    assert components.touched_by(["HVDC1"]) == {0, 1}
    assert components.touched_by(["LINE_S2S3", "GH1"]) == {0, 1}
    assert components.touched_by(["unknown"]) == set()


def _raw(bus_rows: list[tuple[str, str, float]], branch_rows: list[tuple[str, str, float]]) -> RawSecurityResults:
    bus = pl.DataFrame(bus_rows, schema=["contingency_id", "bus_id", "v_mag"], orient="row")
    branch = pl.DataFrame(branch_rows, schema=["contingency_id", "branch_id", "p1"], orient="row")

    def conform(frame: pl.DataFrame, schema: dict) -> pl.LazyFrame:
        missing = [pl.lit(None, dtype=dtype).alias(name) for name, dtype in schema.items() if name not in frame.columns]
        return frame.with_columns(missing).select(list(schema)).cast(schema).lazy()

    return RawSecurityResults(
        conform(bus, BUS_RESULT_SCHEMA),
        conform(branch, BRANCH_RESULT_SCHEMA),
        pl.LazyFrame(schema=THREE_WINDINGS_RESULT_SCHEMA),
    )


def test_fill_untouched_components_copies_the_base_case_rows_of_the_components_without_an_outaged_element() -> None:
    components = SynchronousComponents(
        bus={"main_bus": 0, "island_bus": 1, "lost_bus": 1},
        branch={"main_line": 0, "island_line": 1},
        three_windings_transformer={},
        element={"main_line": frozenset({0}), "island_line": frozenset({1}), "link": frozenset({0, 1})},
    )
    raw = _raw(
        bus_rows=[
            ("", "main_bus", 1.0),
            ("", "island_bus", 2.0),
            ("", "lost_bus", 3.0),
            ("in_main", "main_bus", 1.5),
            ("in_island", "island_bus", 2.5),
            ("link", "main_bus", 1.7),
        ],
        branch_rows=[("", "main_line", 10.0), ("", "island_line", 20.0), ("in_island", "island_line", 0.0)],
    )

    filled = fill_untouched_components(
        raw, {"in_main": ["main_line"], "in_island": ["island_line"], "link": ["link"]}, components
    )

    buses = {(c, b): v for c, b, v in filled.bus_results.select("contingency_id", "bus_id", "v_mag").collect().iter_rows()}
    assert buses == {
        ("", "main_bus"): 1.0,
        ("", "island_bus"): 2.0,
        ("", "lost_bus"): 3.0,
        ("in_main", "main_bus"): 1.5,
        ("in_main", "island_bus"): 2.0,
        ("in_main", "lost_bus"): 3.0,
        # The island is the component of the outage: the bus without a row there was lost, it gets no base case row
        ("in_island", "island_bus"): 2.5,
        ("in_island", "main_bus"): 1.0,
        # The link changes both components, so nothing is copied
        ("link", "main_bus"): 1.7,
    }
    branches = filled.branch_results.select("contingency_id", "branch_id", "p1").collect()
    assert sorted(branches.filter(pl.col("contingency_id") == "in_main").select("branch_id", "p1").rows()) == [
        ("island_line", 20.0)
    ]
    assert sorted(branches.filter(pl.col("contingency_id") == "in_island").select("branch_id", "p1").rows()) == [
        ("island_line", 0.0),
        ("main_line", 10.0),
    ]


def _switch_definition(switch_ids: list[str], contingencies: list[Contingency]) -> Nminus1Definition:
    return Nminus1Definition(
        monitored_elements=[MonitoredElement(id=switch, name="", kind="switch", type="SWITCH") for switch in switch_ids],
        contingencies=[Contingency(id="BASECASE", elements=[]), *contingencies],
    )


def _va_diff(results: LoadflowResultsPolars, contingency: str, switch_id: str) -> float | None:
    rows = results.va_diff_results.collect().filter(
        (pl.col("contingency") == contingency) & (pl.col("element") == switch_id)
    )
    assert rows.height == 1
    return rows["va_diff"][0]


@pytest.mark.parametrize("breaker", ["S1VL1_LD1_BREAKER", "S3VL1_LINES2S3_BREAKER"])
def test_run_contingency_analysis_powsybl_has_no_angle_through_a_monitored_switch_its_contingency_opens(
    breaker: str,
) -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()

    res = _run(net, _switch_definition([breaker], [_group("open", [breaker], kind="switch")]))

    va_diff = res.va_diff_results.collect()
    assert va_diff.filter(pl.col("contingency") == "BASECASE").height == 0, "the switch is closed in the base case"
    # The feeder side reaches no busbar section without the breaker, so there is no angle to read for it. Mapped
    # through the breaker itself, both sides would be one bus and the difference exactly 0.
    angle = _va_diff(res, "open", breaker)
    assert angle is None or np.isnan(angle)


def test_run_contingency_analysis_powsybl_has_no_angle_across_a_coupler_that_splits_the_grid() -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    coupler = "S1VL2_COUPLER"

    res = _run(net, _switch_definition([coupler], [_group("open", [coupler], kind="switch")]))

    # One of the two busbars is cut off with the coupler, so it has no angle
    angle = _va_diff(res, "open", coupler)
    assert angle is None or np.isnan(angle)


def test_run_contingency_analysis_powsybl_has_no_angle_between_two_components_when_components_are_filled() -> None:
    net = pypowsybl.network.create_ieee14()
    # A breaker between bus 4 and bus 7, open: its two sides are in different synchronous components
    net.disconnect("T4-7-1")
    net.disconnect("L7-9-1")
    net.create_buses(id="B4_TIE", voltage_level_id="VL4")
    net.create_switches(id="TIE", voltage_level_id="VL4", bus1_id="B4", bus2_id="B4_TIE", kind="BREAKER", open=True)
    net.create_lines(
        id="L_TIE", voltage_level1_id="VL4", bus1_id="B4_TIE", voltage_level2_id="VL7", bus2_id="B7", r=0.1, x=1.0
    )
    components = get_synchronous_components(net)
    assert components.bus["B4"] == 0 and components.bus["B4_TIE"] == components.bus["B7"] != 0
    definition = _switch_definition(["TIE"], [_outage("L2-3-1")])

    res = _run(net, definition, ALL_COMPONENTS)

    for contingency in ("BASECASE", "L2-3-1"):
        angle = _va_diff(res, contingency, "TIE")
        assert angle is None or np.isnan(angle), "each component has its own angle reference"


@pytest.mark.parametrize("also_retained", [False, True])
def test_run_contingency_analysis_powsybl_opens_a_monitored_switch_that_is_not_retained(also_retained: bool) -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    disconnector = "S1VL2_BBS1_GH1_DISCONNECTOR"
    switches = [disconnector, *(["S1VL2_GH1_BREAKER"] if also_retained else [])]

    res = _run(net, _switch_definition(switches, [_group("open", switches, kind="switch")]))

    assert _statuses(res)["open"] == "CONVERGED"
    angle = _va_diff(res, "open", disconnector)
    assert angle is None or np.isnan(angle), "the two sides are one bus breaker bus"


def test_run_contingency_analysis_powsybl_reports_the_base_case_deviation_of_bus_voltage_levels_by_contingency() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [_outage("L2-3-1"), _outage("L6-13-1")])

    res = _run(
        net,
        definition,
        bus_voltage_levels=["VL1", "VL2", "VL3"],
        bus_voltage_levels_by_contingency={"L2-3-1": ["VL12", "VL13", "VL14"]},
    )

    nodes = res.node_results.collect().filter(pl.col("element").is_in(["B12", "B13", "B14"]) & pl.col("vm").is_not_nan())
    assert set(nodes["contingency"]) == {"BASECASE", "L2-3-1"}, "the other contingency does not report them"
    deviations = dict(nodes.filter(pl.col("contingency") == "L2-3-1").select("element", "vm_basecase_deviation").iter_rows())
    assert len(deviations) == 3
    assert not any(value is None or np.isnan(value) for value in deviations.values())


def test_run_contingency_analysis_powsybl_gives_an_empty_contingency_its_bus_voltage_levels() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [Contingency(id="nothing", elements=[]), _outage("L2-3-1")])

    res = _run(
        net, definition, bus_voltage_levels=["VL1", "VL2", "VL3"], bus_voltage_levels_by_contingency={"nothing": ["VL12"]}
    )

    nodes = res.node_results.collect().filter((pl.col("element") == "B12") & pl.col("vm").is_not_nan())
    by_contingency = dict(nodes.select("contingency", "vm").iter_rows())
    assert set(by_contingency) == {"BASECASE", "nothing"}
    assert by_contingency["nothing"] == pytest.approx(by_contingency["BASECASE"])
    assert dict(nodes.select("contingency", "vm_basecase_deviation").iter_rows())["nothing"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "run_options",
    [{"batch_size": 1}, {"slack_by_contingency": {"L6-13-1": ["B8-G"]}}],
    ids=["later_batch", "other_slack"],
)
def test_run_contingency_analysis_powsybl_reports_the_base_case_of_bus_voltage_levels_of_every_security_analysis(
    run_options: dict,
) -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [_outage("L2-3-1"), _outage("L6-13-1")])
    lf_params = pypowsybl.loadflow.Parameters(distributed_slack=False, dc_use_transformer_ratio=True, read_slack_bus=False)

    res = _run(
        net,
        definition,
        lf_params,
        bus_voltage_levels=["VL1", "VL2", "VL3"],
        bus_voltage_levels_by_contingency={"L6-13-1": ["VL12"]},
        **run_options,
    )

    nodes = res.node_results.collect().filter((pl.col("element") == "B12") & pl.col("vm").is_not_nan())
    vm = dict(nodes.select("contingency", "vm").iter_rows())
    assert set(vm) == {"BASECASE", "L6-13-1"}
    deviation = dict(nodes.select("contingency", "vm_basecase_deviation").iter_rows())["L6-13-1"]
    assert deviation == pytest.approx(abs(vm["L6-13-1"] - vm["BASECASE"]) / vm["BASECASE"] * 100.0, abs=1e-9)
    assert deviation > 0.0


def test_run_powsybl_analysis_reports_only_its_own_bus_voltage_levels_when_it_has_no_base_case_of_the_result() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = _definition(net, [_outage("L2-3-1"), _outage("L6-13-1")])
    options = PowsyblAnalysisOptions(
        bus_voltage_levels=["VL1"], bus_voltage_levels_by_contingency={"L2-3-1": ["VL12"], "L6-13-1": ["VL13"]}
    )
    translated = translate_nminus1_for_powsybl(definition, net, options=options)
    later_batch = translated.model_copy(update={"contingencies": [translated.contingencies[2]]})
    assert [contingency.id for contingency in later_batch.contingencies] == ["L6-13-1"]

    result, _ = run_powsybl_analysis(net, later_batch, _security(SINGLE_SLACK), "ac")

    buses = result.bus_results.reset_index()
    assert set(buses.loc[buses["contingency_id"] == "", "voltage_level_id"]) == {"VL1", "VL13"}


def test_run_contingency_analysis_powsybl_fills_a_voltage_level_of_one_contingency_only_in_that_contingency() -> None:
    net = _island_ieee14()
    # Line 12-13 is out of service, so its outage has no impact and gets the base case rows
    net.disconnect("L12-13-1")
    definition = _definition(net, [_outage("L2-3-1"), _outage("L6-13-1"), _outage("L12-13-1")])

    res = _run(
        net,
        definition,
        ALL_COMPONENTS,
        fill_no_impact_contingencies=True,
        bus_voltage_levels=["VL1", "VL2", "VL3", "VL7"],
        bus_voltage_levels_by_contingency={"L2-3-1": ["VL8"]},
    )

    assert set(_statuses(res).values()) == {"CONVERGED"}
    nodes = res.node_results.collect().filter(pl.col("vm").is_not_nan())
    # Buses 7 and 8 are the other component: every contingency gets bus 7, only the one that asks for it bus 8
    assert set(nodes.filter(pl.col("element") == "B7")["contingency"]) == {"BASECASE", "L2-3-1", "L6-13-1", "L12-13-1"}
    assert set(nodes.filter(pl.col("element") == "B8")["contingency"]) == {"BASECASE", "L2-3-1"}


def test_run_contingency_analysis_powsybl_gives_an_empty_contingency_the_base_case_angle_differences() -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    coupler = "S1VL2_COUPLER"
    net.update_switches(id=coupler, open=True)
    definition = _switch_definition([coupler], [Contingency(id="nothing", elements=[]), _group("LINE_S3S4", ["LINE_S3S4"])])

    res = _run(net, definition)

    va_diff = res.va_diff_results.collect().filter(pl.col("element") == coupler)
    by_contingency = dict(va_diff.select("contingency", "va_diff").iter_rows())
    assert set(by_contingency) == {"BASECASE", "nothing", "LINE_S3S4"}
    assert by_contingency["nothing"] == pytest.approx(by_contingency["BASECASE"], nan_ok=True)
