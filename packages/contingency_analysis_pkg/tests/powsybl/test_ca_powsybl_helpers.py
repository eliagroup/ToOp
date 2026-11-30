# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import numpy as np
import pandas as pd
import polars as pl
import pypowsybl
import pytest
import structlog
from toop_engine_contingency_analysis.pypowsybl import (
    PowsyblAnalysisOptions,
    PowsyblContingency,
    PowsyblMonitoredElements,
    PowsyblNMinus1Definition,
    add_name_column,
    build_branch_limit_cache,
    convert_powsybl_status,
    get_blank_va_diff,
    get_blank_va_diff_with_buses,
    get_branch_results,
    get_busbar_bus_breaker_buses,
    get_busbar_propagation_map,
    get_convergence_result_df,
    get_full_nminus1_definition_powsybl,
    get_node_results,
    get_regulating_element_results,
    get_va_diff_results,
    powsybl_helpers,
    prepare_branch_limits,
    propagate_busbar_contingencies,
    translate_contingency_to_powsybl,
    translate_monitored_elements_to_powsybl,
    translate_nminus1_components_for_powsybl,
    translate_nminus1_for_powsybl,
    update_basename,
    validate_powsybl_id_type,
)
from toop_engine_contingency_analysis.pypowsybl.powsybl_helpers import (
    BRANCH_LIMIT_NAMES,
    _get_bus_contingency_expansions,
)
from toop_engine_contingency_analysis.pypowsybl.powsybl_helpers_polars import get_monitored_branch_limits_polars
from toop_engine_grid_helpers.powsybl.example_grids import (
    basic_node_breaker_network_powsybl,
    create_complex_grid_battery_hvdc_svc_3w_trafo,
)
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_default_security_analysis_parameters
from toop_engine_interfaces.interface_helpers import get_empty_dataframe_from_model
from toop_engine_interfaces.loadflow_results import (
    BranchResultSchema,
    ConvergenceStatus,
    NodeResultSchema,
    VADiffResultSchema,
)
from toop_engine_interfaces.nminus1_definition import (
    Action,
    Condition,
    Contingency,
    GridElement,
    MonitoredElement,
    Nminus1Definition,
    SppsRule,
)
from toop_engine_interfaces.spps_parameters import SppsConditionCheckType, SppsConditionType, SppsMeasureType


def test_translate_nminus1_for_powsybl_keeps_grouped_contingencies() -> None:
    """Propagate imported grouped contingencies into Powsybl structures."""
    network = create_complex_grid_battery_hvdc_svc_3w_trafo()
    pypowsybl.network.replace_3_windings_transformers_with_3_2_windings_transformers(network)
    contingencies = [
        Contingency(id="BASECASE", elements=[]),
        Contingency(
            id="C_L8_WITH_LINE_OUT_OF_SERVICE",
            elements=[
                GridElement(id="L8", type="LINE", kind="branch"),
                GridElement(id="L81_BREAKER", type="BREAKER", kind="switch"),
                GridElement(id="L82_BREAKER", type="BREAKER", kind="switch"),
            ],
        ),
        Contingency(
            id="C_3W_COMPLETE",
            elements=[GridElement(id=f"3W-Leg{leg}", type="TWO_WINDINGS_TRANSFORMER", kind="branch") for leg in range(1, 4)],
        ),
        Contingency(
            id="C_HVDC_LCC",
            elements=[
                GridElement(id="HVDC_LCC", type="HVDC_LINE", kind="branch"),
                GridElement(id="LCC1_BREAKER", type="BREAKER", kind="switch"),
                GridElement(id="LCC2_BREAKER", type="BREAKER", kind="switch"),
            ],
        ),
    ]

    translated = translate_nminus1_components_for_powsybl(
        Nminus1Definition(contingencies=contingencies, monitored_elements=[], id_type="powsybl"), network
    )

    translated_by_id = {contingency.id: contingency for contingency in translated.contingencies}
    assert translated_by_id["C_L8_WITH_LINE_OUT_OF_SERVICE"].elements == ["L8", "L81_BREAKER", "L82_BREAKER"]
    assert translated_by_id["C_3W_COMPLETE"].elements[:3] == ["3W-Leg1", "3W-Leg2", "3W-Leg3"]
    assert translated_by_id["C_HVDC_LCC"].elements == ["HVDC_LCC", "LCC1_BREAKER", "LCC2_BREAKER"]


@pytest.mark.parametrize("with_spps_rules", [True, False])
def test_translate_nminus1_for_powsybl_warns_only_about_present_spps_rules(
    powsybl_bus_breaker_net: pypowsybl.network.Network, with_spps_rules: bool
) -> None:
    """SPPS rules are ignored by Powsybl; that is logged once, and only if the definition has rules."""
    branch_id = powsybl_bus_breaker_net.get_branches().index[0]
    spps_rule = SppsRule(
        scheme_name=branch_id,
        conditions=[
            Condition(
                condition_type=SppsConditionType.STATE,
                condition_check_type=SppsConditionCheckType.DE_ENERGIZED,
                condition_element_unique_id=branch_id,
            )
        ],
        actions=[
            Action(measure_element_unique_id=branch_id, measure_type=SppsMeasureType.SWITCHING_STATE, measure_value="closed")
        ],
    )
    nminus1_definition = Nminus1Definition(
        contingencies=[
            Contingency(id="BASECASE", elements=[]),
            Contingency(id=branch_id, elements=[GridElement(id=branch_id, type="LINE", kind="branch")]),
        ],
        monitored_elements=[MonitoredElement(id=branch_id, type="LINE", kind="branch")],
        spps_rules=[spps_rule] if with_spps_rules else None,
        id_type="powsybl",
    )

    with structlog.testing.capture_logs() as cap_logs:
        translated = translate_nminus1_for_powsybl(nminus1_definition, powsybl_bus_breaker_net)

    spps_warnings = [log for log in cap_logs if log["event"] == "powsybl_spps_rules_ignored"]
    assert [log["n_spps_rules"] for log in spps_warnings] == ([1] if with_spps_rules else [])
    assert [contingency.id for contingency in translated.contingencies] == ["BASECASE", branch_id]


def test_powsybl_n_1_definition_slice():
    monitored_elements = PowsyblMonitoredElements(
        branches=["branch1", "branch2"],
        trafo3w=["trafo3w1"],
        buses=["bus1", "bus2"],
        voltage_levels=["voltage_level1", "voltage_level2"],
        switches=["switch1", "switch2"],
    )
    n_1_def = PowsyblNMinus1Definition(
        contingencies=[
            PowsyblContingency(id="cont_1", name="name1", elements=["line_1", "line_2"]),
            PowsyblContingency(id="cont_2", name="name1", elements=["line_2"]),
            PowsyblContingency(id="cont_3", name="name2", elements=[]),
        ],
        monitored_elements=monitored_elements,
        branch_limits=pd.DataFrame(),
        bus_map=pd.DataFrame(columns=["bus_breaker_bus_id"]),
        element_name_mapping={},
        contingency_name_mapping={},
        voltage_levels=pd.DataFrame(),
        blank_va_diff=pd.DataFrame(),
    )

    slice_1 = n_1_def[1:]
    assert len(slice_1.contingencies) == 2
    slice1_ids = [slice_.id for slice_ in slice_1.contingencies]
    assert "cont_2" in slice1_ids
    assert "cont_3" in slice1_ids
    assert "cont_1" not in slice1_ids

    slice_2 = n_1_def["cont_1"]
    assert len(slice_2.contingencies) == 1
    slice2_ids = [slice_.id for slice_ in slice_2.contingencies]
    assert "cont_1" in slice2_ids
    assert "cont_2" not in slice2_ids
    assert "cont_3" not in slice2_ids

    slice_3 = n_1_def[1]
    assert len(slice_3.contingencies) == 1
    slice_3_ids = [slice_.id for slice_ in slice_3.contingencies]
    assert "cont_2" in slice_3_ids
    assert "cont_1" not in slice_3_ids
    assert "cont_3" not in slice_3_ids

    for slice in [slice_1, slice_2, slice_3]:
        assert slice.monitored_elements == n_1_def.monitored_elements
        assert slice.branch_limits.equals(n_1_def.branch_limits)
        assert slice.blank_va_diff.equals(n_1_def.blank_va_diff)
        assert slice.bus_map.equals(n_1_def.bus_map)


def test_translate_contingency_to_powsybl():
    contingencies = [
        Contingency(id=f"cont_{i}", elements=[GridElement(id=f"element_{i}", type="line", kind="branch")]) for i in range(3)
    ]

    basecase_contingency = [Contingency(id="basecase", elements=[])]
    multi_contingencies = [
        Contingency(
            id=f"multi_cont_{i}",
            elements=[
                GridElement(id=f"element_{i}_1", type="line", kind="branch"),
                GridElement(id=f"element_{i}_2", type="line", kind="branch"),
            ],
        )
        for i in range(2)
    ]
    multi_element_ids = [f"element_{i}_1" for i in range(2)] + [f"element_{i}_2" for i in range(2)]
    single_element_ids = [f"element_{i}" for i in range(3)]

    # check single contingencies
    identifiables = pd.DataFrame(index=single_element_ids + multi_element_ids).index
    pow_contingencies, missing_contingencies = translate_contingency_to_powsybl(contingencies, identifiables=identifiables)
    assert len(pow_contingencies) == 3
    assert len(missing_contingencies) == 0
    ids = {pow_contingency.id for pow_contingency in pow_contingencies}
    single_ids = {contingency.id for contingency in contingencies}
    assert ids == single_ids, "All ids should be in the translated contingencies"
    # with missing elements
    identifiables = pd.DataFrame(index=multi_element_ids).index
    pow_contingencies, missing_contingencies = translate_contingency_to_powsybl(contingencies, identifiables=identifiables)
    assert len(pow_contingencies) == 0
    assert missing_contingencies == contingencies

    # multi
    identifiables = pd.DataFrame(index=multi_element_ids).index
    pow_contingencies, missing_contingencies = translate_contingency_to_powsybl(
        multi_contingencies, identifiables=identifiables
    )
    assert len(pow_contingencies) == 2
    assert len(missing_contingencies) == 0
    ids = {pow_contingency.id for pow_contingency in pow_contingencies}
    multi_ids = {contingency.id for contingency in multi_contingencies}
    assert ids == multi_ids, "All ids should be in the translated contingencies"
    # with missing elements
    identifiables = pd.DataFrame(index=single_element_ids).index
    pow_contingencies, missing_contingencies = translate_contingency_to_powsybl(
        multi_contingencies, identifiables=identifiables
    )
    assert len(pow_contingencies) == 0
    assert missing_contingencies == multi_contingencies

    # Check basecase
    identifiables = pd.DataFrame(index=[]).index
    pow_basecase, missing_basecase = translate_contingency_to_powsybl(basecase_contingency, identifiables=identifiables)
    assert len(pow_basecase) == 1
    assert pow_basecase[0].id == basecase_contingency[0].id, "Id should stay the same"


def test_translate_contingency_to_powsybl_with_busbar(
    powsybl_node_breaker_net: pypowsybl.network.Network,
) -> None:
    identifiables = powsybl_node_breaker_net.get_identifiables(attributes=[]).index
    busbar_id = powsybl_node_breaker_net.get_busbar_sections(attributes=[]).index[0]
    contingency = Contingency(
        id=busbar_id,
        elements=[GridElement(id=busbar_id, type="BUSBAR_SECTION", kind="bus")],
    )

    pow_contingencies, missing_contingencies = translate_contingency_to_powsybl(
        [contingency],
        identifiables=identifiables,
    )

    assert missing_contingencies == []
    assert len(pow_contingencies) == 1
    assert pow_contingencies[0].id == busbar_id
    assert pow_contingencies[0].elements == [busbar_id]


@pytest.mark.parametrize("id_type", [None, "powsybl", "cgmes", "ucte"])
def test_validate_powsybl_id_type_accepts_powsybl_ids(id_type: str | None) -> None:
    """A missing id type means powsybl ids, the translation uses the ids as network ids for every supported type."""
    validate_powsybl_id_type(Nminus1Definition(contingencies=[], monitored_elements=[], id_type=id_type))


def test_validate_powsybl_id_type_rejects_ids_of_other_backends() -> None:
    with pytest.raises(ValueError, match="unique_pandapower"):
        validate_powsybl_id_type(Nminus1Definition(contingencies=[], monitored_elements=[], id_type="unique_pandapower"))


def test_get_busbar_bus_breaker_buses_maps_branch_ends_to_their_busbar() -> None:
    """A branch end is read at the busbar section its bay is connected to, in the current topology."""
    net = basic_node_breaker_network_powsybl()
    branches = net.get_branches(attributes=["bus_breaker_bus1_id", "bus_breaker_bus2_id"])
    l6_end1, l6_end2 = branches.loc["L6", ["bus_breaker_bus1_id", "bus_breaker_bus2_id"]]

    vl2_busbars = net.get_bus_breaker_topology("VL2").elements["bus_id"]
    vl3_busbars = net.get_bus_breaker_topology("VL3").elements["bus_id"]

    busbar_buses = get_busbar_bus_breaker_buses(net, [l6_end1, l6_end2, vl2_busbars["BBS2_1"]])
    assert busbar_buses == {l6_end1: vl2_busbars["BBS2_1"], l6_end2: vl3_busbars["BBS3_1"]}

    # Moving the bay to the second busbar moves the end with it
    net.open_switch("L61_DISCONNECTOR_8_0")
    net.close_switch("L61_DISCONNECTOR_8_1")
    l6_end1 = net.get_branches(attributes=["bus_breaker_bus1_id"]).loc["L6", "bus_breaker_bus1_id"]
    vl2_busbars = net.get_bus_breaker_topology("VL2").elements["bus_id"]
    assert get_busbar_bus_breaker_buses(net, [l6_end1]) == {l6_end1: vl2_busbars["BBS2_2"]}


def test_translated_va_diff_reads_outaged_branches_at_their_busbars() -> None:
    """Powsybl reports node-breaker voltages at the busbar sections only once it propagates the contingencies."""
    net = basic_node_breaker_network_powsybl()
    translated = translate_nminus1_components_for_powsybl(get_full_nminus1_definition_powsybl(net), net)
    l6 = translated.blank_va_diff.reset_index().query("contingency == 'L6' and element == 'L6'").iloc[0]
    assert l6["bus_breaker_bus1_id"] == net.get_bus_breaker_topology("VL2").elements.loc["BBS2_1", "bus_id"]
    assert l6["bus_breaker_bus2_id"] == net.get_bus_breaker_topology("VL3").elements.loc["BBS3_1", "bus_id"]


def test_get_busbar_propagation_map_uses_busbar_ids_on_complex_grid() -> None:
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()

    propagation_map = get_busbar_propagation_map(net, "VL_MV")

    assert propagation_map["VL_MV_1_1"] == []
    assert propagation_map["VL_MV_1_2"] == []
    assert propagation_map["VL_MV_2_1"] == ["VL_MV_2_2"]
    assert propagation_map["VL_MV_2_2"] == ["VL_MV_2_1"]

    net.open_switch("VL_MV_BREAKER#1")
    net.close_switch("VL_MV_DISCONNECTOR_0_2")
    propagation_map = get_busbar_propagation_map(net, "VL_MV")
    assert propagation_map["VL_MV_1_1"] == ["VL_MV_1_2"]
    assert propagation_map["VL_MV_1_2"] == ["VL_MV_1_1"]
    assert propagation_map["VL_MV_2_1"] == ["VL_MV_2_2"]
    assert propagation_map["VL_MV_2_2"] == ["VL_MV_2_1"]


def test_get_bus_contingency_expansions_uses_busbar_propagation_map_on_complex_grid() -> None:
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()

    expansions = _get_bus_contingency_expansions(net)
    assert expansions["VL_MV_1_1"] == ["VL_MV_1_1"]
    assert expansions["VL_MV_2_1"] == ["VL_MV_2_1", "VL_MV_2_2"]
    assert expansions["VL_MV_load_1_1"] == ["VL_MV_load_1_1"]
    assert expansions["VL_MV_load_1_2"] == ["VL_MV_load_1_2"]

    net.open_switch("VL_MV_BREAKER#1")
    net.close_switch("VL_MV_DISCONNECTOR_0_2")
    expansions = _get_bus_contingency_expansions(net)
    assert expansions["VL_MV_1_1"] == ["VL_MV_1_1", "VL_MV_1_2"]
    assert expansions["VL_MV_2_1"] == ["VL_MV_2_1", "VL_MV_2_2"]
    assert expansions["VL_MV_load_1_1"] == ["VL_MV_load_1_1"]
    assert expansions["VL_MV_load_1_2"] == ["VL_MV_load_1_2"]


def test_propagate_busbar_contingencies_expands_busbar_contingencies_over_busbar_propagation() -> None:
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    expansions = _get_bus_contingency_expansions(net)
    selected_busbar_ids = expansions["VL_MV_2_1"]
    selected_busbar_id = selected_busbar_ids[0]
    busbar_sections = net.get_busbar_sections(attributes=["name"])
    selected_busbar = busbar_sections.loc[selected_busbar_id]

    nminus1_def = Nminus1Definition(
        monitored_elements=[],
        contingencies=[
            Contingency(id="BASECASE", elements=[]),
            Contingency(
                id=selected_busbar_id,
                name=selected_busbar.name or "",
                elements=[
                    GridElement(
                        id=selected_busbar_id,
                        name=selected_busbar.name or "",
                        type="BUSBAR_SECTION",
                        kind="bus",
                    )
                ],
            ),
        ],
        id_type="powsybl",
    )

    assert len(selected_busbar_ids) > 1, "the busbar propagates to another busbar section"
    # The translation runs the contingencies as defined, the propagation is up to powsybl or the caller
    translated_nminus1 = translate_nminus1_components_for_powsybl(nminus1_def, net)
    assert translated_nminus1.contingencies[1].elements == [selected_busbar_id]

    propagated = propagate_busbar_contingencies(nminus1_def, net)
    assert propagated.contingencies[0].elements == []
    assert [element.id for element in propagated.contingencies[1].elements] == expansions[selected_busbar_id]
    assert {element.kind for element in propagated.contingencies[1].elements} == {"bus"}
    assert (propagated.contingencies[1].id, propagated.contingencies[1].name) == (selected_busbar_id, selected_busbar.name)
    assert nminus1_def.contingencies[1].elements[0].id == selected_busbar_id, "the definition is not modified"
    translated_nminus1 = translate_nminus1_components_for_powsybl(propagated, net)
    assert translated_nminus1.contingencies[1].elements == expansions[selected_busbar_id]


def test_propagate_busbar_contingencies_without_busbar_contingency_is_the_identity() -> None:
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    line_id = net.get_lines(attributes=[]).index[0]
    nminus1_def = Nminus1Definition(
        monitored_elements=[],
        contingencies=[
            Contingency(id="BASECASE", elements=[]),
            Contingency(id=line_id, elements=[GridElement(id=line_id, type="LINE", kind="branch")]),
        ],
        id_type="powsybl",
    )
    assert propagate_busbar_contingencies(nminus1_def, net) is nminus1_def


@pytest.mark.parametrize("contingency_propagation", [True, False])
def test_get_default_security_analysis_parameters_contingency_propagation(contingency_propagation: bool) -> None:
    default = get_default_security_analysis_parameters()
    assert default.provider_parameters == {"contingencyPropagation": "true"}, "powsybl propagates by default"
    params = get_default_security_analysis_parameters(contingency_propagation=contingency_propagation)
    assert params.provider_parameters == {"contingencyPropagation": str(contingency_propagation).lower()}


def test_translate_monitored_elements_to_powsybl(powsybl_bus_breaker_net: pypowsybl.network.Network) -> None:
    branches = powsybl_bus_breaker_net.get_branches()
    switches = powsybl_bus_breaker_net.get_switches()
    buses = powsybl_bus_breaker_net.get_bus_breaker_view_buses()

    branch_elements = [MonitoredElement(id=id, type=row.type, kind="branch") for id, row in branches.iterrows()]
    switch_elements = [MonitoredElement(id=id, type=row.kind, kind="switch") for id, row in switches.iterrows()]
    bus_elements = [MonitoredElement(id=id, type="bus", kind="bus") for id, _row in buses.iterrows()]
    contingencies = [Contingency(id=elem.id, name=elem.id, elements=[elem]) for elem in branch_elements]

    # Test branches
    nminus1_definition = Nminus1Definition(
        contingencies=contingencies, monitored_elements=branch_elements, id_type="powsybl"
    )
    monitored_elements, element_map, missing_elements = translate_monitored_elements_to_powsybl(
        nminus1_definition, branches, buses, switches
    )
    assert len(missing_elements) == 0, (
        "Since all branch elements are in the branches df, there should be no missing elements"
    )
    assert branches.index.tolist() == monitored_elements["branches"] + monitored_elements["trafo3w"], (
        "Branches translation did not match"
    )
    assert len(monitored_elements["switches"]) == 0, "There should be no monitored switches if no switches are passed"
    assert len(monitored_elements["buses"]) == 0, "There should be no monitored buses if no buses are passed"
    expected_voltage_levels = branches.voltage_level1_id.to_list() + branches.voltage_level2_id.to_list()
    assert all(np.isin(np.array(monitored_elements["voltage_levels"]), expected_voltage_levels)), (
        "Monitored voltage levels should match bus indices"
    )
    assert len(element_map) == len(branch_elements), "Element map should contain all branch elements"
    # Test switches
    nminus1_definition = Nminus1Definition(
        contingencies=contingencies, monitored_elements=switch_elements, id_type="powsybl"
    )
    monitored_elements, element_map, missing_elements = translate_monitored_elements_to_powsybl(
        nminus1_definition, branches, buses, switches
    )
    assert len(missing_elements) == 0, (
        "Since all switch elements are in the switches df, there should be no missing elements"
    )
    assert switches.index.tolist() == monitored_elements["switches"], "Switch translation did not match"
    assert len(monitored_elements["branches"]) == 0, "There should be no monitored branches if no switches are passed"
    assert len(monitored_elements["trafo3w"]) == 0, "There should be no monitored trafo3w if no branches are passed"
    assert len(monitored_elements["buses"]) == 0, "There should be no monitored buses if no buses are passed"
    expected_voltage_levels = switches.voltage_level_id.to_list()
    assert all(np.isin(np.array(monitored_elements["voltage_levels"]), expected_voltage_levels)), (
        "Monitored voltage levels should match bus indices"
    )
    assert len(element_map) == len(switch_elements), "Element map should contain all branch elements"
    # Test buses
    nminus1_definition = Nminus1Definition(contingencies=contingencies, monitored_elements=bus_elements, id_type="powsybl")
    monitored_elements, element_map, missing_elements = translate_monitored_elements_to_powsybl(
        nminus1_definition, branches, buses, switches
    )
    assert len(missing_elements) == 0, "Since all bus elements are in the buses df, there should be no missing elements"
    assert buses.index.tolist() == monitored_elements["buses"], "Node translation did not match"
    assert len(monitored_elements["branches"]) == 0, "There should be no monitored branches if no switches are passed"
    assert len(monitored_elements["trafo3w"]) == 0, "There should be no monitored trafo3w if no branches are passed"
    expected_voltage_levels = buses.voltage_level_id.to_list()
    assert all(np.isin(np.array(monitored_elements["voltage_levels"]), expected_voltage_levels)), (
        "Monitored voltage levels should match bus indices"
    )
    assert len(element_map) == len(bus_elements), "Element map should contain all bus elements"
    # Test all together
    nminus1_definition = Nminus1Definition(
        contingencies=contingencies, monitored_elements=branch_elements + switch_elements + bus_elements, id_type="powsybl"
    )
    monitored_elements, element_map, missing_elements = translate_monitored_elements_to_powsybl(
        nminus1_definition, branches, buses, switches
    )
    assert len(missing_elements) == 0, "Since all elements are in the df, there should be no missing elements"
    assert branches.index.tolist() == monitored_elements["branches"] + monitored_elements["trafo3w"], (
        "Branches translation did not match"
    )
    assert switches.index.tolist() == monitored_elements["switches"], "Switch translation did not match"
    assert buses.index.tolist() == monitored_elements["buses"], "Node translation did not match"
    assert len(element_map) == len(branch_elements) + len(switch_elements) + len(bus_elements), (
        "Element map should contain all elements"
    )

    expected_voltage_levels = (
        branches.voltage_level1_id.to_list()
        + branches.voltage_level2_id.to_list()
        + switches.voltage_level_id.to_list()
        + buses.voltage_level_id.to_list()
    )
    assert all(np.isin(np.array(monitored_elements["voltage_levels"]), expected_voltage_levels)), (
        "Monitored voltage levels should match bus indices"
    )

    # Test empty input
    nminus1_definition = Nminus1Definition(contingencies=[], monitored_elements=[], id_type="powsybl")
    monitored_elements, element_map, missing_elements = translate_monitored_elements_to_powsybl(
        nminus1_definition, branches, buses, switches
    )
    assert len(missing_elements) == 0, "There should be no missing elements if no elements are passed"
    assert len(monitored_elements["branches"]) == 0, "There should be no monitored branches if no elements are passed"
    assert len(monitored_elements["trafo3w"]) == 0, "There should be no monitored trafo3w if no elements are passed"
    assert len(monitored_elements["switches"]) == 0, "There should be no monitored switches if no elements are passed"
    assert len(monitored_elements["buses"]) == 0, "There should be no monitored buses if no elements are passed"
    assert len(monitored_elements["voltage_levels"]) == 0, (
        "There should be no monitored voltage levels if no elements are passed"
    )
    assert len(element_map) == 0, "Element map should be empty if no elements are passed"
    # Test non existing elements
    nminus1_definition = Nminus1Definition(
        contingencies=[],
        monitored_elements=[MonitoredElement(id="I do not exist", type="branch", kind="branch")],
        id_type="powsybl",
    )
    monitored_elements, element_map, missing_elements = translate_monitored_elements_to_powsybl(
        nminus1_definition, branches, buses, switches
    )
    assert len(missing_elements) == 1, "There should be one missing element"
    assert nminus1_definition.monitored_elements == missing_elements, "The missing element should be the one that was passed"
    assert len(monitored_elements["branches"]) == 0, "There should be no monitored branches if no elements are passed"
    # Test only contingencies. The branch voltage levels should still show up fo the va_diff
    nminus1_definition = Nminus1Definition(contingencies=contingencies, monitored_elements=[], id_type="powsybl")
    monitored_elements, element_map, missing_elements = translate_monitored_elements_to_powsybl(
        nminus1_definition, branches, buses, switches
    )
    expected_voltage_levels = branches.voltage_level1_id.to_list() + branches.voltage_level2_id.to_list()
    assert all(np.isin(np.array(monitored_elements["voltage_levels"]), expected_voltage_levels)), (
        "Monitored voltage levels should match bus indices"
    )


def test_prepare_branch_limits(powsybl_bus_breaker_net: pypowsybl.network.Network) -> None:
    branch_limits = powsybl_bus_breaker_net.get_operational_limits().query("type == 'CURRENT'")
    branch_elements = powsybl_bus_breaker_net.get_branches([]).index.tolist()

    translated_branch_limits = prepare_branch_limits(
        branch_limits, chosen_limit="permanent_limit", monitored_branches=branch_elements
    )

    assert translated_branch_limits.index.names == ["element_id", "side"], "Index names should be ['element_id', 'side']"
    assert np.all(translated_branch_limits.index.get_level_values("side").isin([1, 2, 3])), "Side should be 1, 2, or 3"
    assert np.all(translated_branch_limits.index.get_level_values("element_id").isin(branch_elements)), (
        "There should be no branch_ids that are not monitored"
    )
    translated_branch_limits_N_1 = prepare_branch_limits(
        branch_limits, chosen_limit="dacf_permanent_n_1", monitored_branches=branch_elements
    )
    assert np.any(translated_branch_limits_N_1.values != translated_branch_limits.values), (
        "The N-1 limits should be different from the permanent limits"
    )

    assert list(translated_branch_limits.columns) == ["value", *BRANCH_LIMIT_NAMES]
    assert translated_branch_limits["value"].equals(translated_branch_limits["permanent_limit"])
    assert translated_branch_limits_N_1["value"].equals(translated_branch_limits["dacf_permanent_n_1"])
    assert translated_branch_limits["artificial_limit_n_0"].notna().any()
    assert translated_branch_limits["artificial_limit_n_1"].notna().any()


def test_get_blank_va_diff():
    all_outages = ["outage_1", "outage_2", "outage_3"]
    single_branch_outages = {"outage_1": "branch_1"}
    monitored_switches = ["switch_1", "switch_2"]

    blank_va_diff = get_blank_va_diff(all_outages, single_branch_outages, monitored_switches)
    # For all outages, we check all monitored switches
    # In Addition a blank row for the base case with every switch is added
    # For every single branch outage we check the branch itself
    expected_length = (len(all_outages) + 1) * len(monitored_switches) + len(single_branch_outages)
    assert len(blank_va_diff) == expected_length

    for outage in [*all_outages, ""]:
        outage_rows = blank_va_diff.loc[blank_va_diff.index.get_level_values("contingency") == outage]
        elements = outage_rows.index.get_level_values("element").to_list()
        assert all(switch in elements for switch in monitored_switches), "All switches should show up as elements"
        if outage in single_branch_outages:
            assert len(outage_rows) == len(monitored_switches) + 1, (
                f"Outage {outage} should have n_monitored_switches + 1 rows"
            )
            assert single_branch_outages[outage] in elements, (
                f"Outage {outage} should have the branch {single_branch_outages[outage]} in the elements"
            )
        else:
            assert len(outage_rows) == len(monitored_switches), f"Outage {outage} should have n_monitored_switches rows"


def test_get_blank_va_diff_with_buses(powsybl_bus_breaker_net: pypowsybl.network.Network) -> None:
    branches = powsybl_bus_breaker_net.get_branches(all_attributes=True)
    switches = powsybl_bus_breaker_net.get_switches(all_attributes=True)
    switches.open = True
    switches.retained = True
    all_outage_ids = branches.index[:5].tolist()
    contingencies = []
    for i in range(5):
        if i < 3:
            contingencies.append(
                PowsyblContingency(
                    id=f"outage_{i}",
                    elements=[all_outage_ids[i]],
                )
            )
        else:
            contingencies.append(
                PowsyblContingency(
                    id=f"multi_outage_{i}",
                    elements=[all_outage_ids[0], all_outage_ids[i]],
                )
            )
    single_branch_outages = {f"outage_{i}": all_outage_ids[i] for i in range(3)}
    monitored_switches = switches.index[:2].tolist()

    blank_va_diff_with_buses = get_blank_va_diff_with_buses(branches, switches, contingencies, monitored_switches)

    for switch in monitored_switches:
        switch_rows = blank_va_diff_with_buses.loc[blank_va_diff_with_buses.index.get_level_values("element") == switch]
        assert switch_rows.bus_breaker_bus1_id.unique().size == 1, (
            f"Switch {switch} should only have one bus associated with it"
        )
        assert switch_rows.bus_breaker_bus2_id.unique().size == 1, (
            f"Switch {switch} should only have one bus associated with it"
        )
        assert switch_rows.bus_breaker_bus1_id.unique()[0] == switches.loc[switch].bus_breaker_bus1_id, (
            f"Switch {switch} should have the correct bus from the switches df"
        )
        assert switch_rows.bus_breaker_bus2_id.unique()[0] == switches.loc[switch].bus_breaker_bus2_id, (
            f"Switch {switch} should have the correct bus from the switches df"
        )

    for contingency, outaged_element in single_branch_outages.items():
        outage_rows = blank_va_diff_with_buses.loc[
            (blank_va_diff_with_buses.index.get_level_values("element") == outaged_element)
        ]
        assert len(outage_rows) == 1, "The branches should only be checked for their specific outage"
        assert outage_rows.index.get_level_values("contingency")[0] == contingency, (
            f"Outage {contingency} should have the correct contingency"
        )
        assert outage_rows.bus_breaker_bus1_id.unique().size == 1, (
            f"Outage {contingency} should only have one bus associated with it"
        )
        assert outage_rows.bus_breaker_bus2_id.unique().size == 1, (
            f"Outage {contingency} should only have one bus associated with it"
        )
        assert outage_rows.bus_breaker_bus1_id.unique()[0] == branches.loc[outaged_element].bus_breaker_bus1_id, (
            f"Outage {contingency} should have the correct bus from the branches df"
        )
        assert outage_rows.bus_breaker_bus2_id.unique()[0] == branches.loc[outaged_element].bus_breaker_bus2_id, (
            f"Outage {contingency} should have the correct bus from the branches df"
        )


def test_get_va_diff_results():
    blank_va_diff_with_buses = pd.DataFrame()
    blank_va_diff_with_buses["contingency"] = ["contingency_1", "contingency_1", "contingency_2", "contingency_2"]
    blank_va_diff_with_buses["element"] = ["element_1", "element_2", "element_1", "element_2"]
    blank_va_diff_with_buses["bus_breaker_bus1_id"] = ["bus_1", "bus_2", "bus_2", "bus_2"]
    blank_va_diff_with_buses["bus_breaker_bus2_id"] = ["bus_2", "bus_1", "bus_1", "bus_1"]
    blank_va_diff_with_buses.set_index(["contingency", "element"], inplace=True)

    bus_results = pd.DataFrame()
    bus_results["contingency_id"] = ["contingency_1", "contingency_1", "contingency_2", "contingency_2"]
    bus_results["operator_strategy_id"] = ""
    bus_results["voltage_level_id"] = ["placeholder"] * 4
    bus_results["bus_id"] = ["bus_1", "bus_2", "bus_1", "bus_2"]
    bus_results["v_mag"] = [10.0] * 4
    bus_results["v_angle"] = [180.0, 0, 10, np.nan]
    bus_results.set_index(["contingency_id", "operator_strategy_id", "voltage_level_id", "bus_id"], inplace=True)
    bus_map = pd.DataFrame(
        index=["bus_1", "bus_2"],
        data={"bus_breaker_bus_id": ["bus_1", "bus_2"]},
    )
    bus_map.index.name = "id"
    outages = ["contingency_1", "contingency_2"]
    timestep = 0
    va_results = get_va_diff_results(
        bus_results,
        outages,
        va_diff_with_buses=blank_va_diff_with_buses,
        bus_map=bus_map,
        timestep=timestep,
    )
    assert len(va_results) == 4, "As all contingencies are considered, there should be 4 rows"
    assert va_results.index.names == ["timestep", "contingency", "element"]
    assert all(va_results.index.get_level_values("timestep") == timestep), "All rows should have the same timestep"
    assert va_results.loc[(0, "contingency_1", "element_1"), "va_diff"] == 180, (
        "The va_diff for contingency_1 and element_1 should be 180"
    )
    assert va_results.loc[(0, "contingency_1", "element_2"), "va_diff"] == -180, (
        "The va_diff for contingency_1 and element_2 should be -180"
    )
    assert np.isnan(va_results.loc[(0, "contingency_2", "element_1"), "va_diff"]), (
        "The va_diff for contingency_2 and element_1 should be Nan"
    )
    assert np.isnan(va_results.loc[(0, "contingency_2", "element_2"), "va_diff"]), (
        "The va_diff for contingency_2 and element_2 should be NaN"
    )

    outages = ["contingency_1"]
    va_results = get_va_diff_results(
        bus_results,
        outages,
        va_diff_with_buses=blank_va_diff_with_buses,
        bus_map=bus_map,
        timestep=timestep,
    )
    assert len(va_results) == 2, "As only the first contingency is considered, there should be 2 rows"

    blank_va_diff_basecase = blank_va_diff_with_buses.reset_index().iloc[:2].copy()
    blank_va_diff_basecase["contingency"] = ""
    blank_va_diff_basecase.set_index(["contingency", "element"], inplace=True)
    bus_results_basecase = bus_results.reset_index().iloc[:2].copy()
    bus_results_basecase["contingency_id"] = ""
    bus_results_basecase.set_index(["contingency_id", "operator_strategy_id", "voltage_level_id", "bus_id"], inplace=True)

    va_results = get_va_diff_results(
        bus_results_basecase,
        [],
        va_diff_with_buses=blank_va_diff_basecase,
        bus_map=bus_map,
        timestep=timestep,
    )
    assert len(va_results) == 2, "Basecase switch rows should be preserved when there are no outages"
    assert va_results.loc[(0, "", "element_1"), "va_diff"] == 180
    assert va_results.loc[(0, "", "element_2"), "va_diff"] == -180


def test_translate_nminus1_for_powsybl(powsybl_bus_breaker_net: pypowsybl.network.Network) -> None:
    buses = powsybl_bus_breaker_net.get_bus_breaker_view_buses().iloc[:6]
    branches = powsybl_bus_breaker_net.get_branches(all_attributes=True).iloc[:6]
    switches = powsybl_bus_breaker_net.get_switches(all_attributes=True).iloc[:2]
    multi_contingencies = [
        Contingency(
            id="multi_cont_1", elements=[GridElement(id=id, kind="branch", type="line") for id in branches.index[:2]]
        ),
    ]
    basecase = [Contingency(id="BASECASE", elements=[])]
    single_contingencies = [
        Contingency(id=index, elements=[GridElement(id=index, name=row.name, kind="branch", type=row.type)])
        for index, row in branches.iterrows()
    ]

    monitored_branches = [
        MonitoredElement(id=index, name=row.name, kind="branch", type=row.type) for index, row in branches.iterrows()
    ]
    monitored_buses = [MonitoredElement(id=index, name=row.name, kind="bus", type="bus") for index, row in buses.iterrows()]
    monitored_switches = [
        MonitoredElement(id=index, name=row.name, kind="switch", type=row.kind) for index, row in switches.iterrows()
    ]

    nminus1_def = Nminus1Definition(
        monitored_elements=monitored_branches + monitored_buses + monitored_switches,
        contingencies=single_contingencies + multi_contingencies + basecase,
        id_type="powsybl",
    )
    translated_nminus1 = translate_nminus1_for_powsybl(nminus1_def, powsybl_bus_breaker_net)
    assert isinstance(translated_nminus1, PowsyblNMinus1Definition), (
        "The translated N-1 definition should be of type PowsyblNMinus1Definition"
    )
    assert len(translated_nminus1.contingencies) == 8, (
        "There should be 8 outages in the translated N-1 definition (6 branches + 1 multi outage + base case)"
    )
    assert "BASECASE" in [contingency.id for contingency in translated_nminus1.contingencies], (
        "The base case should be included in the outages"
    )
    assert len(translated_nminus1.monitored_elements["branches"]) == 6, (
        "There should be 6 monitored branches in the translated N-1 definition"
    )
    assert len(translated_nminus1.monitored_elements["trafo3w"]) == 0, (
        "There should be no monitored trafo3w in the translated N-1 definition"
    )
    assert len(translated_nminus1.monitored_elements["switches"]) == 2, (
        "There should be 2 monitored switches in the translated N-1 definition"
    )
    assert len(translated_nminus1.monitored_elements["buses"]) == 6, (
        "There should be 6 monitored buses in the translated N-1 definition"
    )
    expected_voltage_levels = set(
        branches.voltage_level1_id.to_list()
        + branches.voltage_level2_id.to_list()
        + switches.voltage_level_id.to_list()
        + buses.voltage_level_id.to_list()
    )
    assert len(translated_nminus1.monitored_elements["voltage_levels"]) == len(expected_voltage_levels), (
        "The number of monitored voltage levels should match the expected number"
    )
    assert all(np.isin(translated_nminus1.monitored_elements["voltage_levels"], list(expected_voltage_levels))), (
        "All monitored voltage levels should be in the expected voltage levels"
    )
    assert all(np.isin(translated_nminus1.monitored_elements["branches"], branches.index.tolist())), (
        "All monitored branches should be in the translated N-1 definition"
    )
    assert all(np.isin(translated_nminus1.monitored_elements["switches"], switches.index.tolist())), (
        "All monitored switches should be in the translated N-1 definition"
    )
    assert all(np.isin(translated_nminus1.monitored_elements["buses"], buses.index.tolist())), (
        "All monitored buses should be in the translated N-1 definition"
    )

    assert not translated_nminus1.branch_limits.empty, "Branch limits should not be empty in the translated N-1 definition"
    assert not translated_nminus1.blank_va_diff.empty, "Blank VA diff should not be empty in the translated N-1 definition"
    assert not translated_nminus1.bus_map.empty, "There should be a busbar mapping in the translated N-1 definition"

    translated_nminus1 = translate_nminus1_for_powsybl(nminus1_def, powsybl_bus_breaker_net)

    nminus1_def.id_type = "unique_pandapower"
    with pytest.raises(ValueError):
        translate_nminus1_for_powsybl(nminus1_def, powsybl_bus_breaker_net)


def test_translate_nminus1_for_powsybl_split_helpers(powsybl_bus_breaker_net: pypowsybl.network.Network) -> None:
    nminus1_def = Nminus1Definition(
        monitored_elements=[
            MonitoredElement(id=index, name=row.name, kind="branch", type=row.type)
            for index, row in powsybl_bus_breaker_net.get_branches().iloc[:4].iterrows()
        ],
        contingencies=[Contingency(id="BASECASE", elements=[])],
        id_type="powsybl",
    )

    translated_full = translate_nminus1_for_powsybl(nminus1_def, powsybl_bus_breaker_net)
    translated_rest = translate_nminus1_components_for_powsybl(nminus1_def, powsybl_bus_breaker_net)
    translated_branch_limits = prepare_branch_limits(
        branch_limits=powsybl_bus_breaker_net.get_operational_limits().query("type=='CURRENT'"),
        chosen_limit="permanent_limit",
        monitored_branches=translated_rest.monitored_elements["branches"],
    )

    assert translated_rest.branch_limits.empty
    assert translated_full.branch_limits.equals(translated_branch_limits)
    assert translated_full.contingencies == translated_rest.contingencies
    assert translated_full.monitored_elements == translated_rest.monitored_elements
    assert translated_full.missing_elements == translated_rest.missing_elements
    assert translated_full.missing_contingencies == translated_rest.missing_contingencies
    assert translated_full.element_name_mapping == translated_rest.element_name_mapping
    assert translated_full.contingency_name_mapping == translated_rest.contingency_name_mapping
    assert translated_full.blank_va_diff.equals(translated_rest.blank_va_diff)
    assert translated_full.bus_map.equals(translated_rest.bus_map)
    assert translated_full.voltage_levels.equals(translated_rest.voltage_levels)


def test_translate_nminus1_for_powsybl_keeps_busbar_contingencies(
    powsybl_node_breaker_net: pypowsybl.network.Network,
) -> None:
    busbar_sections = powsybl_node_breaker_net.get_busbar_sections(attributes=["name"])
    selected_busbar_id, selected_busbar = next(busbar_sections.iterrows())
    nminus1_def = Nminus1Definition(
        monitored_elements=[],
        contingencies=[
            Contingency(id="BASECASE", elements=[]),
            Contingency(
                id=selected_busbar_id,
                name=selected_busbar.name or "",
                elements=[
                    GridElement(
                        id=selected_busbar_id,
                        name=selected_busbar.name or "",
                        type="BUSBAR_SECTION",
                        kind="bus",
                    )
                ],
            ),
        ],
        id_type="powsybl",
    )

    translated_nminus1 = translate_nminus1_components_for_powsybl(nminus1_def, powsybl_node_breaker_net)

    assert [contingency.id for contingency in translated_nminus1.contingencies] == ["BASECASE", selected_busbar_id]
    assert translated_nminus1.contingencies[1].elements == [selected_busbar_id]
    assert translated_nminus1.missing_contingencies == []


def test_translate_nminus1_for_powsybl_with_branch_limit_cache(
    powsybl_bus_breaker_net: pypowsybl.network.Network,
) -> None:
    nminus1_def = Nminus1Definition(
        monitored_elements=[
            MonitoredElement(id=index, name=row.name, kind="branch", type=row.type)
            for index, row in powsybl_bus_breaker_net.get_branches().iloc[:4].iterrows()
        ],
        contingencies=[Contingency(id="BASECASE", elements=[])],
        id_type="powsybl",
    )

    uncached_translation = translate_nminus1_for_powsybl(nminus1_def, powsybl_bus_breaker_net)
    branch_limit_cache = build_branch_limit_cache(
        powsybl_bus_breaker_net,
        monitored_branches=uncached_translation.monitored_elements["branches"],
    )
    cached_translation = translate_nminus1_for_powsybl(
        nminus1_def,
        powsybl_bus_breaker_net,
        branch_limit_cache=branch_limit_cache,
    )

    assert cached_translation.contingencies == uncached_translation.contingencies
    assert cached_translation.monitored_elements == uncached_translation.monitored_elements
    assert cached_translation.branch_limits.equals(uncached_translation.branch_limits)
    assert cached_translation.blank_va_diff.equals(uncached_translation.blank_va_diff)


def test_translate_nminus1_components_skips_busbar_propagation_without_bus_outages(
    powsybl_node_breaker_net: pypowsybl.network.Network, monkeypatch: pytest.MonkeyPatch
) -> None:
    line_id = powsybl_node_breaker_net.get_lines().index[0]
    nminus1_def = Nminus1Definition(
        monitored_elements=[],
        contingencies=[Contingency(id="line", elements=[GridElement(id=line_id, type="LINE", kind="branch")])],
        id_type="powsybl",
    )

    def fail(_net: pypowsybl.network.Network) -> None:
        raise AssertionError("busbar propagation is not needed")

    monkeypatch.setattr(powsybl_helpers, "_get_bus_contingency_expansions", fail)
    translated = translate_nminus1_components_for_powsybl(nminus1_def, powsybl_node_breaker_net)

    assert translated.contingencies[0].elements == [line_id]


def test_translate_nminus1_for_powsybl_has_three_winding_transformer_limits() -> None:
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    trafo3w_id = net.get_3_windings_transformers().index[0]
    limits = pd.DataFrame(
        {
            "element_id": trafo3w_id,
            "element_type": "THREE_WINDINGS_TRANSFORMER",
            "side": ["ONE", "TWO", "THREE"],
            "name": "permanent_limit",
            "type": "CURRENT",
            "value": [100.0, 200.0, 300.0],
            "acceptable_duration": -1,
        }
    ).set_index("element_id")
    net.create_operational_limits(limits)
    nminus1_def = Nminus1Definition(
        monitored_elements=[MonitoredElement(id=trafo3w_id, name="", kind="branch", type="THREE_WINDINGS_TRANSFORMER")],
        contingencies=[Contingency(id="BASECASE", elements=[])],
        id_type="powsybl",
    )

    translated = translate_nminus1_for_powsybl(nminus1_def, net)

    assert translated.monitored_elements["trafo3w"] == [trafo3w_id]
    assert translated.branch_limits.loc[trafo3w_id, "value"].tolist() == [100.0, 200.0, 300.0]

    # Limits read again for existing results are those of the analysis
    refreshed = get_monitored_branch_limits_polars(net, nminus1_def, timestep=0).collect()
    assert sorted(refreshed.filter(pl.col("element") == trafo3w_id)["limit"].to_list()) == [100.0, 200.0, 300.0]


def test_get_branch_results():
    ca_branch_results = pd.DataFrame(
        {
            "branch_id": ["branch_1", "branch_2", "branch_1", "branch_2"],
            "contingency_id": ["cont_1", "cont_1", "cont_2", "cont_2"],
            "operator_strategy_id": ["placeholder"] * 4,
            "p1": [100.0, 200.0, 0.0, np.nan],
            "q1": [50.0, 100.0, 0.0, np.nan],
            "i1": [10.0, 20.0, 0.0, np.nan],
            "p2": [90.0, 190.0, 0.0, np.nan],
            "q2": [40.0, 90.0, 0.0, np.nan],
            "i2": [5.0, 10.0, 0.0, np.nan],
            "flow_transfer": [np.nan] * 4,
        }
    )
    ca_branch_results.set_index(["contingency_id", "operator_strategy_id", "branch_id"], inplace=True)

    three_winding_results = pd.DataFrame(
        {
            "transformer_id": ["trafo_1", "trafo_2", "trafo_1", "trafo_2"],
            "contingency_id": ["cont_1", "cont_1", "cont_2", "cont_2"],
            "p1": [100.0, 200.0, 0.0, np.nan],
            "q1": [50.0, 100.0, 0.0, np.nan],
            "i1": [10.0, 20.0, 0.0, np.nan],
            "p2": [90.0, 190.0, 0.0, np.nan],
            "q2": [40.0, 90.0, 0.0, np.nan],
            "i2": [5.0, 10.0, 0.0, np.nan],
            "p3": [90.0, 190.0, 0.0, np.nan],
            "q3": [40.0, 90.0, 0.0, np.nan],
            "i3": [5.0, 10.0, 0.0, np.nan],
            "flow_transfer": [np.nan] * 4,
        }
    )
    three_winding_results.set_index(["contingency_id", "transformer_id"], inplace=True)
    monitored_branches = ["branch_1", "branch_2"]
    monitored_trafo3w = ["trafo_1", "trafo_2"]
    failed_outages = ["cont_3"]  # This wont show up in the results
    timestep = 0
    branch_limits = pd.DataFrame(
        {
            "branch_id": ["branch_1", "branch_1", "trafo_1"],
            "side": [1, 2, 1],
            "value": [100, 100, 100],
            "acceptable_duration": [-1, -1, -1],
        }
    )
    branch_limits.set_index(["branch_id", "side"], inplace=True)
    branch_results = get_branch_results(
        ca_branch_results,
        three_winding_results,
        monitored_branches,
        monitored_trafo3w,
        failed_outages,
        timestep,
        branch_limits,
    )

    n_contingencies = 3  # 1 failed + 2 successful contingencies
    n_branches = 2  # 2 branches
    n_trafo3w = 2  # 2 three winding transformers
    n_expected_rows = n_contingencies * (n_branches * 2 + n_trafo3w * 3)

    assert len(branch_results) == n_expected_rows, (
        "The number of rows in the branch results should match the expected number"
    )
    assert branch_results.index.names == ["timestep", "contingency", "element", "side"]
    assert all(branch_results.index.get_level_values("timestep") == timestep), "All rows should have the same timestep"
    assert all(branch_results.index.get_level_values("contingency").isin(["cont_1", "cont_2", "cont_3"])), (
        "All contingencies should be present in the results"
    )
    assert all(branch_results.index.get_level_values("element").isin(monitored_branches + monitored_trafo3w)), (
        "All elements should be present in the results"
    )

    # check that the values for the branches are correctly translated
    for (contingency, _op_strat, element), branch in ca_branch_results.iterrows():
        for side in [1, 2]:
            for value in ["p", "q", "i"]:
                original_value = branch[f"{value}{side}"]
                result_value = branch_results.loc[(timestep, contingency, element, side), value]
                assert result_value == original_value or (np.isnan(result_value) and np.isnan(original_value)), (
                    f"Power flow {value}{side} for {element} should match"
                )
            expected_loading = (
                branch[f"i{side}"] / branch_limits.loc[(element, side), "value"]
                if (element, side) in branch_limits.index
                else np.nan
            )
            result_loading = branch_results.loc[(timestep, contingency, element, side), "loading"]
            assert result_loading == expected_loading or (np.isnan(result_loading) and np.isnan(expected_loading)), (
                f"Loading for {element} should match"
            )
    # Check that the values for the three-winding transformers are correctly translated
    for (contingency, element), trafo in three_winding_results.iterrows():
        for side in [1, 2, 3]:
            for value in ["p", "q", "i"]:
                original_value = trafo[f"{value}{side}"]
                result_value = branch_results.loc[(timestep, contingency, element, side), value]
                assert result_value == original_value or (np.isnan(result_value) and np.isnan(original_value)), (
                    f"Power flow {value}{side} for {element} should match"
                )
            expected_loading = (
                trafo[f"i{side}"] / branch_limits.loc[(element, side), "value"]
                if (element, side) in branch_limits.index
                else np.nan
            )
            result_loading = branch_results.loc[(timestep, contingency, element, side), "loading"]
            assert result_loading == expected_loading or (np.isnan(result_loading) and np.isnan(expected_loading)), (
                f"Loading for {element} should match"
            )
    # Check that all rows for the failed outages are NaN
    assert np.all(
        branch_results.loc[branch_results.index.get_level_values("contingency") == failed_outages[0]][
            ["p", "q", "i", "loading"]
        ].isna()
    ), "All rows for failed outages should be NaN"


def test_get_convergence_df():
    net = pypowsybl.network.create_ieee14()

    analysis = pypowsybl.security.create_analysis()
    analysis.add_monitored_elements(
        branch_ids=net.get_branches().index.tolist(),
    )
    for id in net.get_branches().index:
        analysis.add_single_element_contingency(id, contingency_id=id)
    res = analysis.run_ac(net)
    timestep = 0
    basecase_name = "BASECASE"
    outages = net.get_branches().index.tolist()
    convergence_df, failed_outages = get_convergence_result_df(
        res.post_contingency_results,
        res.pre_contingency_result,
        outages=outages,
        basecase_name=basecase_name,
        timestep=timestep,
    )

    assert len(failed_outages) == 0, "In the test case all should converge"
    assert len(convergence_df) == len(outages) + 1, (
        "The convergence dataframe should have one row for each outage and one for the base case"
    )
    for outage, result in res.post_contingency_results.items():
        assert convergence_df.loc[(timestep, outage), "status"] == result.status.name, (
            f"Convergence for outage {outage} should match the result"
        )
    # Check basecase
    assert convergence_df.loc[(timestep, basecase_name), "status"] == res.pre_contingency_result.status.name, (
        "Basecase convergence should match the pre-contingency result"
    )
    assert np.all(convergence_df.index.get_level_values("timestep") == timestep), "All rows should have the same timestep"
    basecase_name = None
    convergence_df_without_basecase, failed_outages = get_convergence_result_df(
        res.post_contingency_results,
        res.pre_contingency_result,
        outages=net.get_branches().index.tolist(),
        basecase_name=basecase_name,
        timestep=timestep,
    )
    assert len(convergence_df_without_basecase) == len(outages), (
        "The convergence dataframe should have one row for each outage and no base case"
    )


@pytest.mark.parametrize("status_enum", [pypowsybl.loadflow.ComponentStatus, pypowsybl.security.ComputationStatus])
def test_convert_powsybl_status_goes_by_name(status_enum: type) -> None:
    """The loadflow and security statuses share names but not values, e.g. 3 is NO_CALCULATION and FAILED."""
    for status in status_enum.__members__.values():
        assert convert_powsybl_status(status) == status.name
    assert convert_powsybl_status(pypowsybl.security.ComputationStatus.FAILED) == ConvergenceStatus.FAILED.value
    assert convert_powsybl_status(pypowsybl.security.ComputationStatus.NO_IMPACT) == ConvergenceStatus.NO_IMPACT.value


def test_get_node_results_dc():
    bus_results = pd.DataFrame()
    bus_results["contingency_id"] = ["contingency_1", "contingency_1", "contingency_2", "contingency_2"]
    bus_results["operator_strategy_id"] = ""
    bus_results["voltage_level_id"] = ["VL_1"] * 4
    bus_results["bus_id"] = ["bus_1", "bus_2", "bus_1", "bus_2"]
    bus_results["v_mag"] = [10.0, 10.0, 10.0, np.nan]
    bus_results["v_angle"] = [180.0, 0, 10, np.nan]
    bus_results.set_index(["contingency_id", "operator_strategy_id", "voltage_level_id", "bus_id"], inplace=True)

    voltage_levels = pd.DataFrame(
        {
            "id": ["VL_1", "VL_2"],
            "nominal_v": [10.0, 20.0],
            "high_voltage_limit": [11.0, 22.0],
            "low_voltage_limit": [9.0, 18.0],
        }
    )
    voltage_levels.set_index("id", inplace=True)

    monitored_buses = ["bus_1", "bus_2"]
    busmap = pd.DataFrame(index=monitored_buses, data={"bus_breaker_bus_id": monitored_buses})
    failed_outages = ["contingency_3"]  # This wont show up in the results
    timestep = 0
    method = "dc"
    node_results = get_node_results(bus_results, monitored_buses, busmap, voltage_levels, failed_outages, timestep, method)
    assert len(node_results) == 6, "There should be 6 rows in the node results (2 for each contingency)"
    assert all(node_results.loc[node_results.index.get_level_values("timestep") == timestep]), (
        "All rows should have the same timestep"
    )
    assert all(node_results.loc[node_results.index.get_level_values("element") == failed_outages[0]].isna()), (
        "All rows for failed outages should be NaN"
    )
    for (contingency, _op_strat, _voltage_level, bus_id), row in bus_results.iterrows():
        if bus_id in monitored_buses:
            vm_result = node_results.loc[(timestep, contingency, bus_id), "vm"]
            orig_vm = row["v_mag"]
            voltage = voltage_levels.loc["VL_1", "nominal_v"]
            assert vm_result == voltage or (np.isnan(vm_result) and np.isnan(orig_vm)), (
                f"Voltage magnitude for {bus_id} in {contingency} in {method} should match"
            )
            vm_loading = node_results.loc[(timestep, contingency, bus_id), "vm_loading"]
            assert vm_loading == 0.0 or (np.isnan(vm_loading) and np.isnan(orig_vm)), (
                f"Voltage magnitude loading for {bus_id} in {contingency} in {method} should be 0"
            )
            va_result = node_results.loc[(timestep, contingency, bus_id), "va"]
            orig_va = row["v_angle"]
            assert va_result == orig_va or (np.isnan(va_result) and np.isnan(orig_va)), (
                f"Voltage angle for {bus_id} in {contingency} in {method} should match"
            )
        else:
            assert bus_id not in node_results.index.get_level_values("element"), (
                f"Bus {bus_id} should not be in the node results if it is not monitored"
            )
    monitored_buses = ["bus_1"]
    node_results = get_node_results(bus_results, monitored_buses, busmap, voltage_levels, failed_outages, timestep, method)
    assert len(node_results) == 3, (
        "There should be 3 rows in the node results (1 for each contingency), since only one bus is monitored"
    )


def test_get_node_results_ac():
    bus_results = pd.DataFrame()
    bus_results["contingency_id"] = ["contingency_1", "contingency_1", "contingency_2", "contingency_2"]
    bus_results["operator_strategy_id"] = ""
    bus_results["voltage_level_id"] = ["VL_1"] * 4
    bus_results["bus_id"] = ["bus_1", "bus_2", "bus_1", "bus_2"]
    bus_results["v_mag"] = [10.0, 10.1, 9.9, np.nan]
    bus_results["v_angle"] = [180.0, 0, 10, np.nan]
    bus_results.set_index(["contingency_id", "operator_strategy_id", "voltage_level_id", "bus_id"], inplace=True)

    voltage_levels = pd.DataFrame(
        {
            "id": ["VL_1", "VL_2"],
            "nominal_v": [10.0, 20.0],
            "high_voltage_limit": [11.0, 22.0],
            "low_voltage_limit": [9.0, 18.0],
        }
    )
    voltage_levels.set_index("id", inplace=True)

    monitored_buses = ["bus_1", "bus_2"]
    failed_outages = ["contingency_3"]  # This wont show up in the results
    timestep = 0
    method = "ac"
    busmap = pd.DataFrame(index=monitored_buses, data={"bus_breaker_bus_id": monitored_buses})
    node_results = get_node_results(bus_results, monitored_buses, busmap, voltage_levels, failed_outages, timestep, method)
    assert len(node_results) == 6, "There should be 6 rows in the node results (2 for each contingency)"
    assert all(node_results.loc[node_results.index.get_level_values("timestep") == timestep]), (
        "All rows should have the same timestep"
    )
    assert all(node_results.loc[node_results.index.get_level_values("element") == failed_outages[0]].isna()), (
        "All rows for failed outages should be NaN"
    )
    for (contingency, _op_strat, _voltage_level, bus_id), row in bus_results.iterrows():
        if bus_id in monitored_buses:
            # Test voltage magnitude
            vm_result = node_results.loc[(timestep, contingency, bus_id), "vm"]
            orig_vm = row["v_mag"]
            nominal_v = voltage_levels.loc["VL_1", "nominal_v"]
            expected_vm = np.nan
            if not np.isnan(orig_vm):
                expected_vm = orig_vm * nominal_v if abs(orig_vm) <= nominal_v * 0.1 else orig_vm
            assert vm_result == expected_vm or (np.isnan(vm_result) and np.isnan(expected_vm)), (
                f"Voltage magnitude for {bus_id} in {contingency} in {method} should match"
            )

            # Test voltage magnitude loading
            vm_loading = node_results.loc[(timestep, contingency, bus_id), "vm_loading"]
            if np.isnan(vm_loading):
                assert np.isnan(orig_vm), "Loading should only by NaN if the original voltage is NaN"
            elif vm_result >= nominal_v:
                voltage_max = voltage_levels.loc["VL_1", "high_voltage_limit"]
                expected_loading = (vm_result - nominal_v) / (voltage_max - nominal_v)
                assert vm_loading == expected_loading, (
                    f"Voltage loading for {bus_id} in {contingency} in {method} should match"
                )
            elif vm_loading == 0.0:
                assert vm_loading == 0.0, "Loading should be 0 if the voltage is equal to the nominal voltage"
            else:
                voltage_min = voltage_levels.loc["VL_1", "low_voltage_limit"]
                expected_loading = (vm_result - nominal_v) / (nominal_v - voltage_min)
                assert vm_loading == expected_loading, (
                    f"Voltage loading for {bus_id} in {contingency} in {method} should match"
                )

            # Test angle
            va_result = node_results.loc[(timestep, contingency, bus_id), "va"]
            orig_va = row["v_angle"]
            assert va_result == orig_va or (np.isnan(va_result) and np.isnan(orig_va)), (
                f"Voltage angle for {bus_id} in {contingency} in {method} should match"
            )
        else:
            assert bus_id not in node_results.index.get_level_values("element"), (
                f"Bus {bus_id} should not be in the node results if it is not monitored"
            )
    monitored_buses = ["bus_1"]
    node_results = get_node_results(bus_results, monitored_buses, busmap, voltage_levels, failed_outages, timestep, method)
    assert len(node_results) == 3, (
        "There should be 3 rows in the node results (1 for each contingency), since only one bus is monitored"
    )


def test_update_basename_with_new_name():
    # Test with a valid base case name
    base_case_name = "BASECASE"
    timestep = 0
    contingency = ""
    element = "test_element"

    node_df = get_empty_dataframe_from_model(NodeResultSchema)
    node_df.loc[(timestep, contingency, element), "vm"] = 2.0
    updated_df = update_basename(node_df, base_case_name)
    assert node_df.index.get_level_values("contingency")[0] == "BASECASE", "The contingency should be updated to BASECASE"
    assert updated_df.index.get_level_values("contingency")[0] == "BASECASE", "The contingency should be updated to BASECASE"

    branch_df = get_empty_dataframe_from_model(BranchResultSchema)
    branch_df.loc[(timestep, contingency, element, 1), "p"] = 2.0
    updated_df = update_basename(branch_df, base_case_name)
    assert branch_df.index.get_level_values("contingency")[0] == "BASECASE", "The contingency should be updated to BASECASE"
    assert updated_df.index.get_level_values("contingency")[0] == "BASECASE", "The contingency should be updated to BASECASE"

    va_diff_df = get_empty_dataframe_from_model(VADiffResultSchema)
    va_diff_df.loc[(timestep, contingency, element), "va_diff"] = 5.0
    updated_df = update_basename(va_diff_df, base_case_name)
    assert va_diff_df.index.get_level_values("contingency")[0] == "BASECASE", "The contingency should be updated to BASECASE"
    assert updated_df.index.get_level_values("contingency")[0] == "BASECASE", "The contingency should be updated to BASECASE"

    node_df = get_empty_dataframe_from_model(NodeResultSchema)
    node_df.loc[(timestep, contingency, element), "vm"] = 2.0
    node_df.loc[(timestep, contingency, element + "_2"), "vm"] = 2.0
    node_df.loc[(timestep, "OTHER_CONTINGENCY", element), "vm"] = 2.0

    updated_df = update_basename(node_df, base_case_name)
    assert node_df.index.get_level_values("contingency")[0] == "BASECASE", "The contingency should be updated to BASECASE"
    assert node_df.index.get_level_values("contingency")[1] == "BASECASE", "The contingency should be updated to BASECASE"
    assert node_df.index.get_level_values("contingency")[2] == "OTHER_CONTINGENCY", (
        "The non-basecase contingency should not be updated to BASECASE"
    )

    empty_df = get_empty_dataframe_from_model(NodeResultSchema)
    updated_empty_df = update_basename(empty_df, base_case_name)
    assert empty_df.empty, "The empty dataframe should remain empty"
    assert updated_empty_df.empty, "The updated empty dataframe should remain empty"


def test_get_regulating_element_results_sets_non_nullable_name_columns() -> None:
    regulating_element_results = get_regulating_element_results(
        monitored_buses=["bus_1", "bus_2"],
        timestep=0,
        basecase_name="BASECASE",
    )

    assert len(regulating_element_results) == 2
    assert set(regulating_element_results.index.get_level_values("element")) == {"bus_1", "bus_2"}
    assert regulating_element_results["element_name"].tolist() == ["", ""]
    assert regulating_element_results["contingency_name"].tolist() == ["", ""]


def test_update_basename_drops():
    base_case_name = None
    timestep = 0
    contingency = ""
    element = "test_element"
    node_df = get_empty_dataframe_from_model(NodeResultSchema)
    node_df.loc[(timestep, contingency, element), "vm"] = 2.0
    updated_df = update_basename(node_df, base_case_name)
    assert len(updated_df) == 0, "The dataframe should be empty when base_case_name is None"
    assert len(node_df) == 0, "The original dataframe should also be empty when base_case_name is None"

    node_df = get_empty_dataframe_from_model(NodeResultSchema)
    node_df.loc[(timestep, contingency, element), "vm"] = 2.0
    node_df.loc[(timestep, contingency, element + "_2"), "vm"] = 2.0
    node_df.loc[(timestep, "OTHER_CONTINGENCY", element), "vm"] = 2.0

    updated_df = update_basename(node_df, base_case_name)

    assert len(updated_df) == 1, "Only the non-basecase contingency should remain"
    assert len(node_df) == 1, "Only the non-basecase contingency should remain in the original dataframe"

    empty_df = get_empty_dataframe_from_model(NodeResultSchema)
    updated_empty_df = update_basename(empty_df, base_case_name)
    assert empty_df.empty, "The empty dataframe should remain empty"
    assert updated_empty_df.empty, "The updated empty dataframe should remain empty"


def test_translate_element_names():
    timestep = 0
    contingency = "test_contingency"
    element_id = "to_be_translated"
    element_name = "translated_element"
    element_mapping = {element_id: element_name, "another_element": "another_translated_element"}

    node_df = get_empty_dataframe_from_model(NodeResultSchema)

    # Test with empty
    updated_df = add_name_column(node_df, element_mapping, index_level="element")
    assert updated_df.empty, "The dataframe should remain empty when no elements are present"

    node_df.loc[(timestep, contingency, element_id), "vm"] = 2.0

    updated_df = add_name_column(node_df, element_mapping, index_level="element")
    assert updated_df.index.get_level_values("element")[0] == element_id, "The index should still be as before"
    assert node_df.index.get_level_values("element")[0] == element_id, "The original index should still be as before"
    assert updated_df.loc[(timestep, contingency, element_id), "element_name"] == element_name, (
        "The element_name column should contain the translated name"
    )
    assert node_df.loc[(timestep, contingency, element_id), "element_name"] == element_name, (
        "The original element_name column should contain the translated name"
    )

    # Adding another column without entry
    missing_element_id = "missing"
    node_df.loc[(timestep, contingency, missing_element_id), "vm"] = 2.0
    updated_df = add_name_column(node_df, element_mapping, index_level="element")
    assert updated_df.loc[(timestep, contingency, missing_element_id), "element_name"] == "", (
        "The map does not contain the key, so the name should be empty ('')"
    )
    assert node_df.loc[(timestep, contingency, missing_element_id), "element_name"] == "", (
        "The map does not contain the key, so the name should be empty ('')"
    )

    branch_df = get_empty_dataframe_from_model(BranchResultSchema)
    branch_df.loc[(timestep, contingency, element_id, 1), "p"] = 2.0
    updated_branch_df = add_name_column(branch_df, element_mapping, index_level="element")
    assert updated_branch_df.index.get_level_values("element")[0] == element_id, "The index should still be as before"
    assert branch_df.index.get_level_values("element")[0] == element_id, "The original index should still be as before"
    assert updated_branch_df.loc[(timestep, contingency, element_id, 1), "element_name"] == element_name, (
        "The element_name column should contain the translated name"
    )
    assert branch_df.loc[(timestep, contingency, element_id, 1), "element_name"] == element_name, (
        "The original element_name column should contain the translated name"
    )

    va_diff_df = get_empty_dataframe_from_model(VADiffResultSchema)
    va_diff_df.loc[(timestep, contingency, element_id), "va_diff"] = 5.0
    updated_va_diff_df = add_name_column(va_diff_df, element_mapping, index_level="element")
    assert updated_va_diff_df.index.get_level_values("element")[0] == element_id, "The index should still be as before"
    assert va_diff_df.index.get_level_values("element")[0] == element_id, "The original index should still be as before"
    assert updated_va_diff_df.loc[(timestep, contingency, element_id), "element_name"] == element_name, (
        "The element_name column should contain the translated name"
    )
    assert va_diff_df.loc[(timestep, contingency, element_id), "element_name"] == element_name, (
        "The original element_name column should contain the translated name"
    )


def _switch_contingency(contingency_id: str, switch_ids: list[str]) -> Contingency:
    return Contingency(
        id=contingency_id,
        elements=[GridElement(id=switch_id, name="", kind="switch", type=None) for switch_id in switch_ids],
    )


def test_translate_nminus1_components_for_powsybl_reads_a_switch_side_without_all_switches_its_contingency_opens() -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    coupler = "S1VL2_COUPLER"
    disconnector = "S1VL2_BBS1_COUPLER_DISCONNECTOR"
    # Retained, the disconnectors leave the coupler a bus of its own on each side: S1VL2_22 and S1VL2_23
    net.update_switches(id=[disconnector, "S1VL2_BBS2_COUPLER_DISCONNECTOR"], retained=[True, True])
    definition = Nminus1Definition(
        monitored_elements=[MonitoredElement(id=coupler, name="", kind="switch", type="SWITCH")],
        contingencies=[
            Contingency(id="BASECASE", elements=[]),
            _switch_contingency("coupler", [coupler]),
            _switch_contingency("coupler_and_disconnector", [coupler, disconnector]),
        ],
    )

    va_diff = translate_nminus1_components_for_powsybl(definition, net).blank_va_diff
    bus_columns = ["bus_breaker_bus1_id", "bus_breaker_bus2_id"]

    # Without the coupler each side is read at the busbar section its disconnector leads to
    assert va_diff.loc[("coupler", coupler), bus_columns].tolist() == ["S1VL2_0", "S1VL2_1"]
    # With its disconnector open too, the first side reaches no busbar section: it keeps its own bus, which has no
    # voltage. Read through the disconnector, the contingency would report the angle between the two busbars.
    assert va_diff.loc[("coupler_and_disconnector", coupler), bus_columns].tolist() == ["S1VL2_22", "S1VL2_1"]


def test_get_busbar_bus_breaker_buses_leaves_out_a_bus_cut_off_by_the_open_switches() -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    # Retained, the disconnectors leave the coupler a bus of its own on each side: S1VL2_22 and S1VL2_23
    net.update_switches(id=["S1VL2_BBS1_COUPLER_DISCONNECTOR", "S1VL2_BBS2_COUPLER_DISCONNECTOR"], retained=[True, True])

    assert get_busbar_bus_breaker_buses(net, ["S1VL2_22"]) == {"S1VL2_22": "S1VL2_0"}
    assert get_busbar_bus_breaker_buses(net, ["S1VL2_22"], open_switches=["S1VL2_COUPLER"]) == {"S1VL2_22": "S1VL2_0"}
    assert get_busbar_bus_breaker_buses(net, ["S1VL2_22"], open_switches=["S1VL2_BBS1_COUPLER_DISCONNECTOR"]) == {
        "S1VL2_22": "S1VL2_1"
    }
    assert (
        get_busbar_bus_breaker_buses(net, ["S1VL2_22"], open_switches=["S1VL2_COUPLER", "S1VL2_BBS1_COUPLER_DISCONNECTOR"])
        == {}
    )


def test_translate_nminus1_for_powsybl_warns_when_a_monitored_bus_is_in_no_reported_voltage_level() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = Nminus1Definition(
        monitored_elements=[MonitoredElement(id=bus_id, name="", kind="bus", type="BUS") for bus_id in ("B1", "B13", "B14")],
        contingencies=[
            Contingency(id="BASECASE", elements=[]),
            Contingency(id="L2-3-1", elements=[GridElement(id="L2-3-1", name="", kind="branch", type="LINE")]),
        ],
    )
    options = PowsyblAnalysisOptions(bus_voltage_levels=["VL1"], bus_voltage_levels_by_contingency={"L2-3-1": ["VL13"]})

    with structlog.testing.capture_logs() as cap_logs:
        translated = translate_nminus1_for_powsybl(definition, net, options=options)

    assert translated.monitored_elements["voltage_levels"] == ["VL1"]
    warnings = [log for log in cap_logs if log["event"] == "powsybl_monitored_bus_without_bus_voltage_level"]
    assert [log["bus_ids"] for log in warnings] == [["B14"]]


def test_translate_nminus1_for_powsybl_sets_the_options_of_known_contingencies() -> None:
    net = pypowsybl.network.create_ieee14()
    definition = Nminus1Definition(
        monitored_elements=[MonitoredElement(id="L1-2-1", name="", kind="branch", type="LINE")],
        contingencies=[
            Contingency(id="BASECASE", elements=[]),
            Contingency(id="L2-3-1", elements=[GridElement(id="L2-3-1", name="", kind="branch", type="LINE")]),
        ],
    )
    options = PowsyblAnalysisOptions(
        fill_no_impact_contingencies=True,
        slack_by_contingency={"L2-3-1": ["B8-G"], "typo": ["B8-G"]},
        bus_voltage_levels=["VL2", "VL1", "VL2"],
        bus_voltage_levels_by_contingency={"L2-3-1": ["VL14"], "other_typo": ["VL13"]},
    )

    with structlog.testing.capture_logs() as cap_logs:
        translated = translate_nminus1_for_powsybl(definition, net, options=options)

    assert translated.fill_no_impact_contingencies is True
    assert translated.slack_by_contingency == {"L2-3-1": ["B8-G"]}
    assert translated.bus_voltage_levels_by_contingency == {"L2-3-1": ["VL14"]}
    assert translated.monitored_elements["voltage_levels"] == ["VL1", "VL2"]
    warnings = [log for log in cap_logs if log["event"] == "powsybl_option_for_unknown_contingency"]
    assert [(log["option"], log["contingency_ids"]) for log in warnings] == [
        ("slack_by_contingency", ["typo"]),
        ("bus_voltage_levels_by_contingency", ["other_typo"]),
    ]
