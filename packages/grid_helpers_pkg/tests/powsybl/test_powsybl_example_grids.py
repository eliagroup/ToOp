# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import numpy as np
import pandapower
import pypowsybl
import pytest
from pypowsybl.loadflow import run_ac, run_dc
from pypowsybl.network import Network
from toop_engine_grid_helpers.powsybl.example_grids import (
    basic_node_breaker_network_powsybl,
    basic_node_breaker_network_powsybl_v2,
    create_busbar_outage_always_articulation_grid,
    create_complex_grid_battery_hvdc_svc_3w_trafo,
    create_complex_grid_nminus1_definition,
    create_complex_substation_layout_grid,
    create_lu_ucte_grid,
    grouped_pst_grid_example,
    parallel_pst_example,
    parallel_switch_edge_cases_node_breaker_network,
    powsybl_case30_with_psts,
    powsybl_case1354,
    powsybl_case9241,
    powsybl_extended_case57,
    three_node_pst_example,
)
from toop_engine_grid_helpers.powsybl.powsybl_helpers import load_pandapower_net_for_powsybl


def test_powsybl_case_30_with_psts_converges():
    net = powsybl_case30_with_psts()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_powsybl_extended_case57_converges():
    net = powsybl_extended_case57()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_powsybl_case9241_converges():
    net = powsybl_case9241()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_powsybl_case9241_fails_with_negative_trafos():
    pandapower_net = pandapower.networks.case9241pegase()
    with pytest.raises(ValueError) as e_info:
        load_pandapower_net_for_powsybl(pandapower_net, check_trafo_resistance=True)


def test_basic_node_breaker_network_powsybl_converges():
    net = basic_node_breaker_network_powsybl()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_basic_node_breaker_network_powsybl_v2_converges():
    net = basic_node_breaker_network_powsybl_v2()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_parallel_switch_edge_cases_node_breaker_network_converges() -> None:
    net = parallel_switch_edge_cases_node_breaker_network()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_create_complex_grid_battery_hvdc_svc_3w_trafo_converges():
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_create_complex_grid_nminus1_definition_matches_complex_grid() -> None:
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    ids_by_type = {
        "LINE": net.get_lines().index,
        "TIE_LINE": net.get_tie_lines().index,
        "HVDC_LINE": net.get_hvdc_lines().index,
        "TWO_WINDINGS_TRANSFORMER": net.get_2_windings_transformers().index,
        "THREE_WINDINGS_TRANSFORMER": net.get_3_windings_transformers().index,
        "SWITCH": net.get_switches().index,
    }
    definition = create_complex_grid_nminus1_definition()
    elements = [*definition.monitored_elements, *(element for c in definition.contingencies for element in c.elements)]
    assert [element.id for element in elements if element.id not in ids_by_type[element.type]] == []
    spps_ids = [condition.condition_element_unique_id for rule in definition.spps_rules for condition in rule.conditions]
    spps_ids += [action.measure_element_unique_id for rule in definition.spps_rules for action in rule.actions]
    assert set(spps_ids) <= set().union(*ids_by_type.values())


def test_create_complex_grid_battery_hvdc_svc_3w_trafo_has_be_ch_tie_line():
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()

    tie_lines = net.get_tie_lines(all_attributes=True)
    assert "Dangling_outbound + Dangling_ch_inbound" in tie_lines.index

    tie_line = tie_lines.loc["Dangling_outbound + Dangling_ch_inbound"]
    assert tie_line["boundary_line1_id"] == "Dangling_outbound"
    assert tie_line["boundary_line2_id"] == "Dangling_ch_inbound"


def test_create_complex_grid_has_nl_two_busbar_branch_station() -> None:
    """Ensure the NL station places three lines and one 3W transformer on busbar one."""
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()

    topology = net.get_node_breaker_topology("VL_NL_4_380")
    busbars = topology.nodes.loc[topology.nodes["connectable_type"] == "BUSBAR_SECTION"]
    connected_elements = topology.nodes.loc[topology.nodes["connectable_type"] != "BUSBAR_SECTION", "connectable_id"]
    switches = net.get_switches(all_attributes=True)
    loads = net.get_loads(all_attributes=True)

    assert set(busbars["connectable_id"]) == {"VL_NL_4_380_1_1", "VL_NL_4_380_2_1"}
    assert {element_id for element_id in connected_elements.dropna() if element_id} == {
        "Dangling_NL_4_1",
        "L_NL_4_2",
        "L_NL_4_3",
        "NL_4_3W",
    }
    assert not bool(switches.loc["VL_NL_4_380_BREAKER", "open"])
    assert switches.loc["NL_4_3W_HV_DISCONNECTOR_1", "node1"] == 0
    assert not bool(switches.loc["NL_4_3W_HV_DISCONNECTOR_1", "open"])
    assert switches.loc["NL_4_3W_HV_DISCONNECTOR_2", "node1"] == 1
    assert bool(switches.loc["NL_4_3W_HV_DISCONNECTOR_2", "open"])
    assert loads.loc[["load_NL_4_3W_LV", "load_NL_4_2", "load_NL_4_3"], "voltage_level_id"].to_dict() == {
        "load_NL_4_3W_LV": "VL_NL_4_70",
        "load_NL_4_2": "VL_NL_2_380",
        "load_NL_4_3": "VL_NL_3_380",
    }
    assert (loads.loc[["load_NL_4_3W_LV", "load_NL_4_2", "load_NL_4_3"], "p0"] == 10.0).all()
    assert (
        net.get_boundary_lines(all_attributes=True).loc["Dangling_NL_4_1_remote", "voltage_level_id"]
        == "VL_GB_NL_4_REMOTE_380"
    )
    assert run_ac(net)[0].status_text == "Converged"
    assert (net.get_lines(all_attributes=True).loc[["L_NL_4_2", "L_NL_4_3"], "p1"].abs() > 1e-3).all()
    assert np.isfinite(net.get_boundary_lines(all_attributes=True).loc["Dangling_NL_4_1", "p"])
    assert abs(net.get_3_windings_transformers(all_attributes=True).loc["NL_4_3W", "p1"]) > 1e-3


def test_create_complex_grid_has_nl_deep_island_feeder() -> None:
    """Ensure the deep feeder reaches its terminal generator through seven serial lines in the GB area."""
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    feeder_branch_ids = [f"L_NL_5_{index}" for index in range(1, 8)]

    assert net.get_generators(all_attributes=True).loc["GEN_GB_deep_island", "voltage_level_id"] == "VL_GB_7_380"
    assert net.get_loads(all_attributes=True).loc["load_GB_deep_island", "voltage_level_id"] == "VL_GB_1_380"
    assert net.get_lines(all_attributes=True).loc["L_NL_5_1", "voltage_level1_id"] == "VL_NL_5_380"
    assert net.get_lines(all_attributes=True).loc["L_NL_5_ROOT", "bus1_id"] != "VL_NL_380_1_1"
    assert run_ac(net)[0].status_text == "Converged"
    assert (net.get_lines(all_attributes=True).loc[feeder_branch_ids, "p1"].abs() > 1e-3).all()


LU_COUPLER_ID = "1MITTE11 1MITTE12 1"
LU_SPLIT_RELIEVED_LINE_IDS = {"1NORD_11 1MITTE11 1", "1MITTE12 1STADT11 1", "1MITTE12 1STADT11 2"}


def _overloaded_lu_line_ids(net: Network, run_dc_analysis: bool) -> set[str]:
    """Return the LU lines with a current limit violation in N-0 or in any LU line outage."""
    lu_line_ids = [line_id for line_id in net.get_lines().index if line_id.startswith("1")]
    analysis = pypowsybl.security.create_analysis()
    analysis.add_single_element_contingencies(lu_line_ids)
    result = analysis.run_dc(net) if run_dc_analysis else analysis.run_ac(net)
    violations = result.limit_violations.reset_index()
    return set(violations.loc[violations["subject_id"].isin(lu_line_ids), "subject_id"])


def test_lu_ucte_grid_exports_xnode_injections_when_standalone() -> None:
    net = create_lu_ucte_grid()

    assert run_ac(net)[0].status_text == "Converged"
    boundary_lines = net.get_boundary_lines(all_attributes=True)
    assert boundary_lines["pairing_key"].to_dict() == {"1WEST_11 XBE_LU11 1": "XBE_LU11", "1OST__11 XDE_LU11 1": "XDE_LU11"}
    assert boundary_lines["p"].to_numpy() == pytest.approx([16.0, 10.0], abs=0.1)
    assert set(net.get_substations()["country"]) == {"LU"}


@pytest.mark.parametrize("run_dc_analysis", [False, True], ids=["ac", "dc"])
def test_lu_ucte_grid_n1_overloads_relieved_when_mitte_coupler_opens(run_dc_analysis: bool) -> None:
    net = create_lu_ucte_grid()
    assert net.get_switches().loc[LU_COUPLER_ID, "kind"] == "BREAKER"

    assert _overloaded_lu_line_ids(net, run_dc_analysis) == LU_SPLIT_RELIEVED_LINE_IDS
    net.update_switches(id=LU_COUPLER_ID, open=True)
    assert _overloaded_lu_line_ids(net, run_dc_analysis) == set()


def test_create_complex_grid_has_unpaired_lu_boundary_lines() -> None:
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()

    boundary_lines = net.get_boundary_lines(all_attributes=True).loc[["Dangling_LU_BE", "Dangling_LU_DE"]]
    assert boundary_lines["pairing_key"].to_list() == ["XBE_LU11", "XDE_LU11"]
    assert boundary_lines["voltage_level_id"].to_list() == ["VL_HV_gen", "VL_DE_1"]
    assert not boundary_lines["paired"].any()
    assert (boundary_lines[["p0", "q0"]] == 0.0).all().all()


def test_complex_grid_merged_with_lu_ucte_grid_has_small_border_flow(complex_grid_merged_with_lu_ucte: Network) -> None:
    net = complex_grid_merged_with_lu_ucte

    assert run_ac(net)[0].status_text == "Converged"
    boundary_lines = net.get_boundary_lines(all_attributes=True)
    assert boundary_lines.loc[["Dangling_LU_BE", "Dangling_LU_DE"], "tie_line_id"].to_list() == [
        "1WEST_11 XBE_LU11 1 + Dangling_LU_BE",
        "1OST__11 XDE_LU11 1 + Dangling_LU_DE",
    ]
    # LU exports its share of the distributed slack: some flow over the border, but far below the 1000 A tie limits
    assert boundary_lines.loc[["1WEST_11 XBE_LU11 1", "1OST__11 XDE_LU11 1"], "p"].to_numpy() == pytest.approx(
        [16.5, 9.6], abs=1.0
    )


def test_complex_grid_merged_with_lu_ucte_grid_adds_no_n0_violation(complex_grid_merged_with_lu_ucte: Network) -> None:
    standalone_net = create_complex_grid_battery_hvdc_svc_3w_trafo()

    standalone_violations = pypowsybl.security.create_analysis().run_ac(standalone_net).limit_violations
    merged_violations = pypowsybl.security.create_analysis().run_ac(complex_grid_merged_with_lu_ucte).limit_violations
    # The complex grid's only N-0 violation is its overloaded CH tie line, the merge must not add any
    assert set(standalone_violations.index.get_level_values("subject_id")) == {"Dangling_outbound + Dangling_ch_inbound"}
    assert merged_violations.index.equals(standalone_violations.index)


def test_complex_grid_merged_with_lu_ucte_grid_n1_overloads_relieved_when_mitte_coupler_opens(
    complex_grid_merged_with_lu_ucte: Network,
) -> None:
    net = complex_grid_merged_with_lu_ucte

    assert _overloaded_lu_line_ids(net, run_dc_analysis=False) == LU_SPLIT_RELIEVED_LINE_IDS
    net.update_switches(id=LU_COUPLER_ID, open=True)
    assert _overloaded_lu_line_ids(net, run_dc_analysis=False) == set()


def test_create_complex_grid_battery_hvdc_svc_3w_trafo_nonlinear_psts_vary_rho() -> None:
    nonlinear_net = create_complex_grid_battery_hvdc_svc_3w_trafo(linear_pst=np.array([False, False, False]))
    nonlinear_steps = nonlinear_net.get_phase_tap_changer_steps(attributes=["rho"])

    found_rho_values = 0
    for pst_id in nonlinear_steps.index.get_level_values("id").unique():
        rho_values = nonlinear_steps.loc[pst_id]["rho"].to_numpy(dtype=float)
        if not np.allclose(rho_values, rho_values[0]):
            found_rho_values += 1
    assert found_rho_values >= 2, "Expected at least 2 phase tap changers with varying rho values with this configuration."

    linear_net = create_complex_grid_battery_hvdc_svc_3w_trafo(linear_pst=np.array([True, True, True]))
    linear_steps = linear_net.get_phase_tap_changer_steps(attributes=["rho"])

    # Note, if rho changes, it is not linear anymore and therefore tests that expect linearity would fail.
    for pst_id in linear_steps.index.get_level_values("id").unique():
        rho_values = linear_steps.loc[pst_id]["rho"].to_numpy(dtype=float)
        assert np.allclose(rho_values, rho_values[0])


def test_create_complex_substation_layout_grid_converges():
    net = create_complex_substation_layout_grid()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_create_busbar_outage_always_articulation_grid_converges():
    net = create_busbar_outage_always_articulation_grid()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_powsybl_case1354_converges():
    net = powsybl_case1354()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"


def test_three_node_pst_example_converges():
    net = three_node_pst_example()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"
    assert len(net.get_operational_limits())


def test_parallel_pst_example_converges():
    net = parallel_pst_example()
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"
    assert len(net.get_operational_limits())


@pytest.mark.parametrize(
    "linear_pst",
    [[True, True, True, True], [False, False, False, False], [True, False, True, False], [False, True, False, True], None],
)
def test_grouped_pst_grid_example(linear_pst):
    net = grouped_pst_grid_example(linear_pst=linear_pst)
    result_dc = run_dc(net)
    assert result_dc[0].status_text == "Converged"
    result_ac = run_ac(net)
    assert result_ac[0].status_text == "Converged"
    assert len(net.get_operational_limits())
