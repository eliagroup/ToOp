# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from dataclasses import replace
from pathlib import Path

import numpy as np
import pypowsybl
import pytest
from fsspec.implementations.local import LocalFileSystem
from pypowsybl.network import Network
from toop_engine_grid_helpers.powsybl.example_grids import create_complex_grid_battery_hvdc_svc_3w_trafo, create_lu_ucte_grid
from toop_engine_importer.pypowsybl_import import powsybl_masks
from toop_engine_importer.pypowsybl_import.relevant_stations import get_switchable_buses
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
    RelevantStationRules,
)


def test_create_default_network_masks():
    network = pypowsybl.network.create_micro_grid_be_network()
    masks = powsybl_masks.create_default_network_masks(network)
    assert isinstance(masks, powsybl_masks.NetworkMasks)
    assert isinstance(masks.relevant_subs, np.ndarray)
    assert isinstance(masks.line_for_nminus1, np.ndarray)
    assert isinstance(masks.line_for_relieve, np.ndarray)
    assert isinstance(masks.line_overload_weight, np.ndarray)
    assert isinstance(masks.line_disconnectable, np.ndarray)
    assert isinstance(masks.trafo_for_nminus1, np.ndarray)
    assert isinstance(masks.trafo_for_relieve, np.ndarray)
    assert isinstance(masks.trafo_overload_weight, np.ndarray)
    assert isinstance(masks.trafo_disconnectable, np.ndarray)
    assert isinstance(masks.trafo_controllable, np.ndarray)
    assert isinstance(masks.trafo_n0_n1_max_diff_factor, np.ndarray)
    assert isinstance(masks.tie_line_for_relieve, np.ndarray)
    assert isinstance(masks.tie_line_for_nminus1, np.ndarray)
    assert isinstance(masks.tie_line_overload_weight, np.ndarray)
    assert isinstance(masks.tie_line_disconnectable, np.ndarray)
    assert isinstance(masks.boundary_line_for_nminus1, np.ndarray)
    assert isinstance(masks.generator_for_nminus1, np.ndarray)
    assert isinstance(masks.load_for_nminus1, np.ndarray)
    assert isinstance(masks.switch_for_nminus1, np.ndarray)
    assert isinstance(masks.switch_for_relieve, np.ndarray)


def test_get_mask_for_area_codes_ors_the_voltage_level_columns_when_codes_mixed() -> None:
    network = create_complex_grid_battery_hvdc_svc_3w_trafo()
    network.merge(create_lu_ucte_grid())
    lines = network.get_lines(attributes=["voltage_level1_id", "voltage_level2_id"])
    lu_lines = lines.index.str.startswith("1")

    assert np.array_equal(powsybl_masks.get_mask_for_area_codes(network, lines, ["1"], "voltage_level1_id"), lu_lines)
    assert np.array_equal(
        powsybl_masks.get_mask_for_area_codes(network, lines, ["LU"], "voltage_level1_id", "voltage_level2_id"), lu_lines
    )
    assert not powsybl_masks.get_mask_for_area_codes(network, lines, ["D8"], "voltage_level1_id").any()
    assert powsybl_masks.get_mask_for_area_codes(network, lines, [""], "voltage_level1_id").all()


def test_update_bus_masks_node_breaker_select_station(basic_node_breaker_network_powsybl_grid: Network):
    network = basic_node_breaker_network_powsybl_grid
    buses = network.get_buses(attributes=[])
    importer_parameters = CgmesImporterParameters(
        grid_model_file=Path("cgmes_file.zip"),
        data_folder="data_folder",
        area_settings=AreaSettings(cutoff_voltage=220, control_area=["BE"], view_area=["BE"], nminus1_area=["BE"]),
    )
    default_masks = powsybl_masks.create_default_network_masks(network)
    updated_masks = powsybl_masks.update_bus_masks(default_masks, network, importer_parameters)

    expected_bus_mask = np.array([True, True, True, False, False])
    assert np.array_equal(updated_masks.relevant_subs, expected_bus_mask)
    busbar_sections = network.get_busbar_sections(attributes=["voltage_level_id"])
    expected_busbar_mask = (
        powsybl_masks.get_voltage_from_voltage_level_id(network, busbar_sections["voltage_level_id"])
        >= importer_parameters.area_settings.cutoff_voltage
    ) & powsybl_masks.get_mask_for_area_codes(
        network,
        busbar_sections,
        importer_parameters.area_settings.nminus1_area,
        "voltage_level_id",
    )
    assert np.array_equal(updated_masks.busbar_for_nminus1, expected_busbar_mask)

    # make sure the slack is removed from relevant subs
    lf_result, *_ = pypowsybl.loadflow.run_dc(network)
    network_masks = powsybl_masks.make_masks(
        network=network,
        slack_id=lf_result.reference_bus_id,
        importer_parameters=importer_parameters,
    )
    expected_bus_mask_no_slack = np.array([False, True, True, False, False])
    assert np.array_equal(network_masks.relevant_subs, expected_bus_mask_no_slack)
    expected_busbar_mask_no_slack = (
        expected_busbar_mask
        & ~network.get_busbar_sections(attributes=["bus_id"])["bus_id"].isin([lf_result.reference_bus_id]).to_numpy()
    )
    assert np.array_equal(network_masks.busbar_for_nminus1, expected_busbar_mask_no_slack)

    importer_parameters.select_by_voltage_level_id_list = list(network.get_voltage_levels().index)
    updated_masks = powsybl_masks.update_bus_masks(default_masks, network, importer_parameters)
    assert np.array_equal(updated_masks.relevant_subs, expected_bus_mask)

    importer_parameters.select_by_voltage_level_id_list = list(network.get_voltage_levels().index)[:2]
    updated_masks = powsybl_masks.update_bus_masks(default_masks, network, importer_parameters)
    expected_bus_mask = np.array([True, True, False, False, False])
    assert np.array_equal(updated_masks.relevant_subs, expected_bus_mask)

    # make sure the slack is removed from relevant subs
    lf_result, *_ = pypowsybl.loadflow.run_dc(network)

    network_masks = powsybl_masks.make_masks(
        network=network,
        slack_id=lf_result.reference_bus_id,
        importer_parameters=importer_parameters,
    )
    expected_bus_mask_no_slack = np.array([False, True, False, False, False])
    assert np.array_equal(network_masks.relevant_subs, expected_bus_mask_no_slack)

    # test independent of area codes
    importer_parameters.area_settings.control_area = ["FR"]
    importer_parameters.area_settings.cutoff_voltage = 1000
    importer_parameters.select_by_voltage_level_id_list = list(network.get_voltage_levels().index)[:2]
    updated_masks = powsybl_masks.update_bus_masks(default_masks, network, importer_parameters)
    expected_bus_mask = np.array([True, True, False, False, False])
    assert np.array_equal(updated_masks.relevant_subs, expected_bus_mask)


def test_make_masks_node_breaker(
    basic_node_breaker_network_powsybl_not_disconnectable, cgmes_importer_parameters: CgmesImporterParameters
):
    network = basic_node_breaker_network_powsybl_not_disconnectable
    buses = network.get_buses(attributes=[])
    default_masks = powsybl_masks.create_default_network_masks(network)
    lf_result, *_ = pypowsybl.loadflow.run_dc(network)
    masks = powsybl_masks.make_masks(
        network=network, slack_id=lf_result.reference_bus_id, importer_parameters=cgmes_importer_parameters
    )
    assert powsybl_masks.validate_network_masks(masks, default_masks)
    busbar_sections = network.get_busbar_sections(attributes=["bus_id", "voltage_level_id"])
    expected_busbar_mask = (
        powsybl_masks.get_voltage_from_voltage_level_id(network, busbar_sections["voltage_level_id"])
        >= cgmes_importer_parameters.area_settings.cutoff_voltage
    ) & powsybl_masks.get_mask_for_area_codes(
        network,
        busbar_sections,
        cgmes_importer_parameters.area_settings.nminus1_area,
        "voltage_level_id",
    )
    expected_busbar_mask &= ~busbar_sections["bus_id"].isin([lf_result.reference_bus_id]).to_numpy()
    assert np.array_equal(masks.busbar_for_nminus1, expected_busbar_mask)
    assert (
        not network.get_busbar_sections(attributes=["bus_id"])["bus_id"][masks.busbar_for_nminus1]
        .isin([lf_result.reference_bus_id])
        .any()
    )


def test_update_masks_from_power_factory_contingency_file_with_busbar_ids(
    basic_node_breaker_network_powsybl_grid: Network,
    cgmes_importer_parameters: CgmesImporterParameters,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    network = basic_node_breaker_network_powsybl_grid
    busbar_sections = network.get_busbar_sections(attributes=["bus_id", "voltage_level_id"])
    selected_bus_id = str(busbar_sections.iloc[0]["bus_id"])

    contingency_file = tmp_path_factory.mktemp("contingency_busbar_file") / "contingency.csv"
    contingency_file.write_text(
        """index;contingency_name;contingency_id;power_factory_grid_model_name;power_factory_grid_model_fid;power_factory_grid_model_rdf_id;power_factory_element_type
1;busbar;1;{bus_id};{bus_id};{bus_id};BUS
""".format(bus_id=selected_bus_id)
    )
    cgmes_importer_parameters.contingency_list_file = contingency_file

    default_masks = powsybl_masks.create_default_network_masks(network)
    network_masks = powsybl_masks.update_masks_from_power_factory_contingency_list_file(
        network_masks=default_masks,
        network=network,
        importer_parameters=cgmes_importer_parameters,
        filesystem=LocalFileSystem(),
    )

    expected_busbar_mask = (
        powsybl_masks.get_voltage_from_voltage_level_id(network, busbar_sections["voltage_level_id"])
        >= cgmes_importer_parameters.area_settings.cutoff_voltage
    ) & busbar_sections["bus_id"].isin([selected_bus_id]).to_numpy()
    assert np.array_equal(network_masks.busbar_for_nminus1, expected_busbar_mask)


def test_get_switchable_buses_selects_listed_two_busbar_station_when_node_breaker() -> None:
    """The voltage-level list replaces the area and the cutoff; S1VL2 is the only station with two busbar sections."""
    network = pypowsybl.network.create_four_substations_node_breaker_network_with_extensions()
    relaxed_rules = RelevantStationRules(min_connected_branches=1, min_connected_elements=1)

    assert get_switchable_buses(network, ["S"], cutoff_voltage=0, relevant_station_rules=relaxed_rules) == []
    assert get_switchable_buses(network, [""], cutoff_voltage=0, relevant_station_rules=relaxed_rules) == ["S1VL2_0"]
    assert get_switchable_buses(
        network,
        ["DE"],
        cutoff_voltage=1000,
        select_by_voltage_level_id_list=["S1VL1", "S1VL2", "S4VL1"],
        relevant_station_rules=relaxed_rules,
    ) == ["S1VL2_0"]


def test_get_switchable_buses_no_switches():
    network = pypowsybl.network.create_four_substations_node_breaker_network_with_extensions()
    switches = network.get_switches()
    network.remove_elements(switches.index)
    relaxed_rules = RelevantStationRules(min_connected_branches=1, min_connected_elements=1)
    buses = get_switchable_buses(network, [""], cutoff_voltage=0, relevant_station_rules=relaxed_rules)
    assert len(buses) == 0


def test_remove_slack_from_relevant_subs(ucte_file_with_border):
    network = pypowsybl.network.load(ucte_file_with_border)
    default_masks = powsybl_masks.create_default_network_masks(network)
    bus_df = network.get_buses(attributes=[])
    network_masks = replace(
        default_masks,
        relevant_subs=np.ones(len(bus_df), dtype=bool),
    )
    lf_result, *_ = pypowsybl.loadflow.run_dc(network)
    result = powsybl_masks.remove_slack_from_relevant_subs(network_masks, network, slack_id=lf_result.reference_bus_id)
    expected = np.array(
        [True, True, True, True, True, True, True, True, False, True, True, True, True, True, True, True, True]
    )
    assert np.array_equal(result.relevant_subs, expected)


def test_is_disconnectable(basic_node_breaker_network_powsybl_not_disconnectable):
    network = basic_node_breaker_network_powsybl_not_disconnectable
    res = powsybl_masks._is_disconnectable(network, ["not_disconnectable_line"])
    assert np.array_equal(res, np.array([False]))
    res = powsybl_masks._is_disconnectable(network, ["L1", "not_disconnectable_line"])
    assert np.array_equal(res, np.array([True, False]))
