# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from copy import deepcopy

import pypowsybl
import pytest
from pypowsybl.network import Network
from toop_engine_grid_helpers.powsybl.example_grids import (
    basic_node_breaker_network_powsybl,
    create_complex_grid_with_tee_point,
)
from toop_engine_grid_helpers.powsybl.voltage_angle_limits import (
    add_voltage_angle_limits,
    get_voltage_angle_limit_pairs,
)

TEE_PAIR_IDS = {
    "va_2W_MV_HV_1__L8",
    "va_2W_MV_HV_1__L9",
    "va_L8__L9",
}
OUT_OF_SERVICE_LINE_PAIR_ID = "va_LINE_out_of_service"


@pytest.fixture(scope="session")
def _tee_grid() -> Network:
    return create_complex_grid_with_tee_point()


@pytest.fixture
def tee_grid(_tee_grid: Network) -> Network:
    return deepcopy(_tee_grid)


def test_get_voltage_angle_limit_pairs_returns_all_tee_pairs_when_one_leg_breaker_is_open(tee_grid: Network) -> None:
    tee_grid.update_switches(id="L82_BREAKER", open=True)

    pairs = get_voltage_angle_limit_pairs(tee_grid)

    assert set(pairs.index) == TEE_PAIR_IDS | {OUT_OF_SERVICE_LINE_PAIR_ID}
    a_c = pairs.loc["va_2W_MV_HV_1__L8"]
    assert (a_c.from_breaker_id, a_c.to_breaker_id) == ("2W_MV_HV_11_BREAKER", "L82_BREAKER")
    assert (a_c.from_element_id, a_c.to_element_id) == ("VL_2W_MV_HV_HV_1_2", "VL_2W_MV_HV_MV_1_1")
    assert (a_c.from_nominal_v, a_c.to_nominal_v) == (380.0, 110.0)
    a_b = pairs.loc["va_L8__L9"]
    assert (a_b.from_element_id, a_b.to_element_id) == ("VL_2W_MV_HV_MV_1_1", "VL_2W_MV_HV_MV_2_1")


def test_get_voltage_angle_limit_pairs_returns_no_tee_pair_when_all_tee_breakers_are_closed(tee_grid: Network) -> None:
    pairs = get_voltage_angle_limit_pairs(tee_grid)

    assert set(pairs.index) == {OUT_OF_SERVICE_LINE_PAIR_ID}


def test_get_voltage_angle_limit_pairs_restores_retained_flags(tee_grid: Network) -> None:
    retained_before = tee_grid.get_switches(attributes=["retained"])["retained"]
    assert not retained_before.all()

    get_voltage_angle_limit_pairs(tee_grid)

    assert tee_grid.get_switches(attributes=["retained"])["retained"].equals(retained_before)


def test_get_voltage_angle_limit_pairs_returns_coupler_busbars_when_coupler_is_open() -> None:
    net = basic_node_breaker_network_powsybl()
    net.update_switches(id="VL1_BREAKER", open=True)

    pairs = get_voltage_angle_limit_pairs(net)

    assert list(pairs.index) == ["va_VL1_BREAKER"]
    coupler = pairs.loc["va_VL1_BREAKER"]
    assert (coupler.from_breaker_id, coupler.to_breaker_id) == ("VL1_BREAKER", "VL1_BREAKER")
    assert {coupler.from_element_id, coupler.to_element_id} == {"BBS1_1", "BBS1_2"}
    assert (coupler.from_side, coupler.to_side) == ("", "")


def test_get_voltage_angle_limit_pairs_returns_busbars_of_both_stations_when_line_is_open_at_both_ends() -> None:
    net = basic_node_breaker_network_powsybl()
    net.update_switches(id=["L11_BREAKER", "L12_BREAKER"], open=[True, True])

    pairs = get_voltage_angle_limit_pairs(net)

    assert list(pairs.index) == ["va_L1"]
    line = pairs.loc["va_L1"]
    assert (line.from_element_id, line.to_element_id) == ("BBS1_1", "BBS2_1")
    assert (line.from_nominal_v, line.to_nominal_v) == (225.0, 225.0)
    assert (line.from_breaker_id, line.to_breaker_id) == ("L11_BREAKER", "L12_BREAKER")


def test_get_voltage_angle_limit_pairs_returns_busbar_behind_closed_disconnector_when_it_is_retained() -> None:
    """A retained disconnector keeps its own buses in the bus-breaker view, the busbar is still reached through it."""
    net = basic_node_breaker_network_powsybl()
    net.update_switches(id=["L11_BREAKER", "L12_BREAKER"], open=[True, True])
    net.update_switches(id="L11_DISCONNECTOR_4_0", retained=True)

    pairs = get_voltage_angle_limit_pairs(net)

    assert list(pairs.index) == ["va_L1"]
    assert (pairs.loc["va_L1"].from_element_id, pairs.loc["va_L1"].to_element_id) == ("BBS1_1", "BBS2_1")


def test_get_voltage_angle_limit_pairs_names_pair_by_breakers_when_no_branch_is_behind_them(tee_grid: Network) -> None:
    """The middle of a coupler with two breakers in series is an outage group without a branch."""
    tee_grid.update_switches(id="NL_1_COUPLER_BREAKER_1", open=True)

    pairs = get_voltage_angle_limit_pairs(tee_grid)

    assert set(pairs.index) == {"va_NL_1_COUPLER_BREAKER_1__NL_1_COUPLER_BREAKER_2", OUT_OF_SERVICE_LINE_PAIR_ID}


def test_get_voltage_angle_limit_pairs_names_pairs_by_breakers_when_branch_names_collide() -> None:
    """A second breaker from the L1 bay to BBS1_2, like a breaker-and-a-half scheme, gives three pairs of L1."""
    net = basic_node_breaker_network_powsybl()
    net.create_switches(
        id=["L11_BREAKER_B", "L11_DISCONNECTOR_B"],
        voltage_level_id=["VL1", "VL1"],
        node1=[3, 50],
        node2=[50, 1],
        kind=["BREAKER", "DISCONNECTOR"],
        open=[True, False],
    )

    pairs = get_voltage_angle_limit_pairs(net)

    assert set(pairs.index) == {
        "va_L11_BREAKER__L11_BREAKER_B",
        "va_L11_BREAKER__L12_BREAKER",
        "va_L11_BREAKER_B__L12_BREAKER",
    }


def test_get_voltage_angle_limit_pairs_returns_no_pair_when_the_bay_is_cut_off_from_its_busbar() -> None:
    net = basic_node_breaker_network_powsybl()
    net.update_switches(id=["L11_BREAKER", "L11_DISCONNECTOR_4_0"], open=[True, True])

    pairs = get_voltage_angle_limit_pairs(net)

    assert pairs.empty


def test_get_voltage_angle_limit_pairs_returns_bus_elements_when_bus_breaker_coupler_is_open() -> None:
    net = pypowsybl.network.create_ieee14()
    net.create_buses(id="B1_2", voltage_level_id="VL1")
    net.create_loads(id="LOAD_B1_2", voltage_level_id="VL1", bus_id="B1_2", p0=0.0, q0=0.0)
    net.create_switches(id="COUPLER_B1", voltage_level_id="VL1", bus1_id="B1", bus2_id="B1_2", kind="BREAKER", open=True)

    pairs = get_voltage_angle_limit_pairs(net)

    assert list(pairs.index) == ["va_COUPLER_B1"]
    coupler = pairs.loc["va_COUPLER_B1"]
    assert (coupler.from_element_id, coupler.from_side) == ("B1-G", "")
    assert (coupler.to_element_id, coupler.to_side) == ("LOAD_B1_2", "")


def test_add_voltage_angle_limits_uses_the_stricter_voltage_band_of_a_pair(tee_grid: Network) -> None:
    tee_grid.update_switches(id="L82_BREAKER", open=True)

    added = add_voltage_angle_limits(tee_grid, limit_by_nominal_v={0.0: 60.0, 300.0: 30.0})

    angle_limits = tee_grid.get_voltage_angle_limits()
    assert set(angle_limits.index) == set(added.index) == TEE_PAIR_IDS | {OUT_OF_SERVICE_LINE_PAIR_ID}
    assert angle_limits.loc["va_2W_MV_HV_1__L8", "high_limit"] == 30.0
    assert angle_limits.loc["va_2W_MV_HV_1__L8", "low_limit"] == -30.0
    assert angle_limits.loc["va_L8__L9", "high_limit"] == 60.0
    assert angle_limits.loc["va_L8__L9", "from_element_id"] == "VL_2W_MV_HV_MV_1_1"


def test_add_voltage_angle_limits_skips_pairs_below_the_lowest_voltage_band(tee_grid: Network) -> None:
    tee_grid.update_switches(id="L82_BREAKER", open=True)

    added = add_voltage_angle_limits(tee_grid, limit_by_nominal_v={300.0: 30.0})

    assert added.empty
    assert tee_grid.get_voltage_angle_limits().empty


def test_add_voltage_angle_limits_reports_tee_pairs_across_buses_in_the_violation_table(tee_grid: Network) -> None:
    """The busbars of L82 and L92 are coupled into one bus, so their pair has no angle and is no violation."""
    tee_grid.update_switches(id="L82_BREAKER", open=True)
    add_voltage_angle_limits(tee_grid, limit_by_nominal_v={0.0: 1e-4})

    analysis = pypowsybl.security.create_analysis()
    analysis.add_single_element_contingency("L3", "contingency_L3")
    violations = analysis.run_ac(tee_grid).limit_violations
    angle_violations = violations[violations.limit_type.isin(["LOW_VOLTAGE_ANGLE", "HIGH_VOLTAGE_ANGLE"])]

    subjects_per_contingency = angle_violations.reset_index().groupby("contingency_id")["subject_id"].apply(set)
    across_buses = TEE_PAIR_IDS - {"va_L8__L9"}
    assert subjects_per_contingency.loc[""] & TEE_PAIR_IDS == across_buses
    assert subjects_per_contingency.loc["contingency_L3"] & TEE_PAIR_IDS == across_buses
