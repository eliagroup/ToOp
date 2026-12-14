# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path

import numpy as np
import pandas as pd
import pypowsybl
import pypowsybl.loadflow.impl
import pypowsybl.loadflow.impl.loadflow
import pytest
import structlog
from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_dc_solver.example_grids import case30_with_psts_powsybl
from toop_engine_dc_solver.preprocess.convert_to_jax import load_grid
from toop_engine_dc_solver.preprocess.network_data import (
    extract_network_data_from_interface,
    validate_network_data,
)
from toop_engine_dc_solver.preprocess.powsybl.powsybl_backend import PowsyblBackend
from toop_engine_dc_solver.preprocess.powsybl.powsybl_helpers import replace_small_reactances
from toop_engine_dc_solver.preprocess.preprocess import preprocess
from toop_engine_grid_helpers.powsybl.example_grids import (
    create_complex_grid_battery_hvdc_svc_3w_trafo,
)
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters
from toop_engine_importer.pypowsybl_import import preprocessing
from toop_engine_interfaces.folder_structure import (
    PREPROCESSING_PATHS,
)
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
)
from toop_engine_interfaces.nminus1_definition import (
    Contingency,
    GridElement,
    LoadingConstraint,
    MonitoredElement,
    Nminus1Definition,
    load_nminus1_definition,
    save_nminus1_definition,
)


def test_get_branches(powsybl_case57_folder_xiidm: Path) -> None:
    filesystem_dir_powsybl = DirFileSystem(str(powsybl_case57_folder_xiidm))
    backend = PowsyblBackend(filesystem_dir_powsybl)
    n_branches = len(backend.get_branch_ids())
    n_timesteps = 1

    assert backend.get_from_nodes().shape == (n_branches,)
    assert backend.get_to_nodes().shape == (n_branches,)
    assert backend.get_susceptances().shape == (n_branches,)
    assert np.all(np.abs(backend.get_susceptances()) > 1e-10)
    basecase_dc_flows = backend.get_basecase_dc_branch_flows()
    assert basecase_dc_flows.shape == (n_timesteps, n_branches)
    assert np.all(np.isfinite(basecase_dc_flows))
    assert np.allclose(basecase_dc_flows[0], -backend._get_branches()["p1"].values)
    assert backend.get_max_mw_flows().shape == (n_timesteps, n_branches)
    assert backend.get_max_mw_flows_n_1().shape == (n_timesteps, n_branches)
    assert backend.get_overload_weights().shape == (n_branches,)
    assert len(backend.get_branch_ids()) == n_branches
    assert len(backend.get_branch_names()) == n_branches
    assert len(backend.get_branch_types()) == n_branches
    assert backend.get_branches_in_maintenance().shape == (n_timesteps, n_branches)
    assert backend.get_disconnectable_branch_mask().shape == (n_branches,)
    assert backend.get_outaged_branch_mask().shape == (n_branches,)
    assert len(backend.get_branch_loading_constraints()) == n_branches
    psts = backend.net.get_phase_tap_changers()
    pst_trafos = backend.net.get_2_windings_transformers().loc[psts.index]
    out_of_services_psts = ~pst_trafos.connected1 | ~pst_trafos.connected2
    node_ids = backend.get_node_ids()
    masked_nodes = ~(pst_trafos.bus1_id.isin(node_ids) & pst_trafos.bus2_id.isin(node_ids))
    assert backend.get_phase_shift_mask().shape == (n_branches,)
    assert backend.get_phase_shift_mask().sum() == backend.net.get_phase_tap_changers().shape[0] - sum(
        masked_nodes | out_of_services_psts
    )
    assert backend.get_shift_angles().shape == (n_timesteps, n_branches)
    assert np.all(backend.get_shift_angles()[0, ~backend.get_phase_shift_mask()] == 0.0)
    ac_dc_diff = backend.get_ac_dc_mismatch()
    assert ac_dc_diff.shape == (n_timesteps, n_branches)
    assert np.sum(ac_dc_diff == 0) < 10
    assert np.all(np.isfinite(ac_dc_diff))


def _branch_outage(contingency_id: str, *branch_ids: str) -> Contingency:
    """Build a contingency that outages the given lines together."""
    return Contingency(
        id=contingency_id, elements=[GridElement(id=branch_id, type="LINE", kind="branch") for branch_id in branch_ids]
    )


def _replace_importer_definition(folder: Path, *contingencies: Contingency) -> Nminus1Definition:
    """Overwrite the importer's N-1 definition in ``folder`` with the given contingencies and return it."""
    definition = Nminus1Definition(monitored_elements=[], contingencies=list(contingencies), id_type="powsybl")
    save_nminus1_definition(folder / PREPROCESSING_PATHS["nminus1_definition_file_path"], definition)
    return definition


def test_monitored_flags_and_weights_are_read_from_nminus1_definition(powsybl_case57_folder_xiidm: Path) -> None:
    definition_path = powsybl_case57_folder_xiidm / PREPROCESSING_PATHS["nminus1_definition_file_path"]
    branch_ids = PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm))).get_branch_ids()
    relieve_id, hold_id, relieve_hold_id, cap_id, unmonitored_id = branch_ids[:5]
    definition = load_nminus1_definition(definition_path)
    monitored_elements = [
        MonitoredElement(
            id=relieve_id, type="LINE", kind="branch", loading_constraint=LoadingConstraint.RELIEVE, weight=2.0
        ),
        MonitoredElement(id=hold_id, type="LINE", kind="branch", loading_constraint=LoadingConstraint.HOLD, weight=3.0),
        MonitoredElement(
            id=relieve_hold_id,
            type="LINE",
            kind="branch",
            loading_constraint=LoadingConstraint.RELIEVE_HOLD,
            weight=4.0,
        ),
        MonitoredElement(id=cap_id, type="LINE", kind="branch", loading_constraint=LoadingConstraint.CAP, weight=5.0),
    ]
    save_nminus1_definition(definition_path, definition.model_copy(update={"monitored_elements": monitored_elements}))

    backend = PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm)))

    ids = np.asarray(backend.get_branch_ids())
    loading_constraints = dict(zip(ids, backend.get_branch_loading_constraints(), strict=True))
    weights = dict(zip(ids, backend.get_overload_weights(), strict=True))
    assert loading_constraints[relieve_id] == LoadingConstraint.RELIEVE
    assert loading_constraints[hold_id] == LoadingConstraint.HOLD
    assert loading_constraints[relieve_hold_id] == LoadingConstraint.RELIEVE_HOLD
    assert loading_constraints[cap_id] == LoadingConstraint.CAP
    assert loading_constraints[unmonitored_id] == LoadingConstraint.UNCONSTRAINED
    assert set(ids[backend.get_monitored_branch_mask()]) == {relieve_id, hold_id, relieve_hold_id, cap_id}
    assert weights[relieve_id] == 2.0
    assert weights[hold_id] == 3.0
    assert weights[relieve_hold_id] == 4.0
    assert weights[cap_id] == 5.0
    assert weights[unmonitored_id] == 1.0


def test_complex_definition_does_not_synthesize_single_branch_outages(
    complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder: Path,
) -> None:
    folder = complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder
    _replace_importer_definition(folder, _branch_outage("grouped_case", "L1", "L2"), _branch_outage("single_case", "L3"))

    backend = PowsyblBackend(DirFileSystem(str(folder)))

    assert backend.get_multi_outage_ids() == ["grouped_case"]
    assert set(np.asarray(backend.get_branch_ids())[backend.get_outaged_branch_mask()]) == {"L3"}


@pytest.mark.parametrize(
    ("group_branch_ids", "expected_multi_outage_ids", "expected_contingency_ids"),
    [
        (["L1", "L4"], ["grouped_case"], ["single_case", "grouped_case"]),
        # Neither line is a bridge on its own, but together they island the grid, so the group is dropped whole:
        # a partial outage would run under the source id.
        (["L1", "L2"], [], ["single_case"]),
    ],
    ids=["group_is_kept", "islanding_group_is_dropped"],
)
def test_load_grid_projects_input_definition_onto_dc(
    complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder: Path,
    group_branch_ids: list[str],
    expected_multi_outage_ids: list[str],
    expected_contingency_ids: list[str],
) -> None:
    """DC keeps the input definition untouched, projects it with the source ids, and keeps the split actions."""
    folder = complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder
    definition = _replace_importer_definition(
        folder,
        Contingency(id="BASECASE", elements=[]),
        _branch_outage("grouped_case", *group_branch_ids),
        _branch_outage("single_case", "L3"),
    )

    _, static_information, network_data = load_grid(
        data_folder_dirfs=DirFileSystem(str(folder)), pandapower=False, lf_params=get_cgmes_distributed_slack_parameters()
    )

    assert load_nminus1_definition(folder / PREPROCESSING_PATHS["nminus1_definition_file_path"]) == definition
    dc_definition = load_nminus1_definition(folder / PREPROCESSING_PATHS["dc_nminus1_definition_file_path"])
    assert dc_definition.base_case is not None
    assert dc_definition.id_type == "powsybl"
    assert [c.id for c in dc_definition.contingencies if not c.is_basecase()] == expected_contingency_ids
    assert list(network_data.multi_outage_ids) == expected_multi_outage_ids
    assert network_data.contingency_ids == expected_contingency_ids
    assert static_information.solver_config.contingency_ids == network_data.contingency_ids
    # A multi-outage must not make the BSDF/LODF action filter reject every split.
    assert network_data.relevant_node_mask.any()
    assert any(actions.shape[0] > 1 for actions in network_data.branch_action_set)


def test_get_nodes(powsybl_case57_folder_xiidm: Path) -> None:
    filesystem_dir_powsybl = DirFileSystem(str(powsybl_case57_folder_xiidm))
    backend = PowsyblBackend(filesystem_dir_powsybl)
    busses = backend.net.get_buses()
    n_connected_nodes = sum(busses.connected_component == 0)

    assert set(backend.get_node_ids()) == set(busses[busses.connected_component == 0].index.values.tolist())
    assert len(backend.get_node_ids()) == n_connected_nodes
    assert len(backend.get_node_names()) == n_connected_nodes
    assert len(backend.get_node_types()) == n_connected_nodes
    slack_id = backend.get_node_ids()[backend.get_slack()]
    assert busses.loc[slack_id]["v_angle"] == 0
    assert slack_id == backend.net.get_extensions("slackTerminal").iloc[0].bus_id
    assert backend.get_relevant_node_mask().shape == (n_connected_nodes,)
    assert backend.get_cross_coupler_limits().shape == (n_connected_nodes,)


def test_get_nodes_without_slack_terminal_uses_dc_reference_bus(powsybl_case57_folder_xiidm: Path) -> None:
    grid_path = powsybl_case57_folder_xiidm / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    network = pypowsybl.network.load(grid_path)
    slack_terminal = network.get_extensions("slackTerminal")
    network.remove_extensions("slackTerminal", slack_terminal.index.tolist())
    network.save(grid_path, format="XIIDM")

    lf_params = pypowsybl.loadflow.Parameters(write_slack_bus=False, read_slack_bus=False)
    backend = PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm)), lf_params=lf_params)

    assert backend.net.get_extensions("slackTerminal").empty
    assert backend.net.get_buses().loc[backend.slack_id, "v_angle"] == 0


def _replace_busbar_contingencies(data_folder: Path, busbar_contingencies: list[Contingency]) -> None:
    """Replace the busbar contingencies of the N-1 definition in ``data_folder`` by ``busbar_contingencies``."""
    definition_path = data_folder / PREPROCESSING_PATHS["nminus1_definition_file_path"]
    definition = load_nminus1_definition(definition_path)
    contingencies = [c for c in definition.contingencies if not any(e.kind == "bus" for e in c.elements)]
    save_nminus1_definition(
        definition_path, definition.model_copy(update={"contingencies": contingencies + busbar_contingencies})
    )


def test_backend_requires_an_nminus1_definition(powsybl_case57_folder_xiidm: Path) -> None:
    """Without any N-1 definition file the backend refuses to start instead of outaging nothing."""
    for path_key in ("nminus1_definition_file_path", "dc_nminus1_definition_file_path"):
        (powsybl_case57_folder_xiidm / PREPROCESSING_PATHS[path_key]).unlink(missing_ok=True)

    with pytest.raises(FileNotFoundError, match="No N-1 definition"):
        PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm)))


def test_get_busbar_outage_map_is_empty_without_declared_busbar_outages(powsybl_case57_folder_xiidm: Path) -> None:
    """A definition without busbar contingencies outages no busbar, not every busbar of the relevant stations."""
    _replace_busbar_contingencies(powsybl_case57_folder_xiidm, [])

    assert PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm))).get_busbar_outage_map() == {}


def test_busbar_contingencies_keep_their_id_and_only_single_busbars_are_outaged(powsybl_case57_folder_xiidm: Path) -> None:
    """Single-busbar contingencies are busbar outages under their own id; joint ones and unknown busbars are not."""
    backend = PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm)))
    station = backend.get_runtime_asset_topology().bus_groups[0]
    busbar_id, other_busbar_id = station.busbars[0].grid_model_id, station.busbars[1].grid_model_id
    branch_id = backend.get_branch_ids()[0]
    _replace_busbar_contingencies(
        powsybl_case57_folder_xiidm,
        [
            Contingency(id="C_BB", elements=[GridElement(id=busbar_id, type="BUSBAR_SECTION", kind="bus")]),
            Contingency(id="C_BB_UNKNOWN", elements=[GridElement(id="BB_UNKNOWN", type="BUSBAR_SECTION", kind="bus")]),
            Contingency(
                id="C_BB_WITH_BRANCH",
                elements=[
                    GridElement(id=other_busbar_id, type="BUSBAR_SECTION", kind="bus"),
                    GridElement(id=branch_id, type="LINE", kind="branch"),
                ],
            ),
        ],
    )

    with structlog.testing.capture_logs() as cap_logs:
        backend = PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm)))
        outage_map = backend.get_busbar_outage_map()

    assert outage_map == {station.bus_group_id: [busbar_id]}
    assert backend.get_contingency_id_by_element_id()[busbar_id] == "C_BB"
    assert other_busbar_id not in backend.get_contingency_id_by_element_id()
    events = [(log["event"], log.get("element_id"), log.get("busbar_ids")) for log in cap_logs]
    assert ("dc_busbar_outage_without_station", None, ["BB_UNKNOWN"]) in events
    unsupported_element_ids = {
        element_id for event, element_id, _ in events if event == "dc_contingency_element_unsupported"
    }
    assert "BB_UNKNOWN" in unsupported_element_ids
    assert not {busbar_id, other_busbar_id} & unsupported_element_ids


def test_get_busbar_outage_map_case57(powsybl_case57_folder_xiidm: Path) -> None:
    backend = PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm)))
    busbar_sections = backend.net.get_busbar_sections(attributes=["bus_id"])
    selected_busbar_ids = busbar_sections[busbar_sections["bus_id"].isin(backend.get_node_ids())].index[:3].tolist()
    station_by_busbar = {
        busbar.grid_model_id: station.bus_group_id
        for station in backend.get_runtime_asset_topology().bus_groups
        for busbar in station.busbars
    }
    expected_outage_map: dict[str, list[str]] = {}
    for busbar_id in selected_busbar_ids:
        if busbar_id in station_by_busbar:
            expected_outage_map.setdefault(station_by_busbar[busbar_id], []).append(busbar_id)

    # Replace the importer's busbar contingencies by the selected ones.
    definition_path = powsybl_case57_folder_xiidm / PREPROCESSING_PATHS["nminus1_definition_file_path"]
    definition = load_nminus1_definition(definition_path)
    contingencies = [c for c in definition.contingencies if not any(e.kind == "bus" for e in c.elements)] + [
        Contingency(id=busbar_id, elements=[GridElement(id=busbar_id, type="BUSBAR_SECTION", kind="bus")])
        for busbar_id in selected_busbar_ids
    ]
    save_nminus1_definition(definition_path, definition.model_copy(update={"contingencies": contingencies}))

    outage_map = PowsyblBackend(DirFileSystem(str(powsybl_case57_folder_xiidm))).get_busbar_outage_map()
    assert len(outage_map) > 0
    assert outage_map == expected_outage_map


def test_get_injections(powsybl_case57_folder_xiidm: Path) -> None:
    filesystem_dir_powsybl = DirFileSystem(str(powsybl_case57_folder_xiidm))
    backend = PowsyblBackend(filesystem_dir_powsybl)
    n_injections = len(backend.get_injection_ids())
    n_timesteps = 1

    assert backend.get_injection_nodes().shape == (n_injections,)
    assert backend.get_mw_injections().shape == (n_timesteps, n_injections)
    assert len(backend.get_injection_ids()) == n_injections
    assert len(backend.get_injection_names()) == n_injections
    assert len(backend.get_injection_types()) == n_injections
    assert backend.get_outaged_injection_mask().shape == (n_injections,)


def test_get_asset_topology_runtime_stations(node_breaker_grid_imported_data_folder: Path) -> None:
    """Verify that the powsybl backend exposes a runtime asset-topology wrapper."""
    filesystem_dir_powsybl = DirFileSystem(str(node_breaker_grid_imported_data_folder))
    backend = PowsyblBackend(filesystem_dir_powsybl)

    runtime_topology = backend.get_runtime_asset_topology()

    assert runtime_topology is not None

    network_data = extract_network_data_from_interface(backend)
    assert network_data.asset_topology is not None
    assert len(network_data.asset_topology.bus_groups) == len(runtime_topology.bus_groups)


def test_get_asset_topology_runtime_stations_case57_sets_bus_breaker_ids(powsybl_case57_folder_xiidm: Path) -> None:
    """Runtime stations for node-breaker powsybl grids should preserve busbar section ids."""
    filesystem_dir_powsybl = DirFileSystem(str(powsybl_case57_folder_xiidm))
    backend = PowsyblBackend(filesystem_dir_powsybl)

    runtime_topology = backend.get_runtime_asset_topology()
    busbar_sections = backend.net.get_busbar_sections(attributes=["bus_id"])

    assert runtime_topology is not None
    assert all(
        busbar.grid_model_id in busbar_sections.index
        for station in runtime_topology.bus_groups
        for busbar in station.busbars
    )
    assert all(
        busbar.bus_branch_bus_id == str(busbar_sections.loc[busbar.grid_model_id, "bus_id"])
        for station in runtime_topology.bus_groups
        for busbar in station.busbars
    )


def test_replace_small_reactances_judges_tie_lines_by_their_sum() -> None:
    net = create_complex_grid_battery_hvdc_svc_3w_trafo(connect_line_out_of_service=True)
    tie_lines = net.get_tie_lines(attributes=["boundary_line1_id", "boundary_line2_id"])
    halves = {
        # Replacing the zero half on its own would sum up to zero, the sum is already large enough
        "Tie_NL_BE_1": [0.0, -1e-6],
        # Halves that cancel out are replaced
        "Tie_NL_BE_2": [0.5, -0.5],
        # A zero half is kept when the other half makes the sum large enough
        "Tie_NL_4_1": [0.0, 0.5],
    }
    net.per_unit = True
    for tie_line_id, x in halves.items():
        tie_line = tie_lines.loc[tie_line_id]
        net.update_boundary_lines(id=[tie_line.boundary_line1_id, tie_line.boundary_line2_id], x=x)

    replace_small_reactances(net, 1e-6)

    net.per_unit = True
    boundary_x = net.get_boundary_lines(attributes=["x"])["x"]
    tie_line_x = (
        boundary_x.loc[tie_lines["boundary_line1_id"]].to_numpy() + boundary_x.loc[tie_lines["boundary_line2_id"]].to_numpy()
    )
    assert np.allclose(pd.Series(tie_line_x, index=tie_lines.index).loc[list(halves)], [-1e-6, 1e-6, 0.5])


def test_zero_reactances_threshold_keeps_ptdf_defined(tmp_path: Path) -> None:
    """Small reactances are raised to the threshold, consistently for the PTDF and the reference DC loadflow."""
    net = create_complex_grid_battery_hvdc_svc_3w_trafo(connect_line_out_of_service=True)
    small_x_line = dict(
        bus_or_busbar_section_id_1="VL_3W_HV_1_1",
        bus_or_busbar_section_id_2="VL_HV_vsc_1_1",
        g1=0.0,
        b1=0.0,
        g2=0.0,
        b2=0.0,
    )
    pypowsybl.network.create_line_bays(
        net, id="L_ZERO_X", r=0.0, x=0.0, position_order_1=90, position_order_2=90, **small_x_line
    )
    # A small negative reactance is raised like a zero one, also with a resistance
    pypowsybl.network.create_line_bays(
        net, id="L_SMALL_NEGATIVE_X", r=1.0, x=-1e-4, position_order_1=91, position_order_2=91, **small_x_line
    )
    # A negative reactance far from zero keeps its value and sign
    net.update_lines(id="L1", x=-9.0)
    # Two parallel zero-reactance trafos with different ratios: the ratio applies on top of the raised reactance
    for trafo_id, rated_u2, position in (("TRAFO_ZERO_X", 63.0, 92), ("TRAFO_ZERO_X_RATIO", 69.3, 93)):
        pypowsybl.network.create_2_windings_transformer_bays(
            net,
            id=trafo_id,
            b=0.0,
            g=0.0,
            r=0.0,
            x=0.0,
            rated_u1=110.0,
            rated_u2=rated_u2,
            bus_or_busbar_section_id_1="VL_2W_MV_LV_MV_1_1",
            position_order_1=position,
            direction_1="BOTTOM",
            bus_or_busbar_section_id_2="VL_2W_MV_LV_LV_1_1",
            position_order_2=position,
            direction_2="BOTTOM",
        )
    pypowsybl.loadflow.run_dc(net, get_cgmes_distributed_slack_parameters())

    grid_file_path = tmp_path / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_file_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_file_path)
    preprocessing.import_grid_with_security_analysis(
        importer_parameters=CgmesImporterParameters(
            grid_model_file=grid_file_path,
            data_folder=tmp_path,
            fail_on_non_convergence=False,
            area_settings=AreaSettings(
                cutoff_voltage=1.0,
                control_area=["BE", "NL"],
                view_area=["BE", "NL"],
                nminus1_area=["BE", "NL"],
                dso_trafo_factors=None,
                dso_trafo_weight=1.0,
                border_line_factors=None,
                border_line_weight=1.0,
            ),
        )
    )

    backend = PowsyblBackend(DirFileSystem(str(tmp_path)), fail_on_non_convergence=False, zero_reactances_threshold=1e-6)

    branch_ids = list(backend.get_branch_ids())
    susceptances = backend.get_susceptances()
    assert np.all(np.isfinite(susceptances))
    small_x_ids = ["L_ZERO_X", "L_SMALL_NEGATIVE_X", "TRAFO_ZERO_X", "TRAFO_ZERO_X_RATIO"]
    assert np.allclose(susceptances[[branch_ids.index(branch_id) for branch_id in small_x_ids]], [1e6, 1e6, 1e6, 1.1e6])
    l1_base_impedance = net.get_voltage_levels().at[net.get_lines().at["L1", "voltage_level1_id"], "nominal_v"] ** 2 / 100
    assert np.isclose(susceptances[branch_ids.index("L1")], -l1_base_impedance / 9.0)

    # The reference DC flows stem from the same reactances as the PTDF
    network_data = preprocess(backend)
    assert np.all(np.isfinite(network_data.ptdf))
    assert np.allclose(
        network_data.ptdf @ network_data.nodal_injection[0],
        network_data.basecase_dc_branch_flows[0],
        atol=1e-6,
    )


def test_extract_network_data(powsybl_case57_folder_xiidm: Path) -> None:
    filesystem_dir_powsybl = DirFileSystem(str(powsybl_case57_folder_xiidm))
    backend = PowsyblBackend(filesystem_dir_powsybl)
    network_data = preprocess(backend)
    assert network_data.ptdf.size > 0
    assert network_data.nodal_injection.size > 0

    lf_results = network_data.ptdf[network_data.monitored_branch_mask, :] @ network_data.nodal_injection[0]

    backend_branches = backend._get_branches()
    lf_reference = backend_branches[backend.get_monitored_branch_mask()]["p1"].values

    assert lf_reference.shape == lf_results.shape
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(lf_results, -lf_reference)
    validate_network_data(network_data)


def test_globally_unique_ids(powsybl_case57_folder_xiidm: Path) -> None:
    filesystem_dir_powsybl = DirFileSystem(str(powsybl_case57_folder_xiidm))
    backend = PowsyblBackend(filesystem_dir_powsybl)

    assert len(backend.get_branch_ids()) == len(set(backend.get_branch_ids()))
    assert len(backend.get_node_ids()) == len(set(backend.get_node_ids()))
    assert len(backend.get_injection_ids()) == len(set(backend.get_injection_ids()))
    assert len(backend.get_multi_outage_ids()) == len(set(backend.get_multi_outage_ids()))


def test_psts(tmp_path_factory: pytest.TempPathFactory) -> None:
    tmp_dir = tmp_path_factory.mktemp("psts")
    case30_with_psts_powsybl(tmp_dir)
    filesystem_dir_powsybl = DirFileSystem(str(tmp_dir))
    backend = PowsyblBackend(filesystem_dir_powsybl)
    net = pypowsybl.network.load(tmp_dir / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    powsybl_taps = net.get_phase_tap_changer_steps()["alpha"].sort_index()
    powsybl_tap_ids = powsybl_taps.index.get_level_values("id").unique()
    assert backend.get_controllable_phase_shift_mask().sum() == 2
    assert len(backend.get_phase_shift_taps()) == 2
    for taps in backend.get_phase_shift_taps():
        tap_found = False
        assert len(taps)
        for powsybl_tap_id in powsybl_tap_ids:
            cond_start = powsybl_taps.loc[powsybl_tap_id].iloc[0] == -1 * taps[0]
            cond_end = powsybl_taps.loc[powsybl_tap_id].iloc[-1] == -1 * taps[-1]
            if cond_end and cond_start and len(taps) == len(powsybl_taps.loc[powsybl_tap_id]):
                tap_found = True
                break
        assert tap_found


def test_get_phase_shift_susceptance_taps_handles_zero_current_step_factor() -> None:
    backend = object.__new__(PowsyblBackend)

    branches = pd.DataFrame(
        {
            "x": [12.0],
            "controllable": [True],
            "has_pst_tap": [True],
        },
        index=pd.Index(["PST_1"], name="id"),
    )
    backend._get_branches = lambda: branches  # type: ignore[method-assign]

    tap_steps = pd.DataFrame(
        {
            "x": [-120.0, -100.0, -80.0],
            "rho": [1.0, 1.0, 1.0],
        },
        index=pd.MultiIndex.from_tuples(
            [("PST_1", -1), ("PST_1", 0), ("PST_1", 1)],
            names=["id", "tap"],
        ),
    )
    tap_changers = pd.DataFrame(
        {
            "tap": [0],
        },
        index=pd.Index(["PST_1"], name="id"),
    )

    class _FakeNet:
        def get_phase_tap_changer_steps(self, attributes: list[str]) -> pd.DataFrame:
            assert attributes == ["x", "rho"]
            return tap_steps

        def get_phase_tap_changers(self) -> pd.DataFrame:
            return tap_changers

    backend.net = _FakeNet()

    susceptance_taps = backend.get_phase_shift_susceptance_taps()

    assert len(susceptance_taps) == 1
    assert np.allclose(susceptance_taps[0], np.full(3, 1.0 / 12.0))
