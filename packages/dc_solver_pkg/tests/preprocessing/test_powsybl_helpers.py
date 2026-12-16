# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pypowsybl
import pytest
from pypowsybl.network import Network
from toop_engine_dc_solver.preprocess.powsybl.powsybl_helpers import (
    BranchModel,
    _build_pst_group_labels,
    _identify_pst_buckets,
    _is_linear_pst_step_table,
    add_missing_branch_model_columns,
    get_linear_pst,
    get_lines,
    get_network_as_pu,
    get_p_max,
    get_tie_lines,
    get_trafos,
)
from toop_engine_grid_helpers.powsybl.example_grids import (
    create_complex_grid_battery_hvdc_svc_3w_trafo,
    create_lu_ucte_grid,
    grouped_pst_grid_example,
    parallel_pst_example,
)
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS


def test_powsybl_helpers(powsybl_data_folder: Path) -> None:
    net = pypowsybl.network.load(powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    assert net is not None

    assert len(get_lines(net)) == len(net.get_lines())
    assert len(get_tie_lines(net)) == len(net.get_tie_lines())
    assert len(get_trafos(net)) == len(net.get_2_windings_transformers())
    assert len(get_p_max(net)) == len(net.get_branches())


def test_add_missing_branch_model_columns() -> None:
    branches = pd.DataFrame(
        {"x": [0.1], "r": [0.2], "name": ["branch"]},
        index=pd.Index(["branch_id"], name="id"),
    )

    normalized_branches = add_missing_branch_model_columns(branches)

    assert normalized_branches.loc["branch_id", "name"] == "branch"
    assert pd.isna(normalized_branches.loc["branch_id", "rho"])
    assert pd.isna(normalized_branches.loc["branch_id", "alpha"])
    assert bool(normalized_branches.loc["branch_id", "has_pst_tap"]) is False
    assert normalized_branches.loc["branch_id", "loading_constraint"] == "unconstrained"
    assert bool(normalized_branches.loc["branch_id", "for_nminus1"]) is False
    assert normalized_branches.loc["branch_id", "overload_weight"] == 1.0
    assert pd.isna(normalized_branches.loc["branch_id", "p_max_mw"])
    assert pd.isna(normalized_branches.loc["branch_id", "p_max_mw_n_1"])
    assert bool(normalized_branches.loc["branch_id", "disconnectable"]) is False
    assert bool(normalized_branches.loc["branch_id", "pst_linear"]) is False
    # pst_group must be a recognized BranchModel column so it survives normalization (incl. the
    # empty-trafo path) and reaches _get_branches; non-PST branches default to -1.
    assert "pst_group" in normalized_branches.columns
    assert normalized_branches.loc["branch_id", "pst_group"] == -1
    assert normalized_branches.loc["branch_id", "n0_n1_max_diff_factor"] == -1.0


@pytest.mark.parametrize("loading_constraint", [None, "non_worsening"])
def test_branch_model_rejects_loading_constraint_when_not_a_loading_constraint_value(
    loading_constraint: str | None,
) -> None:
    branches = add_missing_branch_model_columns(
        pd.DataFrame({"x": [0.1], "r": [0.2], "name": ["branch"]}, index=pd.Index(["branch_id"], name="id"))
    )
    branches["loading_constraint"] = pd.Series([loading_constraint], index=branches.index, dtype=object)

    with pytest.raises(pa.errors.SchemaError, match="loading_constraint"):
        BranchModel.validate(branches)


def get_op_lims_for_lines(lines_df: pd.DataFrame) -> pd.DataFrame:
    op_lims = lines_df.copy()
    op_lims.index.name = "element_id"
    op_lims["side"] = "TWO"
    op_lims["name"] = "permanent_limit"
    op_lims["value"] = 200
    op_lims["acceptable_duration"] = -1
    op_lims["type"] = "CURRENT"
    all_op_lims = pd.concat(
        [
            op_lims,
            op_lims.assign(value=50, name="artificial_limit_n_0", acceptable_duration=100),
            op_lims.assign(value=25, name="artificial_limit_n_1", acceptable_duration=200),
        ]
    )
    return all_op_lims[["side", "name", "value", "acceptable_duration", "type"]]


def test_get_p_max(powsybl_data_folder: Path) -> None:
    net = pypowsybl.network.load(powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    lines = net.get_lines(attributes=["voltage_level1_id"])
    voltage_levels = net.get_voltage_levels(attributes=["nominal_v"])
    lines_with_voltage_level = pd.merge(lines, voltage_levels, left_on="voltage_level1_id", right_index=True)
    new_operational_limits = get_op_lims_for_lines(lines)

    # Without optimization limits the permanent limit is not read. The example grid has optimization limits on side ONE,
    # which are replaced together with the rest of the limits of that side.
    permanent_limits = new_operational_limits[new_operational_limits["name"] == "permanent_limit"]
    net.create_operational_limits(pd.concat([permanent_limits, permanent_limits.assign(side="ONE")]))
    p_max_lines = get_p_max(net, fillna=1234.0).loc[lines.index]
    assert all(p_max_lines["p_max_mw"] == 1234.0)
    assert all(p_max_lines["p_max_mw_n_1"] == 1234.0)

    # Add the optimization limits
    net.create_operational_limits(new_operational_limits)
    p_max_lines = get_p_max(net).loc[lines.index]
    expected_p_max = 50 * lines_with_voltage_level["nominal_v"] * 1e-3 * math.sqrt(3)
    expected_p_max_n_1 = 25 * lines_with_voltage_level["nominal_v"] * 1e-3 * math.sqrt(3)
    assert all(p_max_lines["p_max_mw"] == expected_p_max)
    assert all(p_max_lines["p_max_mw_n_1"] == expected_p_max_n_1)


def test_get_p_max_uses_operational_limit_side_voltage(
    create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path: Path,
) -> None:
    net = pypowsybl.network.load(
        create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    )

    branches = net.get_branches(attributes=["voltage_level1_id", "voltage_level2_id"])
    voltage_levels = net.get_voltage_levels(attributes=["nominal_v"])
    operational_limits = net.get_operational_limits().reset_index()[["element_id", "side", "name", "value"]]
    dc_limits = operational_limits[
        operational_limits["name"].isin(["artificial_dc_limit_n_0", "artificial_dc_limit_n_1"])
        & operational_limits["element_id"].isin(branches.index)
    ]
    assert not dc_limits.empty

    element_branches = branches.loc[dc_limits["element_id"]]
    side_voltage_level_ids = np.where(
        dc_limits["side"] == "ONE", element_branches["voltage_level1_id"], element_branches["voltage_level2_id"]
    )
    dc_limits["expected_p_max"] = (
        dc_limits["value"] * voltage_levels.loc[side_voltage_level_ids, "nominal_v"].values * 1e-3 * math.sqrt(3)
    )

    p_max = get_p_max(net)

    # get_p_max takes the lowest limit of the sides
    expected_p_max = dc_limits.groupby(["name", "element_id"])["expected_p_max"].min()
    for column, name in ("p_max_mw", "artificial_dc_limit_n_0"), ("p_max_mw_n_1", "artificial_dc_limit_n_1"):
        expected = expected_p_max.loc[name]
        assert p_max.loc[expected.index, column].to_numpy() == pytest.approx(expected.to_numpy())


def test_get_tie_lines():
    net = pypowsybl.network.create_eurostag_tutorial_example1_with_tie_lines_and_areas()
    net_pu = get_network_as_pu(net)
    orig_tie_lines = net.get_tie_lines(all_attributes=True)
    dangling_lines = net.get_boundary_lines(all_attributes=True)

    tie_lines = get_tie_lines(net)
    dangling_pu = net_pu.get_boundary_lines()

    assert len(tie_lines) == len(orig_tie_lines)

    for id in orig_tie_lines.index:
        assert id in tie_lines.index, f"Expected tie line {id} to be in dangling lines"
        connected_dangling_pu = dangling_pu[dangling_pu["tie_line_id"] == id]
        dangling_1 = orig_tie_lines.loc[id, "boundary_line1_id"]
        dangling_2 = orig_tie_lines.loc[id, "boundary_line2_id"]
        assert tie_lines.loc[id, "x"] == connected_dangling_pu["x"].sum(), (
            f"Expected x for tie line {id} to match sum of per unit dangling lines"
        )
        assert tie_lines.loc[id, "r"] == connected_dangling_pu["r"].sum(), (
            f"Expected r for tie line {id} to match sum of per unit dangling lines"
        )
        # Without a UCTE half and without names of its boundary lines, a tie line is named by its id
        assert dangling_lines.loc[[dangling_1, dangling_2], "name"].tolist() == ["", ""]
        assert tie_lines.loc[id, "name"] == id


def test_get_tie_lines_empty():
    net = pypowsybl.network.create_ieee57()
    tie_lines = get_tie_lines(net)
    assert tie_lines.empty, "Expected no tie lines in IEEE 57 network"


def test_get_tie_lines_names_ucte_tie_lines_by_their_halves_when_grid_is_only_ucte(ucte_file: Path) -> None:
    net = pypowsybl.network.load(ucte_file)

    tie_lines = get_tie_lines(net)

    assert tie_lines.loc["XB__F_21 B_SU1_21 1 + XB__F_21 D8SU1_21 1", "name"] == "Test TL 2/2 ## Test TL 2/1"


def test_get_tie_lines_names_tie_lines_per_element_when_grids_merged(
    complex_grid_merged_with_lu_ucte: Network,
) -> None:
    """A tie line between the complex grid and the UCTE LU grid names each half by its own format."""
    net = complex_grid_merged_with_lu_ucte
    names_d1 = net.get_boundary_lines(attributes=["name"])["name"]
    non_ucte_tie_line = net.get_tie_lines(attributes=["boundary_line1_id", "boundary_line2_id"]).loc[
        "Dangling_outbound + Dangling_ch_inbound"
    ]

    tie_lines = get_tie_lines(net)

    assert tie_lines.loc["1WEST_11 XBE_LU11 1 + Dangling_LU_BE", "name"] == "BE-LU ## BE-LU border BE side"
    assert tie_lines.loc["Dangling_outbound + Dangling_ch_inbound", "name"] == (
        names_d1[non_ucte_tie_line["boundary_line1_id"]] + " ## " + names_d1[non_ucte_tie_line["boundary_line2_id"]]
    )


def test_get_trafos_names_ucte_trafos_by_element_name_or_id_when_grid_is_only_ucte(ucte_file: Path) -> None:
    net = pypowsybl.network.load(ucte_file)
    trafos_orig = net.get_2_windings_transformers(all_attributes=True)

    trafos = get_trafos(net)

    assert trafos.loc["D8SU1_11 D8SU1_21 1", "name"] == "D8SU1_11 D8SU1_21 1: Test 2WT 1"
    # Without an element name and a name, a transformer is named by its id
    assert trafos_orig.loc["0BBBBB5  0AAAAA2  1", ["elementName", "name"]].tolist() == ["", ""]
    assert trafos.loc["0BBBBB5  0AAAAA2  1", "name"] == "0BBBBB5  0AAAAA2  1"


def test_get_trafos_names_trafo_by_id_when_it_has_neither_element_name_nor_name(
    complex_grid_merged_with_lu_ucte: Network,
) -> None:
    net = complex_grid_merged_with_lu_ucte
    trafo_names = net.get_2_windings_transformers(attributes=["name"])["name"]
    assert (trafo_names == "").all()

    trafos = get_trafos(net)

    assert np.array_equal(trafos.loc[trafo_names.index, "name"].values, trafo_names.index.values)


def test_get_trafos_groups_parallel_psts() -> None:
    net = parallel_pst_example()

    trafos = get_trafos(net)
    label_by_id = dict(zip(trafos.index, trafos["pst_group"].to_numpy(dtype=int), strict=True))

    assert label_by_id["PST1"] == label_by_id["PST2"]
    assert label_by_id["PST3"] >= 0
    assert label_by_id["PST3"] != label_by_id["PST1"]


@pytest.mark.parametrize(
    ("linear_pst", "split_pst_station", "expected_group_count", "expected_grouped_pairs"),
    [
        (
            [True, True, True, True],
            False,
            1,
            [("PST_1_group_1", "PST_2_group_1"), ("PST_3_group_2", "PST_4_group_2")],
        ),
        (
            [True, True, True, True],
            True,
            2,
            [("PST_1_group_1", "PST_3_group_2"), ("PST_2_group_1", "PST_4_group_2")],
        ),
        (
            [True, False, True, False],
            False,
            2,
            [("PST_1_group_1", "PST_3_group_2"), ("PST_2_group_1", "PST_4_group_2")],
        ),
    ],
)
def test_get_trafos_grouped_pst_grid_assigns_expected_pst_groups(
    linear_pst: list[bool],
    split_pst_station: bool,
    expected_group_count: int,
    expected_grouped_pairs: list[tuple[str, str]],
) -> None:
    net = grouped_pst_grid_example(linear_pst=linear_pst)
    if split_pst_station:
        net.open_switch("VL2_BREAKER#0")

    trafos = get_trafos(net)
    label_by_id = dict(zip(trafos.index, trafos["pst_group"].to_numpy(dtype=int), strict=True))

    unique_labels = set(label_by_id.values())
    assert len(unique_labels) == expected_group_count
    if expected_group_count == 2:
        assert unique_labels == {0, 1}
    else:
        assert unique_labels == {0}
    for first_pst_id, second_pst_id in expected_grouped_pairs:
        assert label_by_id[first_pst_id] == label_by_id[second_pst_id]


def _get_raw_trafos_with_pst_metadata(net: pypowsybl.network.Network) -> pd.DataFrame:
    """Prepare the raw transformer dataframe expected by the PST grouping helpers."""
    trafos = net.get_2_windings_transformers(all_attributes=True).copy()
    linear_psts = get_linear_pst(net, mode="dc")
    trafos["pst_linear"] = False
    trafos["has_pst_tap"] = False
    trafos.loc[linear_psts.index, "pst_linear"] = linear_psts.values
    trafos.loc[linear_psts.index, "has_pst_tap"] = True
    return trafos


def test_identify_pst_buckets_groups_parallel_candidates() -> None:
    net = parallel_pst_example()
    trafos = _get_raw_trafos_with_pst_metadata(net)

    step_tables, buckets = _identify_pst_buckets(trafos=trafos, net=net)

    assert set(step_tables) == {"PST1", "PST2", "PST3"}
    bucket_members = {frozenset(trafos.index[positions]) for positions in buckets.values()}

    assert frozenset({"PST1", "PST2"}) in bucket_members
    assert frozenset({"PST3"}) in bucket_members


def test_build_pst_group_labels_marks_non_psts_and_groups_parallel_psts() -> None:
    net = parallel_pst_example()
    trafos = _get_raw_trafos_with_pst_metadata(net)
    trafos.loc["NON_PST"] = trafos.loc["PST1"]
    trafos.loc["NON_PST", "has_pst_tap"] = False
    trafos.loc["NON_PST", "pst_linear"] = False

    group_labels = _build_pst_group_labels(trafos=trafos, net=net)
    label_by_id = dict(zip(trafos.index, group_labels, strict=True))

    assert label_by_id["PST1"] == label_by_id["PST2"]
    assert label_by_id["PST3"] != label_by_id["PST1"]
    assert label_by_id["PST3"] >= 0
    assert label_by_id["NON_PST"] == -1


def test_is_linear_pst_step_table_detects_variable_impedance() -> None:
    linear_step_table = pd.DataFrame(
        {
            "rho": [1.0, 1.0, 1.0],
            "x": [1.0, 1.0, 1.0],
            "r": [0.1, 0.1, 0.1],
            "g": [0.0, 0.0, 0.0],
            "b": [0.0, 0.0, 0.0],
            "alpha": [-0.1, 0.0, 0.1],
        }
    )
    non_linear_step_table = linear_step_table.copy()
    non_linear_step_table.loc[2, "x"] = 1.2

    assert _is_linear_pst_step_table(linear_step_table) is True
    assert _is_linear_pst_step_table(non_linear_step_table) is False


def test_get_lines_names_lines_per_element_when_grids_merged(
    complex_grid_merged_with_lu_ucte: Network,
) -> None:
    """UCTE lines are named "<id>: <elementName>", the other lines by their name, or their id without one."""
    net = complex_grid_merged_with_lu_ucte
    line_names = net.get_lines(attributes=["name"])["name"]

    lines = get_lines(net)

    assert lines.loc["1NORD_11 1MITTE11 1", "name"] == "1NORD_11 1MITTE11 1: Nord-Mitte"
    non_ucte_names = line_names[~line_names.index.str.startswith("1")]
    expected_names = non_ucte_names.where(non_ucte_names != "", non_ucte_names.index.to_series())
    assert np.array_equal(lines.loc[non_ucte_names.index, "name"].values, expected_names.values)


def test_branch_getters_name_branches_alike_when_merge_order_differs() -> None:
    """The network merged first sets the source format of the merged grid; the branch names must not depend on it."""
    node_breaker_first = create_complex_grid_battery_hvdc_svc_3w_trafo()
    node_breaker_first.merge(create_lu_ucte_grid())
    ucte_first = create_lu_ucte_grid()
    ucte_first.merge(create_complex_grid_battery_hvdc_svc_3w_trafo())
    assert node_breaker_first._source_format != ucte_first._source_format

    for get_branches in (get_lines, get_trafos, get_tie_lines):
        names_node_breaker_first = get_branches(node_breaker_first)["name"].sort_index()
        names_ucte_first = get_branches(ucte_first)["name"].sort_index()
        assert names_node_breaker_first.equals(names_ucte_first), get_branches.__name__
    assert get_lines(ucte_first).loc["1NORD_11 1MITTE11 1", "name"] == "1NORD_11 1MITTE11 1: Nord-Mitte"
