# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Provides general helper functions for pypowsybl networks.

These functions are used to extract and manipulate data from pypowsybl networks,
such as loadflow results, branch limits, and monitored elements.
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pypowsybl
import structlog
from beartype.typing import Dict, List, Literal, Optional, Sequence, get_args
from fsspec import AbstractFileSystem
from pypowsybl.loadflow import ComponentStatus
from pypowsybl.network import Network
from pypowsybl.report import ReportNode
from toop_engine_interfaces.messages.preprocess.preprocess_commands import UCTE_COUNTRY_CODES, EntsoeAreaType

logger = structlog.get_logger(__name__)


def extract_single_injection_loadflow_result(injections: pd.DataFrame, injection_id: str) -> tuple[float, float]:
    """Extract the loadflow results for a single injection.

    Parameters
    ----------
    injections : pd.DataFrame
        The injections dataframe with the loadflow results
    injection_id : str
        The id of the injection to extract

    Returns
    -------
    tuple[float, float]
        The active and reactive power of the injection
    """
    p = injections.loc[injection_id, "p"]
    q = injections.loc[injection_id, "q"]
    return p, q


def extract_single_branch_loadflow_result(
    branches: pd.DataFrame, branch_id: str, from_side: bool = True
) -> tuple[float, float]:
    """Extract the loadflow results for a single branch

    Parameters
    ----------
    branches : pd.DataFrame
        The branches dataframe with the loadflow results
    branch_id : str
        The id of the branch to extract
    from_side : bool, optional
        If True, the from side is used, by default True
        If False, the to side is used

    Returns
    -------
    tuple[float, float]
        The active and reactive power of the branch
    """
    p_mapper = "p1" if from_side else "p2"
    q_mapper = "q1" if from_side else "q2"

    p = branches.loc[branch_id, p_mapper]
    q = branches.loc[branch_id, q_mapper]
    return p, q


def get_branches_with_i(branches: pd.DataFrame, net: Network) -> pd.DataFrame:
    """Get the get_branches results with the i values filled

    In DC, they are Nan and will be computed through p = i * v, in AC they are already computed

    Parameters
    ----------
    branches : pd.DataFrame
        The result of net.get_branches() with or without i values
    net : Network
        The powsybl network to load voltage information from

    Returns
    -------
    pd.DataFrame
        The result of net.get_branches(), but with the i values filled
    """
    if np.any(branches["i1"].notna()):
        return branches
    # DC loadflow, compute i = p / v
    # # P[kW] = sqrt(3) * U[kV] * I[A]
    # P[MW] = P[kW] / 1000
    # I[A] = P[MW] / (1000 * sqrt(3) * U[kV])
    branches = pd.merge(
        left=branches,
        right=net.get_voltage_levels()["nominal_v"].rename("nominal_v_1"),
        left_on="voltage_level1_id",
        right_index=True,
    )
    branches = pd.merge(
        left=branches,
        right=net.get_voltage_levels()["nominal_v"].rename("nominal_v_2"),
        left_on="voltage_level2_id",
        right_index=True,
    )
    branches["i1"] = (branches["p1"] / (branches["nominal_v_1"] * math.sqrt(3) * 1e-3)).abs()
    branches["i2"] = (branches["p2"] / (branches["nominal_v_2"] * math.sqrt(3) * 1e-3)).abs()
    del branches["nominal_v_1"]
    del branches["nominal_v_2"]
    return branches


def sort_powsybl_element_frame_by_id(element_frame: pd.DataFrame) -> pd.DataFrame:
    """Sort a PowSyBl element dataframe by its grid model id index.

    Parameters
    ----------
    element_frame : pd.DataFrame
        A PowSyBl element dataframe with the index being the grid model id.

    Returns
    -------
    pd.DataFrame
        The sorted PowSyBl element dataframe.
    """
    return element_frame.sort_index()


def get_injections_with_i(injections: pd.DataFrame, net: Network) -> pd.DataFrame:
    """Get the get_injections results with the i values filled

    In DC, they are Nan and will be computed through p = i * v, in AC they are already computed

    Parameters
    ----------
    injections : pd.DataFrame
        The result of net.get_injections() with or without i values
    net : Network
        The powsybl network to load voltage information from

    Returns
    -------
    pd.DataFrame
        The result of net.get_injections(), but with the i values filled
    """
    if np.any(injections["i"].notna()):
        return injections
    # DC loadflow, compute i = p / v
    # # P[kW] = sqrt(3) * U[kV] * I[A]
    # P[MW] = P[kW] / 1000
    # I[A] = P[MW] / (1000 * sqrt(3) * U[kV])
    injections = pd.merge(
        left=injections,
        right=net.get_voltage_levels()["nominal_v"],
        left_on="voltage_level_id",
        right_index=True,
    )
    injections["i"] = (injections["p"] / (injections["nominal_v"] * math.sqrt(3) * 1e-3)).abs()
    del injections["nominal_v"]
    return injections


def get_branches_with_i_max(branches: pd.DataFrame, net: Network, limit_name: str = "permanent_limit") -> pd.DataFrame:
    """Get the get_branches results with the i_max values

    These will be pulled from the current limits table. If one side is missing, the other side will
    be taken. If both sides are missing, the value will be NaN

    Parameters
    ----------
    branches : pd.DataFrame
        The result of net.get_branches() without i_max values
    net : Network
        The powsybl network with current limits
    limit_name : str, optional
        The name of the limit to pull, by default "permanent_limit"

    Returns
    -------
    pd.DataFrame
        The result of net.get_branches(), but with i1_max and i2_max columns
    """
    current_limits = net.get_operational_limits()
    current_limits = current_limits[current_limits["name"] == limit_name]
    current_limits = current_limits.groupby(level=["element_id", "side"]).min().reset_index("side")
    current_limits1 = current_limits[current_limits["side"] == "ONE"]["value"].reindex(current_limits.index)
    current_limits2 = current_limits[current_limits["side"] == "TWO"]["value"].reindex(current_limits.index)

    # Take the other side if one side is missing
    current_limits1 = current_limits1.fillna(current_limits2)
    current_limits2 = current_limits2.fillna(current_limits1)

    branches = pd.merge(
        left=branches,
        right=current_limits1.rename("i1_max"),
        left_index=True,
        right_index=True,
        how="left",
    )
    branches = pd.merge(
        left=branches,
        right=current_limits2.rename("i2_max"),
        left_index=True,
        right_index=True,
        how="left",
    )

    return branches


def get_voltage_level_with_region(
    network: Network, attributes: Optional[list[str]] = None, all_attributes: Optional[Literal[True, False]] = None
) -> pd.DataFrame:
    """Get the region for each voltage level in the network.

    This function is an extension to the network.get_voltage_levels() function.
    It retrieves the region for each voltage level using the substation region.

    Parameters
    ----------
    network: Network
        The network for which the regions should be retrieved.
    attributes: Optional[list[str]]
        The attributes that should be retrieved for the voltage levels.
        Behaves like the attributes parameter in network.get_voltage_levels().
    all_attributes: Optional[Union[True,False]]
        If True, all attributes are retrieved for the voltage levels.
        Behaves like the all_attributes parameter in network.get_voltage_levels().

    Returns
    -------
    pd.DataFrame
        A DataFrame with the voltage levels and their regions.
    """
    substation_region = network.get_substations(attributes=["country"])
    substation_region.rename(columns={"country": "region"}, inplace=True)
    if attributes is not None and all_attributes is not None:
        raise ValueError("Only one of 'attributes' and 'all_attributes' can be specified")
    if ((attributes is None) and (not all_attributes)) or attributes == ["region"]:
        voltage_level = network.get_voltage_levels()
    elif all_attributes:
        voltage_level = network.get_voltage_levels(all_attributes=True)
    elif attributes is not None:
        if "region" in attributes:
            attributes = [attr for attr in attributes if attr != "region"]
        voltage_level = network.get_voltage_levels(attributes=attributes)
    voltage_level = voltage_level.merge(
        substation_region, left_on="substation_id", right_on="id", how="left", suffixes=("", "_substation")
    ).set_index(voltage_level.index)
    if ["region"] == attributes:
        voltage_level = voltage_level[["region"]]
    return voltage_level


def get_tie_line_names(network: Network) -> pd.Series:
    """Name the tie lines by their halves, the boundary lines, whatever the source format of each half.

    A half is named by its UCTE element name, the property elementName, or else by its name. A tie line is named
    ``"<name of half 1> ## <name of half 2>"`` from the halves that have a name, or by its id if neither has one.

    Parameters
    ----------
    network: Network
        The network with the tie lines.

    Returns
    -------
    pd.Series
        The name of every tie line, indexed by the tie line id.
    """
    tie_lines = network.get_tie_lines(attributes=["boundary_line1_id", "boundary_line2_id"])
    boundary_lines = network.get_boundary_lines(all_attributes=True)
    half_names = boundary_lines["name"].fillna("")
    if "elementName" in boundary_lines.columns:
        element_names = boundary_lines["elementName"].fillna("")
        half_names = element_names.where(element_names != "", half_names)

    names_1 = pd.Series(half_names.reindex(tie_lines["boundary_line1_id"]).fillna("").to_numpy(), index=tie_lines.index)
    names_2 = pd.Series(half_names.reindex(tie_lines["boundary_line2_id"]).fillna("").to_numpy(), index=tie_lines.index)
    separator = pd.Series(" ## ", index=tie_lines.index).where((names_1 != "") & (names_2 != ""), "")
    names = names_1 + separator + names_2
    return names.where(names != "", tie_lines.index.to_series())


def get_voltage_level_ids_in_area(network: Network, area_codes: Sequence[str]) -> pd.Index:
    """Get the voltage levels whose substation matches any of the area codes.

    Every code is matched exactly, independent of the source format of the grid:

    - an ISO 3166 country code (``"BE"``) or a UCTE country code (``"B"``) matches the substation country,
    - an ENTSO-E area code (``"D8"``) matches the substation extension ``entsoeArea``,
    - ``""`` matches every substation.

    Parameters
    ----------
    network: Network
        The network to search.
    area_codes: Sequence[str]
        The area codes, see ``AreaSettings``.

    Returns
    -------
    pd.Index
        The ids of the voltage levels in the area, in the order of ``network.get_voltage_levels()``.
    """
    voltage_levels = network.get_voltage_levels(attributes=["substation_id"])
    if "" in area_codes:
        return voltage_levels.index
    entsoe_area_codes = set(get_args(EntsoeAreaType))
    countries = {UCTE_COUNTRY_CODES.get(code, code) for code in area_codes if code not in entsoe_area_codes}
    substation_countries = network.get_substations(attributes=["country"])["country"]
    substations_in_area = set(substation_countries.index[substation_countries.isin(countries)])
    entsoe_areas = network.get_extensions("entsoeArea")
    if not entsoe_areas.empty:
        substations_in_area |= set(entsoe_areas.index[entsoe_areas["code"].isin(set(area_codes) & entsoe_area_codes)])
    return voltage_levels.index[voltage_levels["substation_id"].isin(substations_in_area)]


def change_dangling_to_tie(dangling_lines: pd.DataFrame, station_elements: pd.DataFrame) -> pd.DataFrame:
    """Change the type of the dangling lines to TIE_LINE.

    Changes dangling lines if a tie line is present.
    Keep Dangling lines if no tie line is present.

    Parameters
    ----------
    dangling_lines: pd.DataFrame
        Dataframe of all dangling lines in the network with column "tie_line_id"
    station_elements: pd.DataFrame
        DataFrame with the injections and branches of the bus

    Returns
    -------
    pd.DataFrame
        A copy of the station_elements dataframe with all dangling lines that are actually part of a tie line set to
        TIE_LINE.
    """
    dangling = station_elements[station_elements["type"] == "BOUNDARY_LINE"].copy()
    dangling_index = dangling.index
    # if dangling lines are present -> check for tie lines
    if not dangling.empty:
        dangling = dangling.merge(
            dangling_lines,
            left_index=True,
            right_index=True,
        )
        condition_empty = dangling["tie_line_id"] == ""
        dangling.loc[~condition_empty, "type"] = "TIE_LINE"
        dangling.loc[condition_empty, "tie_line_id"] = dangling[condition_empty].index
        dangling.rename(columns={"tie_line_id": "id"}, inplace=True)
        dangling.set_index("id", inplace=True)

        station_elements = station_elements.drop(dangling_index)
        station_elements = pd.concat([station_elements, dangling])

    return station_elements


def load_powsybl_from_fs(
    filesystem: AbstractFileSystem,
    file_path: Path,
    parameters: Optional[Dict[str, str]] = None,
    post_processors: Optional[List[str]] = None,
    report_node: Optional[ReportNode] = None,
    allow_variant_multi_thread_access: bool = False,
) -> pypowsybl.network.Network:
    """Load any supported Powsybl network format from a filesystem.

    Supported standard Powsybl formats like CGMES (.zip), powsybl nativa (.xiddm), UCTE (.uct), Matpower (.mat).
    For all supported formats, see pypowsybl documentation for `pypowsybl.network.load`:
    https://powsybl.readthedocs.io/projects/powsybl-core/en/stable/grid_exchange_formats/index.html

    Parameters
    ----------
    filesystem : AbstractFileSystem
        The filesystem to load the Powsybl network from.
    file_path : Path
        The path to the Powsybl network in the filesystem.
    parameters : Optional[Dict[str, str]], optional
        Additional parameters to pass to the pypowsybl.network.load function, by default None
    post_processors : Optional[List[str]], optional
        a list of import post processors (will be added to the ones defined by the platform config), by default None
    report_node : Optional[ReportNode], optional
        the reporter to be used to create an execution report
    allow_variant_multi_thread_access : bool, optional
        allow multi-thread access to variant, by default False

    Returns
    -------
    pypowsybl.network.Network
        The loaded Powsybl network.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_grid_path = Path(temp_dir) / file_path.name
        filesystem.download(
            str(file_path),
            str(tmp_grid_path),
        )
        return pypowsybl.network.load(
            file=str(tmp_grid_path),
            parameters=parameters,
            post_processors=post_processors,
            report_node=report_node,
            allow_variant_multi_thread_access=allow_variant_multi_thread_access,
        )


def save_lf_params_to_fs(
    lf_params: pypowsybl.loadflow.Parameters,
    filesystem: AbstractFileSystem,
    file_path: Path,
    make_dir: bool = True,
    overwrite: bool = False,
) -> None:
    """Save the loadflow parameters to a filesystem.

    The saved parameters are the ones every later step runs with, e.g. the importer saves the parameters it found to
    converge. They are not overwritten unless ``overwrite`` is set, so a later step cannot silently replace them.

    Parameters
    ----------
    lf_params : pypowsybl.loadflow.Parameters
        The loadflow parameters to save.
    filesystem : AbstractFileSystem
        The filesystem to save the loadflow parameters to.
    file_path : Path
        The path to save the loadflow parameters in the filesystem.
    make_dir: bool
        create parent folder if not exists.
    overwrite: bool
        Whether existing parameters may be replaced, by default False. Only the owner of the parameters, e.g. the
        importer re-importing into the same folder, sets it.

    Raises
    ------
    FileExistsError
        If parameters are already saved at file_path and overwrite is not set.
    """
    if not overwrite and filesystem.exists(str(file_path)):
        raise FileExistsError(
            f"Loadflow parameters are already saved at {file_path}, they are not overwritten. "
            "Load them with load_lf_params_from_fs, or pass overwrite=True if you own them."
        )
    # This is a hack, as long as the saving/loading bug is not fixed in pypowsybl:
    # https://github.com/powsybl/pypowsybl/issues/1153
    _json = json.loads(lf_params.to_json())
    _json["provider_parameters"] = lf_params.provider_parameters
    json_str = json.dumps(_json)

    if make_dir:
        filesystem.makedirs(Path(file_path).parent.as_posix(), exist_ok=True)
    # save json string to filesystem
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_grid_path = Path(temp_dir) / file_path.name
        with open(tmp_grid_path, "w") as f:
            f.write(json_str)
        filesystem.upload(
            str(tmp_grid_path),
            str(file_path),
        )


def load_lf_params_from_fs(
    filesystem: AbstractFileSystem,
    file_path: Path,
) -> pypowsybl.loadflow.Parameters:
    """Load the loadflow parameters from a filesystem.

    Parameters
    ----------
    filesystem : AbstractFileSystem
        The filesystem to load the loadflow parameters from.
    file_path : Path
        The path to the loadflow parameters in the filesystem.

    Returns
    -------
    pypowsybl.loadflow.Parameters
        The loaded loadflow parameters.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_grid_path = Path(temp_dir) / file_path.name
        filesystem.download(
            str(file_path),
            str(tmp_grid_path),
        )
        with open(tmp_grid_path, "r") as f:
            json_str = f.read()
            _json = json.loads(json_str)
            provider_params = _json.pop("provider_parameters", {})
            json_str = json.dumps(_json)
        params = pypowsybl.loadflow.Parameters.from_json(json_str)
        params.provider_parameters = provider_params
        return params


def save_powsybl_to_fs(
    net: pypowsybl.network.Network,
    filesystem: AbstractFileSystem,
    file_path: Path,
    format: Optional[Literal["CGMES", "XIIDM", "UCTE", "MATPOWER"]] = "XIIDM",
    make_dir: bool = True,
) -> None:
    """Save any supported Powsybl network format to a filesystem.

    Supported standard Powsybl formats like CGMES (.zip), powsybl nativa (.xiddm), UCTE (.uct), Matpower (.mat).
    For all supported formats, see pypowsybl documentation for `pypowsybl.network.save`:
    https://powsybl.readthedocs.io/projects/powsybl-core/en/stable/grid_exchange_formats/index.html

    Parameters
    ----------
    net : pypowsybl.network.Network
        The Powsybl network to save.
    filesystem : AbstractFileSystem
        The filesystem to save the Powsybl network to.
    file_path : Path
        The path to save the Powsybl network in the filesystem.
    format : Optional[Literal["CGMES", "XIIDM", "UCTE", "MATPOWER"]], optional
        The format to save the Powsybl network in, by default "CGMES".
    make_dir: bool
        create parent folder if not exists.
    """
    if make_dir:
        filesystem.makedirs(Path(file_path).parent.as_posix(), exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_grid_path = Path(temp_dir) / file_path.name
        net.save(str(tmp_grid_path), format=format)
        filesystem.upload(
            str(tmp_grid_path),
            str(file_path),
        )


def balance_grid(net: Network, method: Literal["ac", "dc"], lf_params: pypowsybl.loadflow.Parameters) -> bool:
    """Balance the grid in place: distribute the slack with a loadflow and write it into the injection targets.

    The active power of generators and batteries after the loadflow becomes their target_p, in AC the reactive power
    their target_q as well. A loadflow on the balanced grid then gives the same flows with (almost) no slack mismatch,
    also without a distributed slack. This is what a security analysis needs that runs its contingencies without a
    distributed slack, like the DC one, but has to keep the N-0 flows of the distributed slack.

    AC and DC balance differently: an AC balance covers the losses as well, a DC balance only the imbalance of
    generation and load. Balance with the method of the analysis that follows, after every topology change.

    Parameters
    ----------
    net : Network
        The powsybl network to balance. It is modified in place, its loadflow results are overwritten.
    method : Literal["ac", "dc"]
        The loadflow that distributes the slack.
    lf_params : pypowsybl.loadflow.Parameters
        The loadflow parameters. Without a distributed slack there is nothing to distribute, the grid is left alone.

    Returns
    -------
    bool
        Whether the grid was balanced. False if the parameters have no distributed slack, or if the loadflow of the
        main component did not converge, in which case the targets are left unchanged and a warning is logged, so
        the analysis that follows reports the failure.
    """
    if not lf_params.distributed_slack:
        return False
    run = pypowsybl.loadflow.run_ac if method == "ac" else pypowsybl.loadflow.run_dc
    component_results = run(net, lf_params)
    main = [result for result in component_results if result.connected_component_num == 0]
    if not main or main[0].status != ComponentStatus.CONVERGED:
        logger.warning(
            "The loadflow did not converge, the grid is not balanced",
            method=method,
            status=main[0].status_text if main else "no main component",
        )
        return False

    # Injections without a result, like disconnected ones or those of an island without a slack, keep their targets
    target_columns = ["target_p", "target_q"] if method == "ac" else ["target_p"]
    generators = net.get_generators(attributes=["p", "q", *target_columns])
    generators["target_p"] = (-generators["p"]).fillna(generators["target_p"])
    batteries = net.get_batteries(attributes=["p", "q", *target_columns])
    batteries["target_p"] = (-batteries["p"]).fillna(batteries["target_p"])
    if method == "ac":
        generators["target_q"] = (-generators["q"]).fillna(generators["target_q"])
        batteries["target_q"] = (-batteries["q"]).fillna(batteries["target_q"])
    net.update_generators(generators[target_columns])
    net.update_batteries(batteries[target_columns])
    return True
