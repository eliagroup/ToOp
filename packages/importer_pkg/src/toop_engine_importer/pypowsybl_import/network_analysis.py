# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Module contains network analysis functions.

File: network_analysis.py
Author: Nico Westerbeck, Benjamin Petrick
Created: 2024-Q1
"""

from pathlib import Path

import pandas as pd
import structlog
from fsspec import AbstractFileSystem
from pypowsybl.network.impl.network import Network
from toop_engine_importer.pypowsybl_import.data_classes import (
    PreProcessingStatistics,
)

logger = structlog.get_logger(__name__)


def remove_branches_across_switch(net: Network) -> pd.DataFrame:
    """Remove all branches that span across a closed switch, i.e. have the same from+to bus.

    Parameters
    ----------
    net: Network
        The network to modify. Note: This function modifies the network in place.

    Returns
    -------
    to_remove: pd.DataFrame
        The branches that were removed.

    """
    # remove branches that span across a closed switch
    # the bus1_id == bus2_id, in case the branch is a closed switch
    # in case no switch is between the buses, bus1_id != bus2_id
    # -> a line between two buses is not removed, if there is no switch between them
    to_remove = net.get_branches()[
        (net.get_branches()["bus1_id"] == net.get_branches()["bus2_id"])
        & (net.get_branches()["connected1"] & net.get_branches()["connected2"])
    ]
    net.remove_elements(to_remove.index)
    return to_remove


def get_branches_df_with_element_name(network: Network) -> pd.DataFrame:
    """Get the branches with the element name.

    Parameters
    ----------
    network : Network
        The network object

    Returns
    -------
    pd.DataFrame
        The branches with the element name

    """
    branches = network.get_branches(all_attributes=True)
    lines = network.get_lines(all_attributes=True)["elementName"]
    trafos = network.get_2_windings_transformers(all_attributes=True)["elementName"]
    tie_lines = network.get_tie_lines(all_attributes=True)[["elementName_1", "elementName_2", "pairing_key"]]
    tie_lines["elementName"] = tie_lines["elementName_1"] + " + " + tie_lines["elementName_2"]
    tie_lines = tie_lines[["elementName", "pairing_key"]]

    branches = branches.merge(lines, how="left", on="id", suffixes=("", "_1"))
    branches = branches.merge(trafos, how="left", on="id", suffixes=("", "_2"))
    branches = branches.merge(tie_lines, how="left", on="id", suffixes=("", "_3"))
    branches["elementName"] = branches["elementName"].combine_first(branches["elementName_2"])
    branches["elementName"] = branches["elementName"].combine_first(branches["elementName_3"])
    branches = branches.drop(columns=["elementName_2", "elementName_3"])
    return branches


def apply_ignore_list(
    statistics: PreProcessingStatistics,
    ignore_list_file: str | Path | None,
    filesystem: AbstractFileSystem,
) -> PreProcessingStatistics:
    """Read the ignore list into the black list ids of the statistics.

    Deprecated: the import no longer applies white, black or ignore lists.

    Parameters
    ----------
    statistics : PreProcessingStatistics
        The statistics to fill with the black list ids.
        Note: The statistics are modified in place.
    ignore_list_file : str | Path | None
        The path to the ignore list file, if None, no ignore list is applied.
    filesystem : AbstractFileSystem
        The filesystem to use to read the files.

    Returns
    -------
    statistics: PreProcessingStatistics
        The statistics with the black list ids.
    """
    if ignore_list_file is not None:
        with filesystem.open(str(ignore_list_file), "r") as file:
            ignore_df = pd.read_csv(file, sep=";")
        statistics.import_result.n_black_list = len(ignore_df)
        ignore_df = ignore_df[ignore_df["grid_model_id"].notnull()]
        statistics.id_lists["black_list"] = ignore_df["grid_model_id"].to_list()
        statistics.import_result.n_black_list_applied = len(ignore_df["grid_model_id"])
    else:
        statistics.id_lists["black_list"] = []
    return statistics


def remove_branches_with_same_bus(network: Network) -> None:
    """Remove branches that have the same bus.

    Note: This function should move into the Backend at some point.

    Parameters
    ----------
    network : Network
        The network to modify.
        Note: This function modifies the network in place.
    """
    branches = network.get_branches()
    cond_same_bus_id = branches["bus1_id"] == branches["bus2_id"]
    cond_has_bus_id = branches["bus1_id"]
    same_bus_branches = branches[cond_same_bus_id & cond_has_bus_id].index

    network.remove_elements(list(same_bus_branches))

    if len(same_bus_branches) > 0:
        logger.warning(
            f"Removed {len(same_bus_branches)} branches with the same bus id. Please check the network for inconsistencies.",
            removed_branch_ids=same_bus_branches.tolist(),
        )


def set_tie_line_boundary_equivalents(net: Network) -> None:
    """Set every tie-line boundary component to its loadflow equivalent.

    When a reduction removes one endpoint of a tie line, PowSyBl retains the
    other endpoint as a boundary line. Keeping its solved setpoint beforehand
    preserves the original active exchange after that reduction.

    Notes
    -----
    - This function modifies the network in place.
    - Expects a network with a solved loadflow.

    Parameters
    ----------
    net : Network
        The network to modify.
    """
    boundary_lines = net.get_boundary_lines(attributes=["boundary_p", "boundary_q", "paired"])
    boundary_lines = boundary_lines[boundary_lines["paired"]]
    boundary_lines.rename(columns={"boundary_p": "p0", "boundary_q": "q0"}, inplace=True)
    boundary_lines = boundary_lines[["p0", "q0"]]
    boundary_lines["p0"] = boundary_lines["p0"].fillna(0.0) * -1
    boundary_lines["q0"] = boundary_lines["q0"].fillna(0.0) * -1
    net.update_boundary_lines(boundary_lines)
