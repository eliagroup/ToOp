# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Helper functions to translate the N-1 definition into a usable format for Powsybl.

This includes translating contingencies, monitored elements and collecting
the necessary data from the network, so this only has to happen once.
"""

import hashlib
from copy import deepcopy

import networkx as nx
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pandera.typing as pat
import pypowsybl
import structlog
from beartype.typing import Collection, Literal, Optional, Protocol, Sequence, Union, get_args, runtime_checkable
from pydantic import BaseModel
from pypowsybl._pypowsybl import PostContingencyResult, PreContingencyResult
from pypowsybl.network import Network
from toop_engine_interfaces.interface_helpers import get_empty_dataframe_from_model
from toop_engine_interfaces.loadflow_result_helpers import get_failed_branch_results, get_failed_node_results
from toop_engine_interfaces.loadflow_results import (
    BranchResultSchema,
    BranchSide,
    ConvergedSchema,
    ConvergenceStatus,
    LoadflowResultTable,
    NodeResultSchema,
    RegulatingElementResultSchema,
    RegulatingElementType,
    VADiffResultSchema,
)
from toop_engine_interfaces.nminus1_definition import (
    POWSYBL_SUPPORTED_ID_TYPES,
    Contingency,
    GridElement,
    MonitoredElement,
    Nminus1Definition,
)
from toop_engine_interfaces.types import OperationalLimit
from typing_extensions import TypedDict

logger = structlog.get_logger(__name__)

# The operational limit names that are checked for every monitored branch.
BRANCH_LIMIT_NAMES = tuple(
    limit.value
    for limit in (
        OperationalLimit.PERMANENT,
        OperationalLimit.DACF_PERMANENT_N_1,
        OperationalLimit.ARTIFICIAL_N_0,
        OperationalLimit.ARTIFICIAL_N_1,
        OperationalLimit.ARTIFICIAL_DC_N_0,
        OperationalLimit.ARTIFICIAL_DC_N_1,
    )
)


@runtime_checkable
class PowsyblBranchLimitCacheProtocol(Protocol):
    """Protocol for cache objects that provide prepared branch limits and reuse validation."""

    branch_limits: pd.DataFrame

    def matches(self, monitored_branches: Sequence[str], chosen_limit: str, current_limit_fingerprint: str) -> bool:
        """Return whether the cache entry can be reused for the current request."""


def convert_powsybl_status(
    status: Union[pypowsybl.loadflow.ComponentStatus, pypowsybl.security.ComputationStatus],
) -> str:
    """Convert a powsybl status to the ConvergenceStatus value of the same name.

    The pre-contingency result carries a pypowsybl.loadflow.ComponentStatus, the post-contingency results a
    pypowsybl.security.ComputationStatus. Both share their names with ConvergenceStatus, but not their values, e.g.
    the value 3 is FAILED for the security status and NO_CALCULATION for the loadflow status. So the conversion goes
    by name.

    Parameters
    ----------
    status : Union[pypowsybl.loadflow.ComponentStatus, pypowsybl.security.ComputationStatus]
        The powsybl status to convert.

    Returns
    -------
    str
        The ConvergenceStatus value, e.g. "CONVERGED" or "NO_IMPACT".
    """
    return ConvergenceStatus[status.name].value


def validate_powsybl_id_type(nminus1_definition: Nminus1Definition) -> None:
    """Validate that the ids of the N-1 definition can be used on a powsybl network.

    The powsybl translation uses the ids as the ids of the network, whatever the id type. A missing id type means
    powsybl ids, see Nminus1Definition.id_type. Only id types of other backends, e.g. unique_pandapower, are rejected.

    Parameters
    ----------
    nminus1_definition : Nminus1Definition
        The N-1 definition to validate.

    Raises
    ------
    ValueError
        If the id type is set and not one of POWSYBL_SUPPORTED_ID_TYPES.
    """
    id_type = nminus1_definition.id_type or "powsybl"
    if id_type not in (supported_ids := get_args(POWSYBL_SUPPORTED_ID_TYPES)):
        raise ValueError(
            f"Unsupported id_type {nminus1_definition.id_type}. Only {supported_ids} are supported for Powsybl."
        )


class PowsyblContingency(BaseModel):
    """A Powsybl contingency.

    This is a simplified version of the PandapowerContingency that is used in Powsybl.
    It contains only the necessary information to run an N-1 analysis in Powsybl.
    """

    id: str
    """The unique id of the contingency."""

    name: str = ""
    """The name of the contingency."""

    elements: list[str]
    """The list of outaged element ids."""

    def is_basecase(self) -> bool:
        """Check if the contingency is a basecase.

        A basecase contingency has no outaged elements.
        """
        return len(self.elements) == 0


class PowsyblMonitoredElements(TypedDict):
    """A dictionary to hold the monitored element ids for the N-1 analysis.

    This is used to store the monitored elements in a format that can be used in Powsybl.
    """

    branches: list[str]
    trafo3w: list[str]
    switches: list[str]
    voltage_levels: list[str]
    buses: list[str]


class PowsyblAnalysisOptions(BaseModel):
    """What the monitored element runner of powsybl reports and solves beyond the N-1 definition.

    The N-1 definition is shared with the pandapower backend; these settings only exist for a powsybl security
    analysis. Everything is off by default. See ``docs/contingency_analysis/islands_and_slack.md``.

    Which synchronous components are solved is not an option: it is the component mode of the load flow parameters.
    """

    model_config = {"frozen": True}

    fill_no_impact_contingencies: bool = False
    """Give a contingency powsybl reports no result for the base case values and status.

    Powsybl leaves out contingencies that do not change the network, e.g. the outage of an element that is already
    disconnected. By default they have no result rows and the status NO_CALCULATION. A contingency without elements
    always gets the base case values."""

    slack_by_contingency: dict[str, list[str]] = {}
    """Contingency id to the slack to use instead of the one of the load flow parameters, as injection ids (their
    bus), bus breaker bus ids or bus ids. AC only. Contingencies with the same slack share a security analysis.

    For a single slack only: OpenLoadFlow keeps the slack at its bus when a contingency takes the slack generator
    out, so the bus goes on supplying the power of the lost generator and the outage changes next to nothing."""

    bus_voltage_levels: Optional[list[str]] = None
    """The voltage levels whose buses are reported in every contingency. If None, they are those of the monitored
    buses and switches and of both ends of the monitored and outaged branches. Bus results are the largest part of
    the result, so give them when fewer are needed. A monitored bus has results only where its voltage level is
    reported; one that is in neither these nor ``bus_voltage_levels_by_contingency`` is logged with a warning."""

    bus_voltage_levels_by_contingency: dict[str, list[str]] = {}
    """Contingency id to further voltage levels whose buses are reported in that contingency and in the base case."""


class PowsyblNMinus1Definition(BaseModel):
    """A Powsybl N-1 definition.

    This is a simplified version of the NMinus1Definition that is used in Powsybl.
    It contains only the necessary information to run an N-1 analysis in Powsybl.
    """

    model_config = {"arbitrary_types_allowed": True}

    contingencies: list[PowsyblContingency]
    """The outages to be considered. Maps contingency id to outaged element ids."""

    monitored_elements: PowsyblMonitoredElements
    """The list of branches with two sides, to be monitored during the N-1 analysis."""

    missing_elements: list[GridElement] = []
    """A list of monitored elements that are not present in the network."""

    missing_contingencies: list[Contingency] = []
    """A list of contingencies whose elements are (partially) not present in the network."""

    branch_limits: pd.DataFrame
    """The branch limits to be used during the N-1 analysis. If None, the default limits will be used."""

    blank_va_diff: pd.DataFrame
    """The buses to be used during the N-1 analysis. This is used to determine the voltage levels of the monitored buses.
    Could be a busbar section or a bus_breaker_buse depending on the model type."""

    bus_map: pd.DataFrame
    """A mapping from busbar sections and bus breaker buses to bus breaker buses, electrical buses and voltage_levels.
      This help to always get the correct buses, even if the model type changes."""

    element_name_mapping: dict[str, str]
    """A mapping from element ids to their names. This is used to convert the element ids to their names in the results."""

    contingency_name_mapping: dict[str, str]
    """A mapping from contingency ids to their names.
    This is used to convert the contingency ids to their names in the results."""

    voltage_levels: pd.DataFrame
    """The voltage levels of the buses. This is used to determine voltage limits."""

    distributed_slack: bool = True
    """Whether to distribute the slack across the generators in the grid. Only relevant for powsybl grids."""

    basecase_id: Optional[str] = None
    """The id of the base case contingency of the original N-1 definition, if it has one.

    Only this contingency is run as the base case. Any other contingency without elements cannot change the grid and
    is reported with the base case values."""

    bus_voltage_levels_by_contingency: dict[str, list[str]] = {}
    """Contingency id to voltage levels whose buses are reported in that contingency only, on top of the monitored
    ones. Bus results are the largest part of a security analysis result, so a voltage level that matters in a few
    contingencies is cheaper here than among the monitored voltage levels."""

    fill_no_impact_contingencies: bool = False
    """Whether a contingency powsybl reports no result for gets the base case values and status.

    Powsybl leaves out contingencies that do not change the network, e.g. the outage of an element that is already
    disconnected. By default they have no result rows and the status NO_CALCULATION."""

    slack_by_contingency: dict[str, list[str]] = {}
    """Contingency id to the slack of its security analysis, see ``PowsyblAnalysisOptions.slack_by_contingency``."""

    contingency_propagation: bool = False
    """Whether to enable powsybl's contingency propagation in the N-1 analysis.

    https://powsybl.readthedocs.io/projects/powsybl-open-loadflow/en/latest/security/parameters.html
    Security Analysis will determine by topological search the switches with type circuit breakers
    (i.e. capable of opening fault currents) that must be opened to isolate the fault. Depending on the network structure,
    this could lead to more equipments to be simulated as tripped, because disconnectors and load break switches
    (i.e., not capable of opening fault currents) are not considered.
    """

    def __getitem__(self, key: str | int | slice) -> "PowsyblNMinus1Definition":
        """Get a subset of the nminus1definition based on the contingencies.

        If a string is given, the contingency id must be in the contingencies list.
        If an integer or slice is given, the case id will be indexed by the integer or slice.
        """
        if isinstance(key, str):
            contingency_ids = [contingency.id for contingency in self.contingencies]
            if key not in contingency_ids:
                raise KeyError(f"Contingency id {key} not in contingencies.")
            index = contingency_ids.index(key)
            index = slice(index, index + 1)
        elif isinstance(key, int):
            index = slice(key, key + 1)
        elif isinstance(key, slice):
            index = key
        else:
            raise TypeError("Key must be a string, int or slice.")

        updated_definition = self.model_copy(
            update={
                "contingencies": self.contingencies[index],
            }
        )
        # pylint: disable=unsubscriptable-object
        return PowsyblNMinus1Definition.model_validate(updated_definition)


def translate_contingency_to_powsybl(
    contingencies: list[Contingency],
    identifiables: pd.Index,
) -> tuple[list[PowsyblContingency], list[Contingency]]:
    """Translate the contingencies to a format that can be used in Powsybl.

    The contingencies are translated one to one, their elements are not propagated. Propagating them is up to powsybl
    (provider parameter contingencyPropagation) or to the caller, see propagate_busbar_contingencies.

    Parameters
    ----------
    contingencies : list[Contingency]
        The list of contingencies to translate.
    identifiables : pd.DataFrame
        A dataframe containing the identifiables of the network.
        This is used to check if the elements are present in the network.

    Returns
    -------
    pow_contingency: list[PowsyblContingency]
        A list of PowsyblContingency objects, each containing the id, name and elements.
    missing_contingency: list[Contingency]
        A list of all contingencies that are not fully present in the network.
    """
    pow_contingencies = []
    missing_contingencies = []
    for contingency in contingencies:
        outaged_elements = []
        for element in contingency.elements:
            if element.id not in identifiables:
                missing_contingencies.append(contingency)
                break
            outaged_elements.append(element.id)
        else:
            pp_contingency = PowsyblContingency(
                id=contingency.id,
                name=contingency.name or "",
                elements=list(dict.fromkeys(outaged_elements)),
            )
            pow_contingencies.append(pp_contingency)

    return pow_contingencies, missing_contingencies


def _get_bus_contingency_expansions(net: Network) -> dict[str, list[str]]:
    """Expand busbar contingencies using the node-breaker propagation topology.

    Parameters
    ----------
    net : Network
        The Powsybl network whose node-breaker topology should be used for busbar propagation.

    Returns
    -------
    dict[str, list[str]]
        Mapping from each busbar section id to the sorted busbar section ids that should be
        jointly outaged after propagation across closed disconnectors.
    """
    busbar_sections = net.get_busbar_sections(attributes=["voltage_level_id"])
    if busbar_sections.empty:
        return {}

    expansions: dict[str, list[str]] = {}
    for voltage_level_id, busbars_at_voltage_level in busbar_sections.groupby("voltage_level_id"):
        propagation_map = get_busbar_propagation_map(net, str(voltage_level_id))
        for busbar_id in busbars_at_voltage_level.index.astype(str):
            expansions[busbar_id] = sorted({busbar_id, *propagation_map.get(busbar_id, [])})

    return expansions


def propagate_busbar_contingencies(nminus1_definition: Nminus1Definition, net: Network) -> Nminus1Definition:
    """Propagate the busbar contingencies of the N-1 definition like the DC solver models busbar outages.

    Every busbar section of a contingency is expanded to the busbar sections it reaches through closed disconnectors,
    stopping at breakers, see get_busbar_propagation_map. This is the outage the DC solver computes for a busbar, not
    the fault isolation of powsybl, which opens the breakers around the fault. Use it only to compare a powsybl
    security analysis with the DC solver, and run that analysis with the provider parameter contingencyPropagation
    switched off, so the contingencies are not propagated twice.

    The propagation depends on the switch states, so propagate again after every topology change.

    Parameters
    ----------
    nminus1_definition : Nminus1Definition
        The N-1 definition to propagate. It is not modified.
    net : Network
        The network in the topology the security analysis runs on.

    Returns
    -------
    Nminus1Definition
        A copy of the definition whose busbar contingencies hold the propagated busbar sections, with the contingency
        ids and names unchanged.
    """
    if not any(
        element.kind == "bus" for contingency in nminus1_definition.contingencies for element in contingency.elements
    ):
        return nminus1_definition
    expansions = _get_bus_contingency_expansions(net)
    if not expansions:
        return nminus1_definition
    busbar_names = net.get_busbar_sections(attributes=["name"])["name"].fillna("").astype(str).to_dict()

    contingencies = []
    for contingency in nminus1_definition.contingencies:
        elements: dict[str, GridElement] = {}
        for element in contingency.elements:
            elements.setdefault(element.id, element)
            if element.kind != "bus":
                continue
            for busbar_id in expansions.get(element.id, []):
                elements.setdefault(
                    busbar_id,
                    GridElement(id=busbar_id, name=busbar_names.get(busbar_id, ""), type="BUSBAR_SECTION", kind="bus"),
                )
        contingencies.append(contingency.model_copy(update={"elements": list(elements.values())}))
    return nminus1_definition.model_copy(update={"contingencies": contingencies})


def get_monitored_branch_ids_for_powsybl(nminus1_definition: Nminus1Definition, branches: pd.DataFrame) -> list[str]:
    """Get the monitored two-sided branches of the N-1 definition that exist in the network.

    These are the branches whose results and limits the Powsybl contingency analysis reports.

    Parameters
    ----------
    nminus1_definition : Nminus1Definition
        The N-1 definition holding the monitored elements.
    branches : pd.DataFrame
        The branches of the network, indexed by id, with a ``type`` column.

    Returns
    -------
    list[str]
        The ids of the monitored lines, two-winding transformers and tie lines, in N-1 definition order.
    """
    two_sided_branch_ids = set(branches.index[branches["type"].isin(["LINE", "TWO_WINDINGS_TRANSFORMER", "TIE_LINE"])])
    return [
        element.id
        for element in nminus1_definition.monitored_elements
        if element.kind == "branch" and element.id in two_sided_branch_ids
    ]


def get_monitored_trafo3w_ids_for_powsybl(nminus1_definition: Nminus1Definition, trafo3w_ids: Collection[str]) -> list[str]:
    """Get the monitored three winding transformers of the N-1 definition that exist in the network.

    Parameters
    ----------
    nminus1_definition : Nminus1Definition
        The N-1 definition holding the monitored elements.
    trafo3w_ids : Collection[str]
        The ids of the three winding transformers of the network.

    Returns
    -------
    list[str]
        The ids of the monitored three winding transformers, in N-1 definition order.
    """
    known = set(trafo3w_ids)
    return [
        element.id for element in nminus1_definition.monitored_elements if element.kind == "branch" and element.id in known
    ]


def translate_monitored_elements_to_powsybl(
    nminus1_definition: Nminus1Definition, branches: pd.DataFrame, buses: pd.DataFrame, switches: pd.DataFrame
) -> tuple[PowsyblMonitoredElements, dict[str, str], list[GridElement]]:
    """Translate the monitored elements to a format that can be used in Powsybl.

    Also adds busses that are not monitored per se, but are needed for the voltage angle difference calculation.

    Parameters
    ----------
    nminus1_definition: Nminus1Definition
        The original Nminus1Definition containing the monitored elements and outages.
    branches : pd.DataFrame
        The dataframe containing the branches of the network and their voltage_id including 3w-trafos.
    buses : pd.DataFrame
        The dataframe containing the buses of the network and their voltage_id.
        These include busbar sections and bus_breaker buses.
    switches : pd.DataFrame
        The dataframe containing the switches of the network and their voltage_id.


    Returns
    -------
    monitored_elements: PowsyblMonitoredElements
        A dictionary containing the monitored elements in a format that can be used in Powsybl.
    element_name_mapping: dict[str, str]
        A mapping from element ids to their names. This is used to convert the element ids to their names in the results.
    missing_elements: list[GridElement]
        A list of monitored elements that are not present in the network.
    """
    monitored_elements = nminus1_definition.monitored_elements
    all_monitored_branches = [element.id for element in monitored_elements if element.kind == "branch"]
    missing_branches = set(all_monitored_branches) - set(branches.index)
    monitored_branches = get_monitored_branch_ids_for_powsybl(nminus1_definition, branches)

    monitored_trafo3w = get_monitored_trafo3w_ids_for_powsybl(
        nminus1_definition, branches.index[branches["type"] == "THREE_WINDINGS_TRANSFORMER"]
    )

    all_monitored_buses = [element.id for element in monitored_elements if element.kind == "bus"]
    missing_buses = set(all_monitored_buses) - set(buses.index)
    monitored_buses = [bus_id for bus_id in all_monitored_buses if bus_id not in missing_buses]

    all_monitored_switches = [element.id for element in monitored_elements if element.kind == "switch"]
    missing_switches = set(all_monitored_switches) - set(switches.index)
    monitored_switches = [switch_id for switch_id in all_monitored_switches if switch_id not in missing_switches]

    # The voltagelevels of outaged branches are relevant for the voltage angle difference calculation.
    all_outaged_branch_ids = [
        elem.id for contingency in nminus1_definition.contingencies for elem in contingency.elements if elem.kind == "branch"
    ]
    missing_outage_branches = set(all_outaged_branch_ids) - set(branches.index)
    outaged_branch_df = branches.loc[
        [branch_id for branch_id in all_outaged_branch_ids if branch_id not in missing_outage_branches]
    ]
    outaged_branch_ids = outaged_branch_df.loc[
        outaged_branch_df.type.isin(["LINE", "TWO_WINDINGS_TRANSFORMER", "TIE_LINE"])
    ].index.tolist()
    monitored_voltage_levels = set(
        buses.loc[monitored_buses, "voltage_level_id"].unique().tolist()
        + switches.loc[monitored_switches, "voltage_level_id"].unique().tolist()
        + branches.loc[monitored_branches + outaged_branch_ids, "voltage_level1_id"].unique().tolist()
        + branches.loc[monitored_branches + outaged_branch_ids, "voltage_level2_id"].unique().tolist()
    )
    powsybl_monitored_elements = PowsyblMonitoredElements(
        branches=monitored_branches,
        trafo3w=monitored_trafo3w,
        switches=monitored_switches,
        buses=monitored_buses,
        voltage_levels=list(monitored_voltage_levels),
    )

    element_name_mapping = {element.id: element.name or "" for element in monitored_elements}
    missing_element_ids = missing_branches | missing_buses | missing_switches
    missing_elements = [element for element in monitored_elements if element.id in missing_element_ids]
    return powsybl_monitored_elements, element_name_mapping, missing_elements


def prepare_branch_limits(branch_limits: pd.DataFrame, chosen_limit: str, monitored_branches: list[str]) -> pd.DataFrame:
    """Prepare the branch limits for the N-1 analysis.

    This is done here, to avoid having to do this in every process.

    Parameters
    ----------
    branch_limits : pd.DataFrame
        The dataframe containing the branch limits of the network.
    chosen_limit : str
        The name of the limit to be used for the N-1 analysis. This is usually "permanent_limit".
        #TODO Decide if and how this could be extended to other limits.
    monitored_branches : list[str]
        The list of branches to be monitored during the N-1 analysis.

    Returns
    -------
    branch_limits : pd.DataFrame
        The dataframe indexed by element_id and side. The column "value" holds the chosen limit and there is one
        column per entry of BRANCH_LIMIT_NAMES (NaN where the limit does not exist).
    """
    translated_limits = branch_limits.reset_index()
    translated_limits = translated_limits[translated_limits["element_id"].isin(monitored_branches)].copy()
    translated_limits["side"] = translated_limits["side"].map({"ONE": 1, "TWO": 2, "THREE": 3})
    limit_names = list(dict.fromkeys([*BRANCH_LIMIT_NAMES, chosen_limit]))
    translated_limits = translated_limits[translated_limits["name"].isin(limit_names)]
    limits_per_side = (
        translated_limits.groupby(by=["element_id", "side", "name"])["value"]
        .min()
        .unstack("name")
        .reindex(columns=limit_names)
        .astype(float)
    )
    chosen_values = limits_per_side[chosen_limit]
    limits_per_side = limits_per_side[list(BRANCH_LIMIT_NAMES)]
    limits_per_side.columns.name = None
    limits_per_side.insert(0, "value", chosen_values)
    return limits_per_side


def get_blank_va_diff(
    all_outages: list[str], single_branch_outages: dict[str, str], monitored_switches: list[str]
) -> pd.DataFrame:
    """Get a blank dataframe for the voltage angle difference results.

    This already includes all possible contingencies and monitored switches.
    The buses of the switches and the outaged branches are added later.

    Parameters
    ----------
    all_outages : list[str]
        The list of all outages to be considered. For all of these cases, all switches need to be checked
    single_branch_outages : dict[str, str]
        A dictionary mapping contingency ids to single outaged element ids.
        For all of these cases, the specific outaged branch need to be checked.
    monitored_switches : list[str]
        The list of monitored switches to be considered. These are only the switches that are open and retained.

    Returns
    -------
    pd.DataFrame
        A blank dataframe with the correct index for the voltage angle difference results.
        The index is a MultiIndex with the following levels:
        - timestep: The timestep of the results
        - contingency: The contingency id (including an empty string for the base case)
        - element: The element id (the switch or outaged branch)
    """
    basecase_in_result = ""
    switch_va_diff_df = pd.DataFrame(
        index=pd.MultiIndex.from_product(
            [
                [basecase_in_result, *all_outages],  # Add the empty string for the basecase
                monitored_switches,
            ],
            names=["contingency", "element"],
        )
    )
    outage_va_diff_df = pd.DataFrame(
        index=pd.MultiIndex.from_product(
            [
                single_branch_outages.keys(),
            ],
            names=["contingency"],
        )
    )
    outage_va_diff_df["element"] = single_branch_outages.values()
    outage_va_diff_df.set_index(["element"], append=True, inplace=True)
    blank_va_diff_df = pd.concat([switch_va_diff_df, outage_va_diff_df], axis=0)
    return blank_va_diff_df


def get_blank_va_diff_with_buses(
    branches: pd.DataFrame,
    switches: pd.DataFrame,
    pow_contingencies: list[PowsyblContingency],
    monitored_switches: list[str],
    basecase_id: Optional[str] = None,
) -> pd.DataFrame:
    """Get a blank dataframe for the voltage angle difference results with the buspairs that need checking.

    The buspairs are bus_breaker_buses (net.get_bus_breaker_view_buses)

    Parameters
    ----------
    branches : pd.DataFrame
        The dataframe containing the branches of the network and their bus_breaker_buses.
    switches : pd.DataFrame
        The dataframe containing the switches of the network and their bus_breaker_buses.
    pow_contingencies: list[PowsyblContingency]
        The list of all contingencies to be considered. For all of these cases, all switches need to be checked.
        For single outages we also consider the outaged branches.
    monitored_switches : list[str]
        The list of monitored switches to be considered. These are only the switches that are open and retained.
    basecase_id : Optional[str]
        The id of the declared base case. Other contingencies without elements are then reported with the base case
        values, so they get the rows of the monitored switches as well.

    Returns
    -------
    pd.DataFrame
        A blank dataframe with the correct index for the voltage angle difference results.
        The index is a MultiIndex with the following levels:
        - contingency: The contingency id (including an empty string for the base case)
        - element: The element id (the switch or outaged branch)
        - bus_breaker_bus1_id: The first bus_breaker_bus_id of the element
        - bus_breaker_bus2_id: The second bus_breaker_bus_id of the element

    """
    branch_indizes = branches.query("type in ['LINE', 'TWO_WINDINGS_TRANSFORMER', 'TIE_LINE']").index
    single_contingencies = [contingency for contingency in pow_contingencies if len(contingency.elements) == 1]
    single_branch_outages = {
        contingency.id: contingency.elements[0]
        for contingency in single_contingencies
        if contingency.elements[0] in branch_indizes
    }
    branches = branches.loc[single_branch_outages.values()][["bus_breaker_bus1_id", "bus_breaker_bus2_id"]]
    all_monitored_switches = switches.loc[monitored_switches]
    switches = all_monitored_switches[all_monitored_switches.open & all_monitored_switches.retained][
        ["bus_breaker_bus1_id", "bus_breaker_bus2_id"]
    ]
    element_df = pd.concat([branches, switches], axis=0)
    all_outage_ids = [
        contingency.id
        for contingency in pow_contingencies
        if len(contingency.elements) > 0 or (basecase_id is not None and contingency.id != basecase_id)
    ]
    blank_va_diff = get_blank_va_diff(all_outage_ids, single_branch_outages, switches.index.tolist())

    va_diff_with_buses = blank_va_diff.merge(
        element_df, left_on=blank_va_diff.index.get_level_values("element"), right_index=True, how="left"
    ).drop(columns="key_0")

    # A monitored switch that a contingency opens has an angle across it only in that contingency. Its two sides are
    # separate bus breaker buses only if the switch is retained, otherwise the angles stay unknown (NaN).
    opened_rows = [
        (contingency.id, element)
        for contingency in pow_contingencies
        for element in contingency.elements
        if element in all_monitored_switches.index and element not in switches.index
    ]
    if opened_rows:
        opened = pd.DataFrame(opened_rows, columns=["contingency", "element"]).drop_duplicates()
        opened = opened.join(all_monitored_switches[["bus_breaker_bus1_id", "bus_breaker_bus2_id"]], on="element").set_index(
            ["contingency", "element"]
        )
        va_diff_with_buses = pd.concat([va_diff_with_buses, opened], axis=0)
    # A switch that is not retained has no bus breaker buses of its own. The columns stay strings with None for a
    # missing bus: a float NaN among the ids would give them a mixed type that cannot be joined on.
    bus_columns = ["bus_breaker_bus1_id", "bus_breaker_bus2_id"]
    bus_ids = va_diff_with_buses[bus_columns].astype(object)
    va_diff_with_buses[bus_columns] = bus_ids.where(bus_ids.notna() & (bus_ids != ""), None)
    return va_diff_with_buses


class _BusbarSectionBuses:
    """The busbar section buses bus-breaker buses are connected to, reading every voltage level only once.

    See get_busbar_bus_breaker_buses for the mapping.
    """

    def __init__(self, net: Network) -> None:
        self._net = net
        self._bus_voltage_levels = net.get_bus_breaker_view_buses(attributes=["voltage_level_id"])["voltage_level_id"]
        topology_kinds = net.get_voltage_levels(attributes=["topology_kind"])["topology_kind"]
        self._node_breaker_levels = set(topology_kinds.index[topology_kinds == "NODE_BREAKER"])
        self._topologies: dict[str, tuple[set[str], list[str], dict[str, tuple[str, str]]]] = {}
        self._mappings: dict[tuple[str, frozenset[str]], dict[str, str]] = {}

    def by_voltage_level(self, bus_breaker_bus_ids: Collection[str]) -> dict[str, list[str]]:
        """Group the given buses by their voltage level, leaving out the ones of bus-breaker voltage levels."""
        requested = self._bus_voltage_levels.reindex(pd.Index(set(bus_breaker_bus_ids)).dropna()).dropna()
        requested = requested[requested.isin(self._node_breaker_levels)]
        return {str(level): buses.index.astype(str).tolist() for level, buses in requested.groupby(requested)}

    def _topology(self, voltage_level_id: str) -> tuple[set[str], list[str], dict[str, tuple[str, str]]]:
        """Return the busbar section buses, all buses and the closed switches (id -> its two buses) of a voltage level."""
        if voltage_level_id not in self._topologies:
            topology = self._net.get_bus_breaker_topology(voltage_level_id)
            closed = topology.switches[~topology.switches["open"]]
            self._topologies[voltage_level_id] = (
                set(topology.elements.query("type == 'BUSBAR_SECTION'")["bus_id"].astype(str)),
                topology.buses.index.astype(str).tolist(),
                dict(
                    zip(
                        closed.index.astype(str),
                        zip(closed["bus1_id"].astype(str), closed["bus2_id"].astype(str), strict=True),
                        strict=True,
                    )
                ),
            )
        return self._topologies[voltage_level_id]

    def in_voltage_level(
        self, voltage_level_id: str, bus_breaker_bus_ids: Collection[str], open_switches: Collection[str] = ()
    ) -> dict[str, str]:
        """Map the given buses of one voltage level, with *open_switches* taken as open."""
        busbar_bus_ids, bus_ids, closed_switches = self._topology(voltage_level_id)
        if not busbar_bus_ids:
            return {}
        opened = frozenset(switch for switch in open_switches if switch in closed_switches)
        key = (voltage_level_id, opened)
        if key not in self._mappings:
            graph = nx.Graph()
            graph.add_nodes_from(bus_ids)
            graph.add_edges_from(ends for switch, ends in closed_switches.items() if switch not in opened)
            _, paths = nx.multi_source_dijkstra(graph, busbar_bus_ids)
            self._mappings[key] = {bus_id: path[0] for bus_id, path in paths.items() if path[0] != bus_id}
        mapping = self._mappings[key]
        return {bus_id: mapping[bus_id] for bus_id in bus_breaker_bus_ids if bus_id in mapping}


def get_busbar_bus_breaker_buses(
    net: Network, bus_breaker_bus_ids: Sequence[str], open_switches: Collection[str] = ()
) -> dict[str, str]:
    """Map bus-breaker buses of node-breaker voltage levels to the bus of the busbar section they are connected to.

    With the contingency propagation of powsybl, the security analysis reports the voltages of node-breaker voltage
    levels at their busbar sections only. The bus of a branch end, e.g. between the line and its bay breaker, has no
    result, and powsybl isolates an outaged branch by opening its bay breakers anyway. Its voltage angle is read at the
    busbar section it is connected to instead, which is what the branch is reclosed onto.

    Each bus is mapped to the bus of the busbar section that is reached through the fewest closed switches in the
    current topology. Buses holding a busbar section, buses of bus-breaker voltage levels and buses without a reachable
    busbar section are left out.

    Parameters
    ----------
    net : Network
        The network in the topology the security analysis runs on.
    bus_breaker_bus_ids : Sequence[str]
        The bus-breaker buses to map, e.g. the ends of the outaged branches and the sides of the monitored switches.
    open_switches : Collection[str]
        Switches to take as open, e.g. the ones a contingency opens: a bus is then read at the busbar section it is
        still connected to without them.

    Returns
    -------
    dict[str, str]
        A mapping from bus-breaker bus to the bus-breaker bus of its busbar section, for the buses that are mapped.
    """
    finder = _BusbarSectionBuses(net)
    opened = set(open_switches)
    busbar_buses: dict[str, str] = {}
    for voltage_level_id, bus_ids in finder.by_voltage_level(bus_breaker_bus_ids).items():
        busbar_buses.update(finder.in_voltage_level(voltage_level_id, bus_ids, opened))
    return busbar_buses


def _busbar_section_buses_by_contingency(
    finder: _BusbarSectionBuses,
    requested: dict[str, list[str]],
    in_topology: dict[str, str],
    pow_contingencies: list[PowsyblContingency],
    switch_voltage_levels: dict[str, str],
) -> dict[tuple[str, str], str]:
    """Return (contingency, bus) -> the bus to read it at, where the switches the contingency opens change that.

    Only the buses in the voltage levels of the opened switches can map differently than in the topology as it is.
    *requested* are the buses to map by voltage level and *in_topology* their mapping without any contingency.
    """
    in_contingency: dict[tuple[str, str], str] = {}
    for contingency in pow_contingencies:
        opened: dict[str, set[str]] = {}
        for element in contingency.elements:
            if element in switch_voltage_levels:
                opened.setdefault(str(switch_voltage_levels[element]), set()).add(element)
        for voltage_level_id, opened_switches in opened.items():
            bus_ids = requested.get(voltage_level_id, [])
            without_them = finder.in_voltage_level(voltage_level_id, bus_ids, opened_switches)
            for bus_id in bus_ids:
                target = without_them.get(bus_id, bus_id)
                if target != in_topology.get(bus_id, bus_id):
                    in_contingency[(contingency.id, bus_id)] = target
    return in_contingency


def map_va_diff_to_busbar_section_buses(
    net: Network, va_diff_with_buses: pd.DataFrame, pow_contingencies: list[PowsyblContingency], switches: pd.DataFrame
) -> pd.DataFrame:
    """Read the voltage angles of node-breaker voltage levels at their busbar sections, per contingency.

    Every bus of *va_diff_with_buses* is replaced by the bus of the busbar section it is connected to, see
    get_busbar_bus_breaker_buses. A row of a contingency that opens switches is mapped with all of them open: a side
    of a monitored switch must not be read through a breaker the same contingency opens, e.g. the coupler and the bay
    breakers of a propagated busbar outage.

    Parameters
    ----------
    net : Network
        The network in the topology the security analysis runs on.
    va_diff_with_buses : pd.DataFrame
        The result of get_blank_va_diff_with_buses, indexed by contingency and element.
    pow_contingencies : list[PowsyblContingency]
        The contingencies; their switches are the ones they open.
    switches : pd.DataFrame
        The switches of the network with their voltage_level_id.

    Returns
    -------
    pd.DataFrame
        *va_diff_with_buses* with the mapped buses.
    """
    bus_columns = ["bus_breaker_bus1_id", "bus_breaker_bus2_id"]
    finder = _BusbarSectionBuses(net)
    requested = finder.by_voltage_level(va_diff_with_buses[bus_columns].stack().astype(str).tolist())
    in_topology: dict[str, str] = {}
    for voltage_level_id, bus_ids in requested.items():
        in_topology.update(finder.in_voltage_level(voltage_level_id, bus_ids))

    contingency_level = va_diff_with_buses.index.get_level_values("contingency")
    with_rows = set(contingency_level)
    in_contingency = _busbar_section_buses_by_contingency(
        finder,
        requested,
        in_topology,
        [contingency for contingency in pow_contingencies if contingency.id in with_rows],
        switches["voltage_level_id"].to_dict(),
    )

    va_diff_with_buses = va_diff_with_buses.copy()
    overrides = pd.Series(in_contingency, dtype=object)
    for column in bus_columns:
        original = va_diff_with_buses[column]
        mapped = original.replace(in_topology)
        if in_contingency:
            overridden = overrides.reindex(pd.MultiIndex.from_arrays([contingency_level, original])).to_numpy()
            mapped = mapped.where(pd.isna(overridden), overridden)
        va_diff_with_buses[column] = mapped
    return va_diff_with_buses


@pa.check_types
def get_va_diff_results(
    bus_results: pd.DataFrame, outages: list[str], va_diff_with_buses: pd.DataFrame, bus_map: pd.DataFrame, timestep: int
) -> pat.DataFrame[VADiffResultSchema]:
    """Get the voltage angle difference results for the given outages and bus results.

    Parameters
    ----------
    bus_results : pd.DataFrame
        The dataframe containing the bus results of powsybl contingency analysis.
    outages : list[str]
        The list of outages to be considered. These are the contingency ids that are outaged.
    va_diff_with_buses : pd.DataFrame
        The dataframe containing the voltage angle difference results with the bus pairs that need checking.
    bus_map: pd.DataFrame
        A mapping from busbar sections to bus breaker buses. This is used to convert the busbar sections to bus breaker buses
        in the Node Breaker model.
    timestep : int
        The timestep of the results.

    Returns
    -------
    pd.DataFrame
        The dataframe containing the voltage angle difference results for the given outages.
    """
    if len(va_diff_with_buses) == 0:
        return get_empty_dataframe_from_model(VADiffResultSchema)
    basecase_in_result = ""
    iteration_va_diff = va_diff_with_buses.loc[
        va_diff_with_buses.index.get_level_values("contingency").isin([basecase_in_result, *outages])
    ]
    iteration_va_diff["timestep"] = timestep
    # Map busbar sections where there are any. For the rest use the bus_breaker_bus_id from the results (here the bus id)
    bus_results = bus_results.reset_index().merge(
        bus_map.bus_breaker_bus_id,
        left_on="bus_id",
        right_index=True,
        how="left",
    )

    iteration_va_diff = iteration_va_diff.reset_index()
    # Map the values from the results to the buses of the switches and the outaged branches
    iteration_va_diff = iteration_va_diff.merge(
        bus_results[["contingency_id", "bus_breaker_bus_id", "v_angle"]].rename(columns={"v_angle": "v_angle_1"}),
        left_on=["contingency", "bus_breaker_bus1_id"],
        right_on=["contingency_id", "bus_breaker_bus_id"],
        how="left",
    )
    iteration_va_diff = iteration_va_diff.merge(
        bus_results[["contingency_id", "bus_breaker_bus_id", "v_angle"]].rename(columns={"v_angle": "v_angle_2"}),
        left_on=["contingency", "bus_breaker_bus2_id"],
        right_on=["contingency_id", "bus_breaker_bus_id"],
        how="left",
    )
    iteration_va_diff.drop_duplicates(inplace=True)
    iteration_va_diff.set_index(["timestep", "contingency", "element"], inplace=True)
    iteration_va_diff["va_diff"] = iteration_va_diff["v_angle_1"] - iteration_va_diff["v_angle_2"]

    iteration_va_diff = iteration_va_diff.drop(
        columns=[
            "bus_breaker_bus1_id",
            "bus_breaker_bus2_id",
            "contingency_id_x",
            "bus_breaker_bus_id_x",
            "contingency_id_y",
            "bus_breaker_bus_id_y",
            "v_angle_1",
            "v_angle_2",
        ]
    )

    # set empty columns to NaN
    iteration_va_diff["element_name"] = ""
    iteration_va_diff["contingency_name"] = ""

    return iteration_va_diff


def get_busbar_mapping(net: Network) -> pd.DataFrame:
    """Get a map between the different kind of buses in the network.

    Maps busbar sections and bus breaker buses to bus breaker buses and electrical buses.
    Maps the electrical buses to monitored buses (either bus breaker or busbar sections).

    Parameters
    ----------
    net : Network
        The Powsybl network to use for the translation. This is used to get the busbar sections and bus breaker buses.

    Returns
    -------
    pd.DataFrame
        A dataframe containing the busbar mapping from busbar sections to bus breaker buses.
    """
    busbar_sections = net.get_injections(attributes=["type", "bus_breaker_bus_id", "bus_id", "voltage_level_id"]).query(
        "type == 'BUSBAR_SECTION'"
    )
    mapping_cols = ["bus_breaker_bus_id", "bus_id", "voltage_level_id"]
    bus_breaker_buses = net.get_bus_breaker_view_buses(attributes=["voltage_level_id", "bus_id"])
    bus_breaker_buses["bus_breaker_bus_id"] = bus_breaker_buses.index
    bus_map = pd.concat([busbar_sections[mapping_cols], bus_breaker_buses[mapping_cols]], axis=0)
    return bus_map


def normalize_monitored_branches_for_powsybl(monitored_branches: Sequence[str]) -> tuple[str, ...]:
    """Normalize monitored branch ids for cache-key comparisons.

    Parameters
    ----------
    monitored_branches : Sequence[str]
        The monitored branch ids to normalize.

    Returns
    -------
    tuple[str, ...]
        The monitored branch ids sorted into a stable tuple.
    """
    return tuple(sorted(monitored_branches))


def fingerprint_current_limits_for_powsybl(current_limits: pd.DataFrame) -> str:
    """Create a stable fingerprint for a current-limit snapshot.

    Parameters
    ----------
    current_limits : pd.DataFrame
        The raw current-limit dataframe from the active network.

    Returns
    -------
    str
        A stable hash representing the current-limit contents.
    """
    normalized_limits = current_limits.reset_index()
    if len(normalized_limits.columns) > 0:
        normalized_limits = normalized_limits.sort_values(by=sorted(normalized_limits.columns), kind="mergesort")
    normalized_limits = normalized_limits.reset_index(drop=True)
    limit_hash = pd.util.hash_pandas_object(normalized_limits, index=False)
    return hashlib.sha256(limit_hash.to_numpy().tobytes()).hexdigest()


def get_current_branch_limits_for_powsybl(net: Network) -> pd.DataFrame:
    """Load the raw current operational limits from the active network.

    Parameters
    ----------
    net : Network
        The active Powsybl network.

    Returns
    -------
    pd.DataFrame
        The current operational limits filtered to current-type limits.
    """
    return net.get_operational_limits().query("type=='CURRENT'")


def resolve_branch_limits_for_powsybl(
    net: Network,
    monitored_branches: list[str],
    branch_limit_cache: Optional[PowsyblBranchLimitCacheProtocol] = None,
    chosen_limit: str = "permanent_limit",
) -> pd.DataFrame:
    """Resolve prepared branch limits, reusing a cache entry when it is still valid.

    Parameters
    ----------
    net : Network
        The active Powsybl network whose current limits are used for resolution.
    monitored_branches : list[str]
        The monitored branch ids whose prepared limits are needed.
    branch_limit_cache : Optional[PowsyblBranchLimitCacheProtocol], optional
        Optional cache for the prepared branch limits. If stale, it is ignored.
    chosen_limit : str, optional
        The limit name to select, by default "permanent_limit".

    Returns
    -------
    pd.DataFrame
        The prepared branch-limit dataframe to use for the analysis.
    """
    current_limits = get_current_branch_limits_for_powsybl(net)
    current_limit_fingerprint = fingerprint_current_limits_for_powsybl(current_limits)
    if branch_limit_cache is not None and branch_limit_cache.matches(
        monitored_branches=monitored_branches,
        chosen_limit=chosen_limit,
        current_limit_fingerprint=current_limit_fingerprint,
    ):
        return branch_limit_cache.branch_limits
    return prepare_branch_limits(
        branch_limits=current_limits,
        monitored_branches=monitored_branches,
        chosen_limit=chosen_limit,
    )


def get_monitoring_frames_powsybl(net: Network) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Get the branch and switch frames the monitored elements are translated with.

    Parameters
    ----------
    net : Network
        The Powsybl network to read the branches and switches from.

    Returns
    -------
    branches : pd.DataFrame
        The two sided branches with their type, voltage levels and bus breaker buses, indexed by id.
    all_branches : pd.DataFrame
        The two sided branches and the three winding transformers, the latter with type THREE_WINDINGS_TRANSFORMER.
    switches : pd.DataFrame
        The switches with their state, voltage level and bus breaker buses, indexed by id.
    """
    branches = net.get_branches(
        attributes=["type", "voltage_level1_id", "voltage_level2_id", "bus_breaker_bus1_id", "bus_breaker_bus2_id"]
    )
    trafo3ws = net.get_3_windings_transformers(
        attributes=[
            "voltage_level1_id",
            "voltage_level2_id",
            "voltage_level3_id",
            "bus_breaker_bus1_id",
            "bus_breaker_bus2_id",
            "bus_breaker_bus3_id",
        ]
    ).assign(type="THREE_WINDINGS_TRANSFORMER")
    all_branches = pd.concat([branches, trafo3ws], axis=0)
    switches = net.get_switches(
        attributes=["open", "retained", "voltage_level_id", "bus_breaker_bus1_id", "bus_breaker_bus2_id"]
    )
    return branches, all_branches, switches


def translate_nminus1_components_for_powsybl(
    nminus1_definition: Nminus1Definition, net: Network
) -> PowsyblNMinus1Definition:
    """Translate contingencies, monitored elements, and network-derived metadata for Powsybl.

    Parameters
    ----------
    nminus1_definition : Nminus1Definition
        The N-1 definition to translate.
    net : Network
        The Powsybl network to use for the translation. This is used to get the busbarsections, buses, branches and switches.

    Returns
    -------
    PowsyblNMinus1Definition
        The translated N-1 definition with all non-limit components prepared.
    """
    validate_powsybl_id_type(nminus1_definition)

    busmap = get_busbar_mapping(net)
    voltage_levels = net.get_voltage_levels(attributes=["nominal_v", "high_voltage_limit", "low_voltage_limit"])
    voltage_levels["high_voltage_limit"] = voltage_levels["high_voltage_limit"].fillna(voltage_levels["nominal_v"] * 1.2)
    voltage_levels["low_voltage_limit"] = voltage_levels["low_voltage_limit"].fillna(voltage_levels["nominal_v"] * 0.8)

    branches, all_branches, switches = get_monitoring_frames_powsybl(net)
    identifiables = net.get_identifiables(attributes=[]).index
    pow_contingencies, missing_contingencies = translate_contingency_to_powsybl(
        nminus1_definition.contingencies, identifiables
    )
    contingency_name_map = {contingency.id: contingency.name or "" for contingency in nminus1_definition.contingencies}
    (monitored_elements, element_name_map, missing_elements) = translate_monitored_elements_to_powsybl(
        nminus1_definition, all_branches, busmap, switches
    )

    base_case = nminus1_definition.base_case
    va_diff_with_buses = get_blank_va_diff_with_buses(
        branches,
        switches,
        pow_contingencies,
        monitored_elements["switches"],
        basecase_id=base_case.id if base_case is not None else None,
    )
    va_diff_with_buses = map_va_diff_to_busbar_section_buses(net, va_diff_with_buses, pow_contingencies, switches)
    return PowsyblNMinus1Definition(
        basecase_id=base_case.id if base_case is not None else None,
        contingencies=pow_contingencies,
        blank_va_diff=va_diff_with_buses,
        monitored_elements=monitored_elements,
        branch_limits=pd.DataFrame(),
        bus_map=busmap,
        element_name_mapping=element_name_map,
        contingency_name_mapping=contingency_name_map,
        voltage_levels=voltage_levels,
        missing_elements=missing_elements,
        missing_contingencies=missing_contingencies,
    )


def _translate_options(options: PowsyblAnalysisOptions, translated_nminus1: PowsyblNMinus1Definition, net: Network) -> dict:
    """Return the fields of the translated definition the options set."""
    contingency_ids = {contingency.id for contingency in translated_nminus1.contingencies}

    def of_known_contingencies(settings: dict[str, list[str]], option: str) -> dict[str, list[str]]:
        unknown = sorted(set(settings) - contingency_ids)
        if unknown:
            # A typo would otherwise silently run the contingency with the defaults
            logger.warning("powsybl_option_for_unknown_contingency", option=option, contingency_ids=unknown)
        return {
            contingency_id: list(dict.fromkeys(values))
            for contingency_id, values in settings.items()
            if contingency_id in contingency_ids
        }

    slack_by_contingency = of_known_contingencies(options.slack_by_contingency, "slack_by_contingency")
    by_contingency = of_known_contingencies(options.bus_voltage_levels_by_contingency, "bus_voltage_levels_by_contingency")
    updates: dict = {
        "fill_no_impact_contingencies": options.fill_no_impact_contingencies,
        "slack_by_contingency": slack_by_contingency,
        "bus_voltage_levels_by_contingency": by_contingency,
    }
    if options.bus_voltage_levels is not None:
        monitored = translated_nminus1.monitored_elements
        reported = {*options.bus_voltage_levels, *(level for levels in by_contingency.values() for level in levels)}
        unreported = _buses_outside_voltage_levels(net, monitored["buses"], reported)
        if unreported:
            # They are monitored but nothing reports them: their result rows would silently be missing
            logger.warning("powsybl_monitored_bus_without_bus_voltage_level", bus_ids=unreported)
        updates["monitored_elements"] = {**monitored, "voltage_levels": sorted(set(options.bus_voltage_levels))}
    return updates


def _buses_outside_voltage_levels(net: Network, bus_ids: list[str], voltage_levels: set[str]) -> list[str]:
    """Return the busbar sections and bus breaker buses of *bus_ids* that are in none of *voltage_levels*."""
    level_of = pd.concat(
        [
            net.get_busbar_sections(attributes=["voltage_level_id"]),
            net.get_bus_breaker_view_buses(attributes=["voltage_level_id"]),
        ]
    )["voltage_level_id"]
    level_of = level_of[~level_of.index.duplicated()].reindex(bus_ids)
    return sorted(level_of.index[~level_of.isin(list(voltage_levels))])


def translate_nminus1_for_powsybl(
    nminus1_definition: Nminus1Definition,
    net: Network,
    branch_limit_cache: Optional[PowsyblBranchLimitCacheProtocol] = None,
    options: Optional[PowsyblAnalysisOptions] = None,
) -> PowsyblNMinus1Definition:
    """Translate the N-1 definition to a format that can be used in Powsybl.

    Parameters
    ----------
    nminus1_definition : Nminus1Definition
        The generic N-1 definition to translate.
    net : Network
        The active Powsybl network whose state is used to resolve monitored elements and limits.
    branch_limit_cache : Optional[PowsyblBranchLimitCacheProtocol], optional
        Optional cache for the prepared branch limits. If stale, it is ignored.
    options : Optional[PowsyblAnalysisOptions], optional
        What to report and solve beyond the N-1 definition. Settings for a contingency the definition does not have
        are left out with a warning.

    Returns
    -------
    PowsyblNMinus1Definition
        The translated N-1 definition including prepared branch limits.
    """
    if nminus1_definition.spps_rules:
        # The Powsybl contingency analysis has no SPPS support and never reads the rules.
        logger.warning("powsybl_spps_rules_ignored", n_spps_rules=len(nminus1_definition.spps_rules))
    translated_nminus1 = translate_nminus1_components_for_powsybl(nminus1_definition, net)
    monitored = translated_nminus1.monitored_elements
    translated_branch_limits = resolve_branch_limits_for_powsybl(
        net=net,
        monitored_branches=[*monitored["branches"], *monitored["trafo3w"]],
        branch_limit_cache=branch_limit_cache,
    )
    updates: dict = {"branch_limits": translated_branch_limits}
    if options is not None:
        updates.update(_translate_options(options, translated_nminus1, net))
    return PowsyblNMinus1Definition.model_validate(translated_nminus1.model_copy(update=updates))


@pa.check_types
def get_regulating_element_results(
    monitored_buses: list[str], timestep: int, basecase_name: str | None = None
) -> pat.DataFrame[RegulatingElementResultSchema]:
    """Get the regulating element results for the given outages and timestep.

    TODO: This is a fake implementation, we need to get the real results from the powsybl security analysis

    Parameters
    ----------
    monitored_buses : list[str]
        The list of monitored buses to get the regulating element results for
    timestep : int
        The timestep to get the regulating element results for
    basecase_name : str | None, optional
        The name of the basecase contingency, if it is included in the run. Otherwise None, by default None

    Returns
    -------
    pat.DataFrame[RegulatingElementResultSchema]
        The regulating element results for the given outages and timestep
    """
    regulating_elements = get_empty_dataframe_from_model(RegulatingElementResultSchema)
    if not basecase_name or not monitored_buses:
        return regulating_elements

    fake_rows = [
        {
            "timestep": timestep,
            "contingency": basecase_name,
            "element": monitored_buses[0],
            "value": -9999.0,
            "regulating_element_type": RegulatingElementType.GENERATOR_Q.value,
            "element_name": "",
            "contingency_name": "",
        }
    ]
    if len(monitored_buses) > 1:
        fake_rows.append(
            {
                "timestep": timestep,
                "contingency": basecase_name,
                "element": monitored_buses[1],
                "value": 9999.0,
                "regulating_element_type": RegulatingElementType.SLACK_P.value,
                "element_name": "",
                "contingency_name": "",
            }
        )

    fake_regulating_elements = pd.DataFrame(fake_rows).set_index(["timestep", "contingency", "element"])
    return pd.concat([regulating_elements, fake_regulating_elements], axis=0)


@pa.check_types
def get_node_results(
    bus_results: pd.DataFrame,
    monitored_buses: list[str],
    bus_map: pd.DataFrame,
    voltage_levels: pd.DataFrame,
    failed_outages: list[str],
    timestep: int,
    method: Literal["ac", "dc"],
) -> pat.DataFrame[NodeResultSchema]:
    """Get the node results for the given outages and timestep.

    TODO: This is currently faking the sum of p and q at the node

    Parameters
    ----------
    bus_results : pd.DataFrame
        The bus results from the powsybl security analysis
    monitored_buses : list[str]
        The list of monitored buses to get the node results for
    bus_map: pd.DataFrame,
        A mapping from busbar sections or bus_breaker_buses to the electrical buses.
        This is used to map the buses from bus_results to electrical buses and back to the monitored buses.
    voltage_levels: pd.DataFrame,
        The voltage levels of the buses. This is used to determine
        voltage limits and nominal v in DC.
    failed_outages : list[str]
        The list of failed outages to get nan-node results for
    timestep : int
        The timestep to get the node results for
    method : Literal["ac", "dc"]
        The method to use for the node results. Either "ac" or "dc"

    Returns
    -------
    pat.DataFrame[NodeResultSchema]
        The node results for the given outages and timestep
    """
    if bus_results.empty:
        return get_failed_node_results(timestep, failed_outages, monitored_buses)
    # Translate bus_ids that could be busbar sections or bus_breaker_buses to the monitored buses
    # Should work for both busbar and bus_breaker models
    node_results = deepcopy(bus_results)
    node_results["bus_breaker_bus_id"] = node_results.index.get_level_values("bus_id").map(bus_map.bus_breaker_bus_id)
    node_results = node_results.dropna(subset=["bus_breaker_bus_id"])
    monitored_bus_map = bus_map.loc[monitored_buses]
    bus_to_element_map = pd.DataFrame(
        data={"element": monitored_bus_map.index.values}, index=monitored_bus_map.bus_breaker_bus_id.values
    )
    node_results = node_results.merge(bus_to_element_map, right_index=True, left_on="bus_breaker_bus_id")

    # Merge the actual voltage level in kV
    voltage_columns = voltage_levels.columns.to_list()
    node_results[voltage_columns] = voltage_levels.loc[node_results.index.get_level_values("voltage_level_id")].values
    node_results.index = pd.MultiIndex.from_arrays(
        [
            np.ones(len(node_results), dtype=int) * timestep,
            node_results.index.get_level_values("contingency_id").values,
            node_results.element.values,
        ],
        names=["timestep", "contingency", "element"],
    )
    node_results.drop(columns=["element"], inplace=True)
    node_results.rename(columns={"v_mag": "vm", "v_angle": "va"}, inplace=True)

    # Calculate the values
    # Basecase id is empty string, because the basecase is not a contingency in powsybl
    # The variable is used in the query below
    basecase_contingency_id = ""  # noqa: F841

    if method == "dc":
        has_va = node_results["va"].notna().values
        node_results.loc[has_va, "vm"] = node_results.loc[has_va, "nominal_v"]
    basecase_vm = (
        node_results.reset_index()[["timestep", "contingency", "element", "vm"]]
        .query("contingency == @basecase_contingency_id")
        .drop_duplicates(subset=["timestep", "element"])
        .rename(columns={"vm": "vm_basecase"})[["timestep", "element", "vm_basecase"]]
    )
    node_results = (
        node_results.reset_index()
        .merge(basecase_vm, on=["timestep", "element"], how="left")
        .set_index(["timestep", "contingency", "element"])
    )
    vm_deviation = node_results["vm"].values - node_results["nominal_v"].values
    deviation_to_max = vm_deviation / (node_results["high_voltage_limit"].values - node_results["nominal_v"].values)
    deviation_to_min = vm_deviation / (node_results["nominal_v"].values - node_results["low_voltage_limit"].values)
    higher_voltage = vm_deviation > 0
    node_results.loc[higher_voltage, "vm_loading"] = deviation_to_max[higher_voltage]
    node_results.loc[~higher_voltage, "vm_loading"] = deviation_to_min[~higher_voltage]
    node_results["vm_basecase_deviation"] = (
        (node_results["vm"] - node_results["vm_basecase"]).abs() / node_results["vm_basecase"].replace(0, np.nan).abs()
    ) * 100.0
    # TODO Add sum of p and q at the node
    failed_node_results = get_failed_node_results(timestep, failed_outages, monitored_buses)

    all_node_results = pd.concat([node_results, failed_node_results], axis=0)[
        ["vm", "va", "vm_loading", "vm_basecase_deviation"]
    ]

    # set empty dataframe columns to NaN
    all_node_results["p"] = np.nan
    all_node_results["q"] = np.nan
    all_node_results["element_name"] = ""
    all_node_results["contingency_name"] = ""

    return all_node_results


@pa.check_types
def get_branch_results(
    branch_results: pd.DataFrame,
    three_winding_results: pd.DataFrame,
    monitored_branches: list[str],
    monitored_trafo3w: list[str],
    failed_outages: list[str],
    timestep: int,
    branch_limits: pd.DataFrame,
) -> pat.DataFrame[BranchResultSchema]:
    """Get the branch results for the given outages and timestep.

    Parameters
    ----------
    branch_results : pd.DataFrame
        The branch results from the powsybl security analysis
    three_winding_results : pd.DataFrame
        The three winding transformer results from the powsybl security analysis
    monitored_branches : list[str]
        The list of monitored branches with 2 sides to get the branch results for
    monitored_trafo3w : list[str]
        The list of monitored three winding transformers to get the branch results for
    failed_outages : list[str]
        The list of failed outages to get nan-branch results for
    timestep : int
        The timestep to get the branch results for
    branch_limits : pd.DataFrame
        The branch limits from the powsybl network

    Returns
    -------
    pat.DataFrame[BranchResultSchema]
        The branch results for the given outages and timestep
    """
    # Align all indizes
    branch_results = branch_results.droplevel("operator_strategy_id")
    branch_results.index.rename({"contingency_id": "contingency", "branch_id": "element"}, inplace=True)
    three_winding_results.index.rename({"contingency_id": "contingency", "transformer_id": "element"}, inplace=True)

    side_one_results = (
        pd.concat([branch_results[["p1", "q1", "i1"]], three_winding_results[["p1", "q1", "i1"]]], axis=0)
        .assign(side=BranchSide.ONE.value)
        .rename(columns={"p1": "p", "q1": "q", "i1": "i"})
    )
    side_two_results = (
        pd.concat([branch_results[["p2", "q2", "i2"]], three_winding_results[["p2", "q2", "i2"]]], axis=0)
        .assign(side=BranchSide.TWO.value)
        .rename(columns={"p2": "p", "q2": "q", "i2": "i"})
    )
    side_three_results = (
        three_winding_results[["p3", "q3", "i3"]]
        .assign(side=BranchSide.THREE.value)
        .rename(columns={"p3": "p", "q3": "q", "i3": "i"})
    )
    # Combine and Add timestep column
    converted_branch_results = pd.concat([side_one_results, side_two_results, side_three_results], axis=0).assign(
        timestep=timestep
    )
    converted_branch_results = converted_branch_results.set_index(["side", "timestep"], append=True)
    converted_branch_results = converted_branch_results.reorder_levels(["timestep", "contingency", "element", "side"])

    # Add missing MultiIndex levels
    # divide current flow by current limits, but only keep the rows, that were there before
    indexer = pd.MultiIndex.from_arrays(
        [converted_branch_results.index.get_level_values("element"), converted_branch_results.index.get_level_values("side")]
    )
    converted_branch_results["loading"] = converted_branch_results["i"].values / branch_limits.reindex(indexer).value.values

    # Add results for non convergent contingencies
    failed_branch_results = get_failed_branch_results(timestep, failed_outages, monitored_branches, monitored_trafo3w)

    converted_branch_results = pd.concat([converted_branch_results, failed_branch_results], axis=0)
    converted_branch_results["element_name"] = converted_branch_results["element_name"].fillna("")
    converted_branch_results["contingency_name"] = converted_branch_results["contingency_name"].fillna("")
    return converted_branch_results


@pa.check_types
def get_convergence_result_df(
    post_contingency_results: dict[str, PostContingencyResult],
    pre_contingency_result: PreContingencyResult,
    outages: list[str],
    timestep: int,
    basecase_name: Optional[str] = None,
) -> tuple[pat.DataFrame[ConvergedSchema], list[str]]:
    """Get the convergence dataframe for the given outages and timestep.

    Parameters
    ----------
    post_contingency_results: dict[str, PostContingencyResult],
        The post contingency results from the powsybl security analysis.
        Maps contingency id to PostContingencyResult.
    pre_contingency_result : PreContingencyResult
        The pre contingency result from the powsybl security analysis. Holds the Basecase.
    outages : list[str]
        The list of outages to get the convergence results for
    timestep : int
        The timestep to get the convergence results for
    basecase_name : Optional[str], optional
        The name of the basecase contingency, if it is included in the run. Otherwise None, by default None

    Returns
    -------
    pat.DataFrame[ConvergedSchema]
        The convergence dataframe for the given outages and timestep
    list[str]
        The list of failed outages
    """
    converge_converted_df = pd.DataFrame(index=outages)
    converge_converted_df.index.name = "contingency"
    converge_converted_df["timestep"] = timestep
    converge_converted_df.set_index(["timestep"], inplace=True, append=True)
    converge_converted_df = converge_converted_df.reorder_levels(["timestep", "contingency"], axis=0)
    # Powsybl returns no result for a contingency it did not calculate. If the base case failed, it calculates none,
    # so those contingencies inherit its failure instead of counting as harmlessly skipped.
    pre_contingency_status = convert_powsybl_status(pre_contingency_result.status)
    missing_status = (
        pre_contingency_status
        if pre_contingency_status in ConvergenceStatus.failed_values()
        else ConvergenceStatus.NO_CALCULATION.value
    )
    converge_converted_df["status"] = pd.Series(
        [
            convert_powsybl_status(post_contingency_results[contingency].status)
            if contingency in post_contingency_results
            else missing_status
            for contingency in outages
        ],
        index=converge_converted_df.index,
        dtype=object,
    )
    failed_outages = [
        outage
        for outage, success in zip(outages, converge_converted_df.status.values == "CONVERGED", strict=True)
        if not success
    ]

    if basecase_name is not None:
        # Add the basecase to the convergence dataframe
        converge_converted_df.loc[(timestep, basecase_name), "status"] = pre_contingency_status

    converge_converted_df["iteration_count"] = np.nan
    converge_converted_df["warnings"] = ""
    converge_converted_df["contingency_name"] = ""

    return converge_converted_df, failed_outages


def update_basename(
    result_df: LoadflowResultTable,
    basecase_name: Optional[str] = None,
) -> LoadflowResultTable:
    """Update the basecase name in the results dataframes.

    This function updates the contingency index level of the results dataframes to
    reflect the basecase name. If the basecase is not included in the run, it will
    remove it from the results. Powsybl includes the basecase as an empty string by default.

    The Dataframes are expected to have a multi-index with a "contingency" level.
    The Dataframes are updated inplace.

    Parameters
    ----------
    result_df: LOADFLOW_RESULT_TABLE
        The dataframe containing the branch / node / VADiff results
    basecase_name: Optional[str], optional
        The name of the basecase contingency, if it is included in the run. Otherwise None, by default None

    Returns
    -------
    LOADFLOW_RESULT_TABLE
        The updated dataframes with the basecase name set or removed.
    """
    contingency_index_level = result_df.index.names.index("contingency")
    if basecase_name is not None:
        result_df.index = result_df.index.set_levels(
            result_df.index.levels[contingency_index_level].map(lambda x: basecase_name if x == "" else x),
            level=contingency_index_level,
        )
        return result_df
    result_df.drop("", level=contingency_index_level, axis=0, inplace=True, errors="ignore")
    return result_df


def add_name_column(
    result_df: LoadflowResultTable,
    name_map: dict[str, str],
    index_level: str = "element",
) -> LoadflowResultTable:
    """Translate the element ids in the results dataframes to the original names.

    This function translates the element names in the results dataframes to the original names
    from the Powsybl network. This is useful for debugging and for displaying the results.

    Parameters
    ----------
    result_df: LoadflowResultTable
        The dataframe containing the node / branch / VADiff results
    name_map: dict[str | str]
        A mapping from the element ids to the original names. This is used to translate the element names in the results.
    index_level: str, optional
        The index level storing the ids that should be mapped to the names. by default "element" for the monitored elements.

    Returns
    -------
    LoadflowResultTable
        The updated dataframe with the ids translated to the original names.
    """
    result_df[f"{index_level}_name"] = result_df.index.get_level_values(index_level).map(name_map).fillna("")
    return result_df


def get_full_nminus1_definition_powsybl(net: pypowsybl.network.Network) -> Nminus1Definition:
    """Get the full N-1 definition from a Powsybl network.

    This function retrieves the N-1 definition from a Powsybl network, including:
        Monitored Elements
            all lines, tie lines, trafos, buses and switches
        Contingencies
            all lines, tie lines, trafos, generators and loads
            Basecase contingency with name "BASECASE"

    Parameters
    ----------
    net : pypowsybl.network.Network
        The Powsybl network to retrieve the N-1 definition from.

    Returns
    -------
    Nminus1Definition
        The complete N-1 definition for the given Powsybl network.
    """
    lines = [
        MonitoredElement(id=id, name=getattr(row, "name", ""), type="LINE", kind="branch")
        for id, row in net.get_lines(attributes=["name"]).iterrows()
    ]
    tie_lines = [
        MonitoredElement(id=id, name=getattr(row, "name", ""), type="TIE_LINE", kind="branch")
        for id, row in net.get_tie_lines(attributes=["name"]).iterrows()
    ]
    trafo2w = [
        MonitoredElement(id=id, name=getattr(row, "name", ""), type="TWO_WINDINGS_TRANSFORMER", kind="branch")
        for id, row in net.get_2_windings_transformers(attributes=["name"]).iterrows()
    ]
    trafos3w = [
        MonitoredElement(id=id, name=getattr(row, "name", ""), type="THREE_WINDINGS_TRANSFORMER", kind="branch")
        for id, row in net.get_3_windings_transformers(attributes=["name"]).iterrows()
    ]

    branch_elements = [*lines, *tie_lines, *trafo2w, *trafos3w]

    switches = [
        MonitoredElement(id=id, name=getattr(row, "name", ""), type="SWITCH", kind="switch")
        for id, row in net.get_switches(attributes=["name"]).iterrows()
    ]
    buses = net.get_busbar_sections(attributes=[])
    if buses.empty:
        buses = net.get_bus_breaker_view_buses(attributes=[])
    buses = [MonitoredElement(id=id, name=getattr(row, "name", ""), type="BUS", kind="bus") for id, row in buses.iterrows()]
    monitored_elements = [*branch_elements, *switches, *buses]

    generators = [
        GridElement(id=id, name=getattr(row, "name", ""), type="GENERATOR", kind="injection")
        for id, row in net.get_generators(attributes=["name"]).iterrows()
    ]
    loads = [
        GridElement(id=id, name=getattr(row, "name", ""), type="LOAD", kind="injection")
        for id, row in net.get_loads(attributes=["name"]).iterrows()
    ]
    outaged_elements = [*branch_elements, *generators, *loads]

    basecase_contingency = [Contingency(id="BASECASE", name="BASECASE", elements=[])]
    single_contingencies = [
        Contingency(id=element.id, name=element.name or "", elements=[element]) for element in outaged_elements
    ]

    nminus1_definition = Nminus1Definition(
        contingencies=[*basecase_contingency, *single_contingencies],
        monitored_elements=monitored_elements,
        id_type="powsybl",
    )
    return nminus1_definition


# TODO move to network graph logic -> move Network graph logic to gird helpers
def get_busbar_propagation_map(net: pypowsybl.network.Network, voltage_level_id: str) -> dict[str, list[str]]:
    """Get a map of busbar sections to the busbar sections they can reach through closed DISCONNECTOR, but stops at BREAKER.

    Parameters
    ----------
    net: pypowsybl.network.Network
        Powsybl network object representing the electrical network.
    voltage_level_id: str
        voltage level id for which to compute the busbar propagation map. The voltage level must exist in the network.

    Returns
    -------
    busbar_propagation_map: dict[str, list[str]]
        A dictionary mapping each busbar section to a list of busbar sections it can reach through
        key: busbar section id
        value: list of busbar section ids that can be reached through closed DISCONNECTOR, but stops at BREAKER.

    """
    node_breaker_topo = net.get_node_breaker_topology(voltage_level_id)
    graph = node_breaker_topo.create_graph()
    nodes = node_breaker_topo.nodes
    switches = node_breaker_topo.switches
    # add weighted edges to the graph based on the switches
    # Vectorized edge weights + single bulk insertion (faster than iterrows + add_edge)
    is_blocking = (switches["open"] | switches["kind"].eq("BREAKER")).astype(float).to_numpy()
    graph.add_weighted_edges_from(
        zip(
            switches["node1"].to_numpy(),
            switches["node2"].to_numpy(),
            is_blocking,
            strict=True,
        ),
        weight="weight",
    )
    busbar_section_nodes = nodes[nodes["connectable_type"] == "BUSBAR_SECTION"]
    if busbar_section_nodes.empty:
        return {}

    node_to_busbar_id = busbar_section_nodes["connectable_id"].astype(str).to_dict()
    busbar_node_ids = set(busbar_section_nodes.index.to_list())
    # get weighted shortest path between two busbar sections,
    # with cutoff at 1 (i.e. only consider closed switches, and disconnectors)

    busbar_propagation_map: dict[str, list[str]] = {}
    for busbar_node_id, busbar_row in busbar_section_nodes.iterrows():
        busbar_section_id = str(busbar_row["connectable_id"])
        if busbar_node_id not in graph:
            busbar_propagation_map[busbar_section_id] = []
            continue
        shortest_path = nx.single_source_dijkstra_path(graph, source=busbar_node_id, weight="weight", cutoff=0.5)
        # remove shortest paths that do not connect two busbar sections
        propagated_busbar_ids = []
        for target_node_id, path in shortest_path.items():
            if target_node_id == busbar_node_id or target_node_id not in busbar_node_ids:
                continue
            if sum(1 for path_node_id in path if path_node_id in busbar_node_ids) != 2:
                continue
            propagated_busbar_ids.append(node_to_busbar_id[target_node_id])
        busbar_propagation_map[busbar_section_id] = sorted(propagated_busbar_ids)
    return busbar_propagation_map
