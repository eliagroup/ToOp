# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""The N-1 definition holds monitored and outaged elements for a grid.

This information is not present in the grid models and hence needs to be stored separately to run an N-1 computation. The
order of the outages should be the same as in the jax code, where it's hardcoded to the following:
- branch outages
- multi outage
- non-relevant injection outages
- relevant injection outages
"""

from enum import Enum
from pathlib import Path

from beartype.typing import Literal, Optional, Sequence, TypeAlias, Union
from fsspec import AbstractFileSystem
from fsspec.implementations.local import LocalFileSystem
from pydantic import BaseModel, model_validator
from toop_engine_interfaces.asset_topology.asset_topology import MasterBusGroup
from toop_engine_interfaces.asset_topology.runtime_topology import RuntimeBusGroup
from toop_engine_interfaces.filesystem_helper import load_pydantic_model_fs, save_pydantic_model_fs
from toop_engine_interfaces.spps_parameters import (
    SppsConditionCheckType,
    SppsConditionLogic,
    SppsConditionMode,
    SppsConditionSide,
    SppsConditionType,
    SppsMeasureType,
)

# The type of the ids used in the N-1 definition. This changes how the elements are identified in the grid.
# - unique_pandapower:
#     The ids are unique across all elements in the pandapower net by
#     using the pandapower index and table separated by %%. e.g. "0%%line".
#     Only supported for pandapower grids.
# - powsybl:
#     The ids are the global string ids used in powsybl. These are unique across all elements in the powsybl net.
#     Only supported for powsybl grids.
# - cgmes:
#     The GUIDs used in cgmes. Currently only supported for powsybl grids.
#     TODO: Support pandapower grids with cgmes ids.
# - ucte:
#     The UCTE ids of the elements. Currently only supported for powsybl grids.
POWSYBL_SUPPORTED_ID_TYPES = Literal["powsybl", "cgmes", "ucte"]

PANDAPOWER_SUPPORTED_ID_TYPES = Literal["unique_pandapower", "cgmes"]
ELEMENT_ID_TYPES = Literal[PANDAPOWER_SUPPORTED_ID_TYPES, POWSYBL_SUPPORTED_ID_TYPES]

# The Powsybl element types of grid elements in an N-1 definition. BUS refers to voltage levels.
GridElementType: TypeAlias = Literal[
    "BUS",
    "BUSBAR_SECTION",
    "LINE",
    "HVDC_LINE",
    "SWITCH",
    "TWO_WINDINGS_TRANSFORMER",
    "THREE_WINDINGS_TRANSFORMER",
    "GENERATOR",
    "LOAD",
    "SHUNT_COMPENSATOR",
    "BOUNDARY_LINE",
    "TIE_LINE",
]


class GridElement(BaseModel):
    """A grid element is identified by its id(powsybl) or its id and type (pandapower)"""

    id: str
    """The id of the element. For powsybl grids this is the global string id, for pandapower this is the integer index into
    the dataframe
    """

    name: str = ""
    """The name of the element. This is optional, but can be used to provide a more human-readable name for the element."""

    type: Optional[str]
    """For pandapower, we need to further specify a type which corresponds to the table pandapower stores the information in.
    Valid tables are 'line', 'trafo', 'ext_grid', 'gen', 'load', 'shunt', ...
    For powsybl, this is not strictly needed to identify the element however it makes it easier. In that case, type will be
    something like TIE_LINE, LINE, TWO_WINDING_TRANSFORMER, GENERATOR, etc."""

    kind: Literal["branch", "bus", "injection", "switch"]
    """The kind of the element. Usually these are handled differently in the grid modelling software, so it
    can make assembling an N-1 analysis easier if it is known if the element is a branch, bus or injection.
    This could be inferred from the type, however for conveniece it is stored separately.

    For the bus type there is some potential confusion in powsybl. In pandapower, this always refers to the net.bus df.
    In powsybl in a bus/branch model, there are no busbar sections in powsybl, i.e. net.get_node_breaker_topology does not
    deliver busbar sections. Meaning, the "bus" type refers to the net.get_bus_breaker_topology buses if it's a bus/breaker
    topology bus. If it's a node/breaker topology, then "bus" refers to the busbar section.
    """


class SwitchMonitoringScope(str, Enum):
    """A single monitoring aspect for a switch element.

    Set ``monitoring_scope`` on a :class:`MonitoredElement` with ``kind="switch"`` to
    restrict monitoring to one aspect. ``None`` (the default) activates all three.

    - ``FLOW``: active power (p), reactive power (q), and current (i) through the switch.
    - ``ANGLE``: voltage-angle difference (va) and voltage magnitude (vm) across the open
      switch; used to assess reclosing conditions.
    - ``PROTECTION``: the switch carries a protection relay and participates in cascade-tripping.
    """

    FLOW = "flow"
    ANGLE = "angle"
    PROTECTION = "protection"


class LoadingConstraint(Enum):
    """How the optimization may treat the loading of an element of the N-1 definition.

    The importer derives the artificial limit of a branch from its loading constraint, and the DC solver monitors only
    branches whose constraint is in MONITORED_CONSTRAINTS.

    - ``RELIEVE``: the element is healed when it exceeds its limit.
    - ``HOLD``: the element is not healed, but its loading must not rise.
    - ``RELIEVE_HOLD``: the element is healed down to its physical limit when it exceeds it;
    otherwise it is behaves like ``HOLD``
    - ``CAP``: the element is not healed. Below its limit its loading may rise up to the limit, above it must not rise.
    - ``UNCONSTRAINED``: the element appears in the AC loadflow results, but the DC solver does not monitor it and
      the optimization neither heals nor limits it.
    """

    RELIEVE = "relieve"
    HOLD = "hold"
    RELIEVE_HOLD = "relieve_hold"
    CAP = "cap"
    UNCONSTRAINED = "unconstrained"


# The loading constraints of elements that are healed when they exceed their limit.
RELIEVE_CONSTRAINTS = frozenset({LoadingConstraint.RELIEVE, LoadingConstraint.RELIEVE_HOLD})

# The loading constraints of elements that must not be made worse.
HOLD_CONSTRAINTS = frozenset({LoadingConstraint.HOLD, LoadingConstraint.RELIEVE_HOLD})

# The loading constraints of branches the DC solver monitors, i.e. reports in its loadflow results.
MONITORED_CONSTRAINTS = frozenset(
    {
        LoadingConstraint.RELIEVE,
        LoadingConstraint.HOLD,
        LoadingConstraint.RELIEVE_HOLD,
        LoadingConstraint.CAP,
    }
)

# The loading constraint of an element by its entries in the relieve and the hold mask, in that order. The masks
# cannot express CAP.
CONSTRAINT_BY_MASKS = {
    (True, False): LoadingConstraint.RELIEVE,
    (False, True): LoadingConstraint.HOLD,
    (True, True): LoadingConstraint.RELIEVE_HOLD,
    (False, False): LoadingConstraint.UNCONSTRAINED,
}


class MonitoredElement(GridElement):
    """A grid element that is observed during N-1 computation.

    Extends :class:`GridElement` with a ``loading_constraint`` and an optional ``monitoring_scope`` that restricts
    which aspects are computed for switch elements.

    For ``kind="switch"``, ``None`` activates all three aspects (flow, angle, protection).
    Passing a ``frozenset`` restricts monitoring to those aspects only.
    For other kinds this field must remain ``None``.
    """

    loading_constraint: LoadingConstraint = LoadingConstraint.RELIEVE
    """Whether the element is healed when it exceeds its limit, must not be made worse, both or neither."""

    displayed: bool = True
    """Whether a grid element should be displayed in a user interface.
    A element may be monitored due to the boundary value conditions of a optimization,
    but might not be of interest for a user."""

    weight: float = 1.0
    """The weight of the element in the optimization."""

    monitoring_scope: Optional[frozenset[SwitchMonitoringScope]] = None
    """Which aspects of this switch to monitor. ``None`` enables all defaults.

    For ``kind="switch"``:
    - ``None`` → monitor flow, angle, and protection (the extractor stores
      ``frozenset(SwitchMonitoringScope)`` in the DataFrame column).
    - A ``frozenset`` of :class:`SwitchMonitoringScope` values → monitor only those aspects.
    For other kinds this field must be ``None``.
    """

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_flags(cls, data: object) -> object:
        """Reject the boolean flags that loading_constraint replaced, which would otherwise be ignored silently.

        Parameters
        ----------
        data : object
            The raw input of the model.

        Returns
        -------
        object
            The unchanged input.

        Raises
        ------
        ValueError
            If the input holds an ``optimized`` or ``non_worsening`` flag.
        """
        if isinstance(data, dict) and not {"optimized", "non_worsening"}.isdisjoint(data):
            raise ValueError(
                "The flags optimized and non_worsening were replaced by loading_constraint, see LoadingConstraint."
            )
        return data


class Contingency(BaseModel):
    """A single N-1 case"""

    elements: list[GridElement]
    """The grid elements that are to be outaged under this contingency. Usually, this will be exactly one element
    however exceptional contingencies and multi-outages might include more than one element."""

    id: str
    """The id of the contingency. This is used to identify the contingency in the results. It should be unique
    across all contingencies in the N-1 definition."""

    name: str = ""
    """The name of the contingency. This is optional, but can be used to provide a more human-readable name.
    This will show up in the Loadflowresult-tables as column contingency_name."""

    def is_multi_outage(self) -> bool:
        """Check if the contingency is a multi-outage.

        A multi-outage is defined as a contingency that has more than one element in it.
        """
        return len(self.elements) > 1

    def is_basecase(self) -> bool:
        """Check if the contingency is the N-0 base case.

        A base case is defined as a contingency that has no elements in it.
        """
        return len(self.elements) == 0

    def is_single_outage(self) -> bool:
        """Check if the contingency is a normal single-element outage.

        A single outage is defined as a contingency that has exactly one element in it.
        """
        return len(self.elements) == 1


class Condition(BaseModel):
    """Represents a single condition in a rule."""

    condition_type: SppsConditionType
    """Type of condition to evaluate."""

    condition_check_type: Optional[SppsConditionCheckType] = None
    """Comparison operator or special check."""

    condition_side: Optional[SppsConditionSide] = None
    """Element side or aggregation mode."""

    condition_limit_value: Optional[Union[float, str]] = None
    """Threshold value for numeric checks or switching state (e.g., 'Open'/'Closed')."""

    condition_element_unique_id: str
    """Globally unique identifier of the condition element."""

    condition_mode: SppsConditionMode = SppsConditionMode.CON
    """Network state against which the condition is evaluated.

    * ``BC``  — base-case results (before the contingency is applied).
    * ``CON`` — post-contingency results (default).
    """


class Action(BaseModel):
    """Represents a single action in a rule."""

    measure_element_unique_id: str
    """Globally unique identifier of the element to apply the action to.
    """

    measure_type: SppsMeasureType
    """Type of action."""

    measure_value: Union[float, str]
    """Target value (numeric or 'Open'/'Closed')."""


class SppsRule(BaseModel):
    """Represents a full scheme with multiple conditions and actions."""

    scheme_name: str
    """Unique scheme identifier."""

    condition_logic: SppsConditionLogic = SppsConditionLogic.ALL
    """Whether every condition must pass SppsConditionLogic.ALL
    or at least one SppsConditionLogic.ANY for the scheme to activate."""

    conditions: list[Condition]
    """Condition rows for this scheme; combined according to `condition_logic`."""

    actions: list[Action]
    """Actions applied when the rule is activated."""


class Nminus1Definition(BaseModel):
    """An N-1 definition holds monitored and outaged elements for a grid.

    For powsybl, ids are unique across types (i.e. a branch and an injection can not have the same id), however in
    pandapower, ids are not unique and we have to store the type alongside with them.
    """

    monitored_elements: list[MonitoredElement]
    """A list of monitored elements that should be observed during the N-1 computation."""

    contingencies: list[Contingency]
    """A list of contingencies that should be computed during the N-1 computation."""

    spps_rules: Optional[list[SppsRule]] = None
    """The spps ruleset to use for the N-1 computation. This is optional.
    If not provided, spps ruleset will not be used."""

    id_type: Optional[ELEMENT_ID_TYPES] = None
    """The type of the ids used in the N-1 definition. This is used to determine how to interpret the ids in the
    monitored elements and contingencies. See ELEMENT_ID_TYPES for more information. If none,
    pandapower will try to use the globally unique ids, and powsybl will use the global string ids."""

    @property
    def base_case(self) -> Optional[Contingency]:
        """Get the base case contingency, which is the contingency with no elements in it."""
        for contingency in self.contingencies:
            if contingency.is_basecase():
                return contingency
        return None

    @property
    def displayed_branch_ids(self) -> set[str]:
        """Get the ids of the monitored branches that are flagged as displayed."""
        return {element.id for element in self.monitored_elements if element.kind == "branch" and element.displayed}

    def __getitem__(self, key: str | int | slice) -> "Nminus1Definition":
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

        # pylint: disable=unsubscriptable-object
        return Nminus1Definition(
            monitored_elements=self.monitored_elements,
            contingencies=self.contingencies[index],
        )


def load_nminus1_definition_fs(
    filesystem: AbstractFileSystem,
    file_path: Union[str, Path],
) -> Nminus1Definition:
    """Load an N-1 definition from a file system.

    Parameters
    ----------
    filesystem : AbstractFileSystem
        The file system to use to load the N-1 definition.
    file_path : Union[str, Path]
        The path to the file containing the N-1 definition in json format.

    Returns
    -------
    Nminus1Definition
        The loaded N-1 definition.
    """
    return load_pydantic_model_fs(
        filesystem=filesystem,
        file_path=file_path,
        model_class=Nminus1Definition,
    )


def load_nminus1_definition(filename: Path) -> Nminus1Definition:
    """Load an N-1 definition from a json file

    Parameters
    ----------
    filename : Path
        The path to the json file containing the N-1 definition.

    Returns
    -------
    Nminus1Definition
        The loaded N-1 definition.
    """
    return load_nminus1_definition_fs(
        filesystem=LocalFileSystem(),
        file_path=filename,
    )


def save_nminus1_definition(filename: Path, nminus1_definition: Nminus1Definition) -> None:
    """Save an N-1 definition to a json file

    Parameters
    ----------
    filename : Path
        The path to the json file to save the N-1 definition to.
    nminus1_definition : Nminus1Definition
        The N-1 definition to save.
    """
    save_pydantic_model_fs(filesystem=LocalFileSystem(), file_path=filename, pydantic_model=nminus1_definition)


def get_monitored_station_elements(bus_groups: Sequence[MasterBusGroup | RuntimeBusGroup]) -> list[MonitoredElement]:
    """Get the busbars and couplers of the given stations as monitored elements.

    Parameters
    ----------
    bus_groups : Sequence[MasterBusGroup | RuntimeBusGroup]
        The stations whose busbars and couplers are monitored.

    Returns
    -------
    list[MonitoredElement]
        The busbars of all stations, followed by their couplers.
    """
    return [
        MonitoredElement(id=busbar.grid_model_id, name=busbar.name or "", type=busbar.busbar_type, kind="bus")
        for station in bus_groups
        for busbar in station.busbars
    ] + [
        MonitoredElement(id=coupler.grid_model_id, name=coupler.name or "", type=coupler.coupler_type, kind="switch")
        for station in bus_groups
        for coupler in station.couplers
    ]
