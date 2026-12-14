# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Defines the commands that can be sent to a preprocessing worker."""

import uuid
import warnings
from datetime import datetime
from enum import Enum
from pathlib import Path

from beartype.typing import Annotated, Any, Final, Literal, Optional, TypeAlias, Union
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    Tag,
    field_validator,
    model_validator,
)
from toop_engine_interfaces.types import LimitCase

# deactivate formatting for the region type definitions
# fmt: off
# The country code of a UCTE node, its first character, as the powsybl UCTE importer translates it to ISO 3166.
# The X-node marker "X" has no country.
UCTE_COUNTRY_CODES: Final[dict[str, str]] = {
    "A": "AL", "B": "BE", "C": "CZ", "D": "DE", "E": "ES", "F": "FR", "G": "GR", "H": "HR", "I": "IT",
    "J": "RS", "K": "DK", "L": "SI", "M": "HU", "N": "NL", "O": "AT", "P": "PT", "Q": "SK", "R": "RO",
    "S": "CH", "T": "TR", "U": "UA", "V": "BG", "W": "BA", "Y": "MK", "Z": "PL", "0": "ME", "1": "LU",
    "2": "MA", "3": "BY", "4": "RU", "5": "GB", "6": "LT", "7": "MD", "8": "SE", "9": "NO", "_": "XK",
}

UCTERegionType: TypeAlias = Literal[
    "A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","Y","Z",
    "0","1","2","3","4","5","6","7","8","9","_",
]

# The TSO areas of Germany, stored by the powsybl UCTE importer in the substation extension entsoeArea
EntsoeAreaType: TypeAlias = Literal["D1","D2","D4","D7","D8"]

# ISO 3166
CGMESRegionType: TypeAlias = Literal[
    "AL","AD","AM","AT","AZ","BY","BE","BA","BG","HR","CY","CZ","DK","EE","FI","FR",
    "GE","DE","GR","HU","IS","IE","IT","LV","LI","LT","LU","MT","MD","MC","ME","NL",
    "MK","NO","PL","PT","RO","RU","SM","RS","SK","SI","ES","SE","CH","TR","UA","GB","VA",
    "HK","MA","XK",
    ]

# fmt: on

# Use the Empty string to select all regions
AllCountriesRegionType: TypeAlias = Literal[""]

# An area code: an ISO 3166 country code, a UCTE country code, an ENTSO-E area code or "" for all areas.
RegionType: TypeAlias = Union[UCTERegionType, EntsoeAreaType, CGMESRegionType, AllCountriesRegionType]

GridModelType: TypeAlias = Literal["cgmes"]


class LimitAdjustmentParameters(BaseModel):
    """Parameters for the adjustment of limits of special branches.

    The new operational limits will be created like this:
    1) Compute AC Loadflow
    2) new_limit = current_flow * n_0_factor (or n_1_factor)
    3) If new_limit > min_increase (=old_limit * n_0_min_increase)
        new_limit = min_increase
    4) If new_limit > old_limit
        new_limit = old_limit
    """

    n_0_factor: PositiveFloat = 1.2
    """The factor for the N-0 current limit. Default is 1.2"""

    n_1_factor: PositiveFloat = 1.4
    """The factor for the N-1 current limit. Default is 1.4"""

    n_0_min_increase: PositiveFloat = 0.05
    """The minimal allowed load increase in percent for the n-0 case. This value multiplied with the current limit
    gives a lower border for the new limit. This makes sure, that lines that currently are barely loaded
    can be used at all Default is 5%."""
    n_1_min_increase: PositiveFloat = 0.05
    """The minimal allowed load increase in percent for the n-1 case. This value multiplied with the current limit
    gives a lower border for the new limit. This makes sure, that lines that currently are barely loaded
    can be used at all Default is 5%."""

    def get_parameters_for_case(self, case: LimitCase) -> tuple[PositiveFloat, PositiveFloat]:
        """Get the factors for the specific case

        Parameters
        ----------
        case: LimitCase
            Which case should be returned

        Returns
        -------
        tuple[PositiveFloat, PositiveFloat]
            The factor and the minimal increase
        """
        if case == "n_0":
            return self.n_0_factor, self.n_0_min_increase
        if case == "n_1":
            return self.n_1_factor, self.n_1_min_increase
        raise ValueError(f"Case {case} not defined")


class DoubleLimits(BaseModel):
    """The relative lower and upper limit of the double limits."""

    model_config = ConfigDict(extra="forbid")
    """Reject other fields other than the ones defined here"""

    lower: PositiveFloat = 1.0
    """The new lower limit. 1.0 will leave it unchanged"""

    upper: PositiveFloat = 1.0
    """The new upper limit. 1.0 will leave it unchanged"""

    minimum_hold_limit: PositiveFloat = 0.4
    """The minimum limit of hold branches, relative to the physical limit. Keeps zero-flow branches above 0."""

    hold_margin: NonNegativeFloat = 0.01
    """Relative margin added to the flow of hold branches, so numerical noise does not count as overload."""

    @model_validator(mode="after")
    def lower_not_above_upper(self) -> "DoubleLimits":
        """Check that the lower limit does not exceed the upper limit.

        Returns
        -------
        DoubleLimits
            The validated model.

        Raises
        ------
        ValueError
            If lower is larger than upper.
        """
        if self.lower > self.upper:
            raise ValueError(f"lower ({self.lower}) must not exceed upper ({self.upper})")
        return self


class AreaSettings(BaseModel):
    """Setting related to the areas that are imported

    Each area is a list of codes; an element belongs to the area if its substation matches any of them, whatever the
    source format of the grid:

    - an ISO 3166 country code (``"BE"``) or a UCTE country code (``"B"``) matches the country of the substation,
    - an ENTSO-E area code (``"D8"``) matches the substation extension ``entsoeArea``,
    - ``""`` matches every substation.
    """

    control_area: list[RegionType]
    """The area in which switching can take place. Substations from this area will automatically
    become relevant substations (switchable) except they are below the cutoff voltage. Also lines
    in this area will become disconnectable."""

    view_area: list[RegionType]
    """The areas in which branches shall be part of the overload computation, i.e. for which regions
    shall line flows be computed."""

    nminus1_area: list[RegionType]
    """The areas where elements shall be part of the N-1 computation, i.e. which elements to fail."""

    cutoff_voltage: PositiveInt = 220
    """The cutoff voltage under which to ignore equipment. Equipment that doesn't have at least one
    end equal or above this nominal voltage will not be part of the optimization/nminus1 computation"""

    dso_trafo_factors: Optional[LimitAdjustmentParameters] = None
    """If given, the N-0 and N-1 flows across the dso trafos in the specied region will be limited
    to the current N-0 flows in the unsplit configuration. For each case (n0 or n1) a new operational limit
    with the name "border_limit_n_0"/"border_limit_n_1" is added.
    """

    dso_trafo_weight: Optional[PositiveFloat] = 1.0
    """ A weight that is used for trafos that leave the n-1 area, to underlying DSOs"""

    border_line_factors: Optional[LimitAdjustmentParameters] = None
    """If given, the N-0 and N-1 flows across the border lines leaving or entering the specied region will be limited
    to the current N-0 flows in the unsplit configuration. For each case (n0 or n1) a new operational limit
    with the name "border_limit_n_0"/"border_limit_n_1" is added.
    """

    border_line_weight: Optional[PositiveFloat] = 1.0
    """ A weight that is used for lines that leave the n-1 area, to neighbouring TSOs"""


class RelevantStationRules(BaseModel):
    """Rules to determine whether a substation is relevant or not."""

    min_busbars: PositiveInt = 2
    """The minimum number of busbars a substation must have to be considered relevant."""

    min_connected_branches: PositiveInt = 4
    """The minimum number of connected branches a substation must have to be considered relevant.
    This only counts branches (lines, transformers, tie-lines), not injections (generators, loads, shunts, etc.)."""

    min_connected_elements: PositiveInt = 4
    """The minimum number of connected elements a substation must have to be considered relevant.
    This includes branches and injections (generators, loads, shunts, etc.)."""


class Trafo3wLegMonitoring(str, Enum):
    """How the legs of a **monitored** three-winding transformer are monitored.

    The importer replaces every three-winding transformer by the two-winding legs ``<id>-Leg1``, ``<id>-Leg2`` and
    ``<id>-Leg3``. The lead leg is the first of them, in that order, that has an operational limit, or Leg1 if no leg
    has a limit.
    """

    ALL_LEGS = "trafo3w_all_legs_monitoring"
    """Every leg inherits the loading constraint and the displayed flag of the three-winding transformer."""

    SINGLE_LEG = "trafo3w_single_leg_monitoring"
    """The lead leg inherits the loading constraint and the displayed flag. The other legs are not displayed. They are
    hold if the three-winding transformer is a relieve branch and unconstrained otherwise."""

    REMOVE_NON_LEAD_LEGS = "trafo3w_remove_non_lead_legs"
    """The lead leg inherits the loading constraint and the displayed flag. The other legs are removed from the list of
    monitored elements."""


class BaseImporterParameters(BaseModel):
    """Parameters that are required to import any data format."""

    area_settings: AreaSettings
    """Which areas of the grid are to be imported and how to handle boundaries"""

    fail_on_non_convergence: bool = True
    """Whether the search for converging loadflow parameters raises an error if none of them converge in the basecase.
    If set to False, the backup parameters are used instead. The import still stops if the basecase does not converge
    with them. Mostly for debugging purposes"""

    double_limits: DoubleLimits = DoubleLimits()
    """The double limits of the operational limits of the monitored branches. The default (1.0, 1.0) has no buffer zone."""

    create_artificial_limit_when_missing_permanent: bool = True
    """Whether monitored lines and transformers without a permanent limit get the default permanent limit first,
    so that they also get an artificial limit. Otherwise they get no artificial limit."""

    default_permanent: PositiveFloat = 9999.0
    """The permanent limit in A that is added to monitored branches without one, see
    create_artificial_limit_when_missing_permanent."""

    data_folder: Path
    """The path where the entry point where the timestep data folder structure starts.

    The folder structure is defined in interfaces.folder_structure. This folder is relative to the
    processed_grid_folder that is configured in the backend/importer. A typical default would be grid_model_file.stem"""

    grid_model_file: Path
    """The path to the input grid model file.

    Any format powsybl loads, e.g. a .uct UCTE file, a CGMES .zip or an .xiidm file. One file may mix formats and
    node-breaker and bus-breaker voltage levels.
    """

    data_type: Optional[GridModelType] = None
    """Deprecated. Retained for backward compatibility and ignored; the import does not depend on the grid format."""

    ignore_list_file: Optional[Path] = None
    """Deprecated. Retained for backward compatibility and ignored."""

    @field_validator("ignore_list_file")
    @classmethod
    def warn_ignore_list_file_deprecated(cls, value: Optional[Path]) -> Optional[Path]:
        """Warn that a given ignore list is not applied.

        Parameters
        ----------
        value : Optional[Path]
            The given ignore list file.

        Returns
        -------
        Optional[Path]
            The unchanged value.
        """
        if value is not None:
            warnings.warn("ignore_list_file is deprecated and ignored", DeprecationWarning, stacklevel=2)
        return value

    select_by_voltage_level_id_list: Optional[list[str]] = None
    """If given, only the pypowsybl voltage_level_id in this list will be imported as a splittable,
    relevant station.
    Note: not all pypowsybl voltage_level_id in this list might be considered relevant after preprocessing.
    This can happen if the requirements for relevant substations are not met.
    E.g. minimum number of busbars, connected branches or missing busbar couplers.
    """

    ingress_id: Optional[str] = None
    """An optional id that is used to identify the source of the data.
    This can be used to track where the data came from, e.g. if it was imported from a specific
    database or a specific user.
    """

    contingency_list_file: Optional[Path] = None
    """The path to the contingency lists if present
    expected format see:
    importer/contingency_from_power_factory/PF_data_class.py
    """

    input_nminus1_definition_file: Optional[Path] = None
    """The path to an input N-1 definition (JSON dump of toop_engine_interfaces.nminus1_definition.Nminus1Definition).

    If given, it replaces the N-1 definition derived from the area settings. The importer only drops elements that are
    not in the grid, keeps their voltage levels during network reduction and converts three-winding transformers.

    The path is read from the same filesystem as the grid model file. The grid-validated result is written to
    ``nminus1_definition.json`` in the data folder, so the input file must not be stored there.
    """

    trafo3w_leg_monitoring: Trafo3wLegMonitoring = Trafo3wLegMonitoring.ALL_LEGS
    """How the legs of a **monitored** three-winding transformer are monitored after the conversion to two-winding legs.

    Applies to the three-winding transformers in the list of monitored elements in the N-1 definition, see
    :class:`Trafo3wLegMonitoring`. Contingencies and SPPS rules always use all three legs.
    """

    @model_validator(mode="before")
    @classmethod
    def reject_renamed_nminus1_definition_file(cls, data: Any) -> Any:  # noqa: ANN401
        """Reject the former name of ``input_nminus1_definition_file``.

        Unknown fields are ignored, so without this check an old command would silently fall back to the
        mask-derived N-1 definition.

        Parameters
        ----------
        data : Any
            The raw input of the model.

        Returns
        -------
        Any
            The unchanged input.

        Raises
        ------
        ValueError
            If the input still uses ``nminus1_definition_file``.
        """
        if isinstance(data, dict) and "nminus1_definition_file" in data:
            raise ValueError("nminus1_definition_file was renamed to input_nminus1_definition_file")
        return data

    schema_format: Optional[Literal["ContingencyImportSchemaPowerFactory", "ContingencyImportSchema"]] = None
    """The schema format of the contingency list file if present.
    This can be either "ContingencyImportSchemaPowerFactory" or "ContingencyImportSchema".
    found in:
    - importer/contingency_from_power_factory/PF_data_class.py
    - importer/pypowsybl_import/contingency_from_file/contingency_file_models.py
    """

    relevant_station_rules: RelevantStationRules = RelevantStationRules()
    """Rules to determine whether a substation is relevant or not."""

    loadflow_parameters_file: Optional[Path] = None
    """The path to the loadflow parameters file if present.
    This file should contain the loadflow parameters in the format defined by the data_type.
    """

    network_reduction_voltage_level_range: int = -1
    """The range of the network reduction to be applied, based on AreaSettings.view_area.
    If set to -1, no reduction is applied.
    The range defines how many voltage levels away from the view_area should be included in the reduction.
    """

    n_contingency_worker: PositiveInt = 8
    """The number of OpenLoadFlow threads of the import's AC security analysis. Its results set the artificial limits
    and are the initial loadflow of the optimization."""

    contingency_batch_size: Optional[PositiveInt] = None
    """Maximum number of outage contingencies per sequential Powsybl analysis in the import's AC security analysis.
    If None, all contingencies are processed together."""

    contingency_propagation: bool = True
    """Whether powsybl propagates every contingency to the breakers isolating it in the security analyses of the import:
    the AC security analysis and the DC security analysis that sets the artificial limits.

    If False, the contingencies are run as defined, with the busbar contingencies propagated like the DC solver models
    busbar outages, see ``propagate_busbar_contingencies``. The artificial limits are derived from these analyses, so
    the setting should match the ``contingency_propagation`` of the AC optimizer that runs on the imported grid."""


class ImporterParameters(BaseImporterParameters):
    """Parameters to import a grid of any format.

    The import decides per voltage level how to read its stations: node-breaker voltage levels from their switch graph,
    bus-breaker voltage levels from their bus-breaker buses and switches. It never adds switches to the grid.
    """


class CgmesImporterParameters(ImporterParameters):
    """Deprecated, use :class:`ImporterParameters`. Keeps the former CGMES default area settings."""

    @model_validator(mode="after")
    def warn_deprecated(self) -> "CgmesImporterParameters":
        """Warn that the CGMES importer parameters are deprecated.

        Returns
        -------
        CgmesImporterParameters
            The unchanged model.
        """
        warnings.warn(
            "CgmesImporterParameters is deprecated, use ImporterParameters instead", DeprecationWarning, stacklevel=2
        )
        return self

    area_settings: AreaSettings = AreaSettings(
        control_area=["BE"],
        view_area=["BE", "LU", "D4", "D2", "NL", "FR"],
        nminus1_area=["BE"],
        cutoff_voltage=220,
    )
    """The area settings for the CGMES importer"""

    grid_model_file: Path
    """The path to the CGMES .zip file to load.

    Note that only a single timestep, i.e. only a single
    CGMES .zip file will be loaded in one import/preprocessing run. For multiple timesteps, the
    preprocessing is triggered multiple times.
    Note: the .zip file must contain all xml files in the same root folder, i.e. the following files:
    - EQ.xml
    - SSH.xml
    - SV.xml
    - TP.xml
    - EQBD.xml
    - TPBD.xml
    """

    data_type: Literal["cgmes"] = "cgmes"
    """A constant field to indicate that this is a CGMES importer"""


class ReassignmentLimits(BaseModel):
    """Reassignment limits for electrical reconfiguration at substations."""

    max_reassignments_per_sub: int = 1000
    """The maximum number of reassignments to perform during the electrical reconfiguration.
    Gets overriden by station_specific_limits if a voltage level id is given."""

    station_specific_limits: dict[str, int] = Field(default_factory=dict)
    """Specific reassignment limits per station to override the global reassignment limit.
    Expects a voltage level id as key and the maximum number of reassignments as value.
    Note: the key must match the runtime station voltage_level_id used during preprocessing."""


class PreprocessParameters(BaseModel):
    """Parameters for the preprocessing procedure which is independent of the data source"""

    # ---- Parameters for preprocess() -----
    filter_disconnectable_branches_processes: int = 1
    """Deprecated. Retained for backward compatibility and ignored."""

    action_set_filter_bridge_lookup: bool = True
    """Whether to filter the action set using bridge lookups. This will remove all assignments that have less than
    two non-bridges on every side"""

    action_set_filter_bsdf_lodf: bool = True
    """Whether to filter the action set using a consecutive BSDF/LODF application. This will filter out all actions that
    are also filtered by bridge lookup and additionally all actions that split the grid under N-1 branch outages, i.e. all
    assignments that created a new bridge in the graph. This is a relatively costly process to run, only set to true
    if you can afford the extra preprocessing time."""

    action_set_filter_bsdf_lodf_batch_size: int = 8
    """If filtering with bsdf/lodf - which batch size to use. Larger will use more memory but be faster."""

    action_set_clip: int = 2**23
    """After which size to randomly subselect actions at a substation. If a substations has a lot of branches, the action
    space will explode exponentially and a safe-guard is to clip after a certain number of actions."""

    asset_topo_close_couplers: bool = False
    """Whether to close open couplers in all stations in the asset topology. This might accidentally cancel a maintenance"""

    separation_set_clip_hamming_distance: int = 0
    """If a large configuration table comes out of a substation, the table size can be reduced
    by removing configurations that are close to each other. This parameter sets the definition
    of close in terms of hamming distance, by default 0 (no reduction)."""

    separation_set_clip_at_size: int = 100
    """By what size a table is considered large. If the table is larger than this size, the
    clip_hamming_distance will be used to reduce the table size, by default 100. If a table is
    smaller, no reduction will be applied."""

    realise_station_busbar_choice_heuristic: Literal["first", "least_connected_busbar"] = "least_connected_busbar"
    """The heuristic to use when there are multiple physical busbars available for an asset. The options are:
    - "first": Use the first busbar in the list of busbars (fastest preprocessing)
    - "least_connected_busbar": Use the busbar with the least number of connections to other assets (best results)

    The "least_connected_busbar" heuristic is the default and is recommended for most cases, trying to spread the assets
    evenly across the busbars in a station.
    """

    electrical_reassignment_limits: Optional[ReassignmentLimits] = None
    """If given, limits for the electrical reassignment at substations."""

    physical_reassignment_limits: Optional[ReassignmentLimits] = None
    """If given, limits for the physical reassignment at substations."""

    # ---- Parameters for convert_to_jax ------

    ac_dc_interpolation: float = 0.0
    """Whether to use the DC loadflow as the base loadflow (0) or the AC loadflow (1). Can also be anything in between."""

    preprocess_bb_outages: bool = False
    """Whether to preprocess and persist busbar outage data into the grid file.
    This does not decide whether the optimizer will eventually include busbar outage effects."""

    # ---- Parameters for the initial loadflow -----
    # The initial AC loadflow is the security analysis of the import, see BaseImporterParameters.n_contingency_worker

    minimum_initial_ac_overload_current: Optional[NonNegativeFloat] = None
    """Skip DC preprocessing when both initial AC N-0 and N-1 overload currents, in A against the artificial limits,
    are at or below this value. If None, the AC threshold check is disabled."""

    fail_on_non_convergence: bool = True
    """Whether to raise an error if the initial loadflow does not converge.
    If False, a warning is logged instead and the backend is initialized with the dc loadflow results."""

    zero_reactances_threshold: NonNegativeFloat = 1e-6
    """Branch reactances whose magnitude is below this value (in per unit) are set to it, to keep the PTDF finite.
    Larger reactances, also negative ones, are kept. If 0, no replacement is done. Only used by the Powsybl backend."""


def _importer_parameters_tag(value: Any) -> str:  # noqa: ANN401
    """Return the tag of the importer parameters class for the deprecated ``data_type``, or ``"any"`` without one.

    Parameters
    ----------
    value : Any
        The raw input or an importer parameters instance.

    Returns
    -------
    str
        ``"cgmes"`` for the deprecated CGMES parameters, ``"any"`` otherwise.
    """
    data_type = value.get("data_type") if isinstance(value, dict) else getattr(value, "data_type", None)
    return "cgmes" if data_type == "cgmes" else "any"


# Importer parameters as they are stored and sent. Inputs with the deprecated ``data_type`` "cgmes" validate into the
# deprecated CGMES parameters, which keep their former default area settings.
AnyImporterParameters: TypeAlias = Annotated[
    Union[
        Annotated[ImporterParameters, Tag("any")],
        Annotated[CgmesImporterParameters, Tag("cgmes")],
    ],
    Discriminator(_importer_parameters_tag),
]


class StartPreprocessingCommand(BaseModel):
    """A command to launch a preprocessing run of a timestep upon reception."""

    importer_parameters: AnyImporterParameters
    """The parameters to the importer."""

    preprocess_parameters: PreprocessParameters = PreprocessParameters()
    """Parameters required for preprocessing independent of the data source"""

    preprocess_id: str
    """The id of the preprocessing run, should be included in all responses to identify where
    the data came from"""

    command_type: Literal["start_preprocessing"] = "start_preprocessing"


class ShutdownCommand(BaseModel):
    """A command to shut down the preprocessing worker"""

    exit_code: Optional[int] = 0
    """The exit code to return"""

    command_type: Literal["shutdown"] = "shutdown"


class Command(BaseModel):
    """A wrapper to aid deserialization"""

    command: Union[StartPreprocessingCommand, ShutdownCommand] = Field(discriminator="command_type")
    """The actual command posted"""

    timestamp: str = Field(default_factory=lambda: str(datetime.now()))
    """When the command was sent"""

    uuid: str = Field(default_factory=lambda: str(uuid.uuid4()))
    """A unique identifier for this command message, used to avoid duplicates during processing"""
