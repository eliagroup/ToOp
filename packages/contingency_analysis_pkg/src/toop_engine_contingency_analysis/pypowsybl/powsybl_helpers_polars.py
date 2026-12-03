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

import pandera.pandas as pa
import pandera.polars as pal
import pandera.typing.polars as patpl
import polars as pl
from beartype.typing import Any, Collection, Literal, Optional, Sequence
from pypowsybl.network import Network
from toop_engine_contingency_analysis.pypowsybl.powsybl_helpers import (
    BRANCH_LIMIT_NAMES,
    get_monitored_branch_ids_for_powsybl,
    get_monitored_trafo3w_ids_for_powsybl,
    resolve_branch_limits_for_powsybl,
)
from toop_engine_interfaces.loadflow_result_helpers import get_failed_branch_results, get_failed_node_results
from toop_engine_interfaces.loadflow_results import (
    BranchSide,
    ConvergenceStatus,
)
from toop_engine_interfaces.loadflow_results_polars import (
    BranchLimitSchemaPolars,
    BranchResultSchemaPolars,
    ConnectivityResultSchemaPolars,
    LoadflowResultTablePolars,
    NodeResultSchemaPolars,
    VADiffResultSchemaPolars,
)
from toop_engine_interfaces.nminus1_definition import Nminus1Definition


def _vm_basecase_deviation() -> pl.Expr:
    """Deviation of ``vm`` from ``vm_basecase`` in percent, NaN where one of them is missing."""
    return (
        pl.when(
            pl.col("vm").is_not_null()
            & pl.col("vm").is_not_nan()
            & pl.col("vm_basecase").is_not_null()
            & pl.col("vm_basecase").is_not_nan()
            & (pl.col("vm_basecase") != 0)
        )
        .then(((pl.col("vm") - pl.col("vm_basecase")).abs() / pl.col("vm_basecase").abs()) * 100.0)
        .otherwise(pl.lit(float("nan")))
    )


def set_vm_basecase_deviation_polars(
    node_results: pl.LazyFrame, basecase_id: str, contingency_ids: Collection[str]
) -> pl.LazyFrame:
    """Read the ``vm_basecase_deviation`` of some contingencies against the base case rows of the node results.

    A security analysis reads the deviation against its own base case. Contingencies solved in another analysis than
    the one the base case rows are from, e.g. with another slack, get the deviation from those rows with this.

    Parameters
    ----------
    node_results : pl.LazyFrame
        Node results holding the base case rows under *basecase_id*.
    basecase_id : str
        The contingency id of the base case.
    contingency_ids : Collection[str]
        The contingencies to set the deviation of. The others keep theirs.

    Returns
    -------
    pl.LazyFrame
        The node results with the same columns. A bus without a voltage in the base case has NaN.
    """
    columns = node_results.collect_schema().names()
    basecase_vm = (
        node_results.filter(pl.col("contingency") == basecase_id)
        .select("timestep", "element", pl.col("vm").alias("vm_basecase"))
        .unique(subset=["timestep", "element"], keep="first")
    )
    return (
        node_results.join(basecase_vm, on=["timestep", "element"], how="left")
        .with_columns(
            pl.when(pl.col("contingency").is_in(list(contingency_ids)))
            .then(_vm_basecase_deviation())
            .otherwise(pl.col("vm_basecase_deviation"))
            .alias("vm_basecase_deviation")
        )
        .select(columns)
    )


@pa.check_types
def get_node_results_polars(
    bus_results: pl.LazyFrame,
    monitored_buses: list[str],
    bus_map: pl.LazyFrame,
    voltage_levels: pl.LazyFrame,
    failed_outages: list[str],
    timestep: int,
    method: Literal["ac", "dc"],
) -> patpl.LazyFrame[NodeResultSchemaPolars]:
    """Get the node results for the given outages and timestep.

    TODO: This is currently faking the sum of p and q at the node

    Parameters
    ----------
    bus_results : pl.LazyFrame
        The bus results from the powsybl security analysis
    monitored_buses : list[str]
        The list of monitored buses to get the node results for
    bus_map: pl.LazyFrame
        A mapping from busbar sections or bus_breaker_buses to the electrical buses.
        This is used to map the buses from bus_results to electrical buses and back to the monitored buses.
    voltage_levels: pl.LazyFrame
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
    patpl.DataFrame[NodeResultSchemaPolars]
        The node results for the given outages and timestep
    """
    if bus_results.limit(1).collect().is_empty():
        return get_failed_node_results_polars(timestep, failed_outages, monitored_buses)
    # Translate bus_ids that could be busbar sections or bus_breaker_buses to the monitored buses
    # Should work for both busbar and bus_breaker models
    node_results = bus_results.drop("operator_strategy_id")
    node_results = node_results.rename({"contingency_id": "contingency"})
    node_results = node_results.join(
        bus_map.select("id", "bus_breaker_bus_id"), left_on=["bus_id"], right_on=["id"], how="left"
    )  # m:1 join
    node_results = node_results.drop_nulls("bus_breaker_bus_id")

    # A monitored bus the analysis reports by its own id takes exactly that row: a contingency can open a switch inside
    # its bus breaker bus, and then another busbar section of that bus breaker bus is no longer the same electrical bus.
    own_rows = node_results.filter(pl.col("bus_id").is_in(monitored_buses)).with_columns(pl.col("bus_id").alias("element"))
    own_ids = own_rows.select("element").unique()

    # The others are reported per bus breaker bus (or by other busbar sections of it). Several busbar sections can
    # share a bus breaker bus; they are one electrical bus, so one row per bus breaker bus is enough.
    # The analysis does not report every contingency the same way: with several threads a voltage level can come back
    # per bus breaker bus in one contingency and per busbar section in the others. A bus reported by its own id
    # elsewhere is therefore read from its bus breaker bus where its voltage level reports no busbar section at all.
    # Where the voltage level does report busbar sections and this one is not among them, it has no result.
    shared_rows = node_results.filter(pl.struct("contingency", "bus_breaker_bus_id").is_first_distinct())
    bus_to_element_map = bus_map.filter(pl.col("id").is_in(monitored_buses)).select(
        pl.col("bus_breaker_bus_id"),
        pl.col("id").alias("element"),
    )
    shared_rows = shared_rows.join(bus_to_element_map, on=["bus_breaker_bus_id"], how="left")
    busbar_sections = bus_map.filter(pl.col("id") != pl.col("bus_breaker_bus_id")).select(pl.col("id").alias("bus_id"))
    reported_per_section = (
        node_results.join(busbar_sections, on="bus_id", how="semi").select("contingency", "voltage_level_id").unique()
    )
    reported_by_own_id = shared_rows.join(own_ids, on="element", how="semi")
    shared_rows = pl.concat(
        [
            shared_rows.drop_nulls("element").join(own_ids, on="element", how="anti"),
            reported_by_own_id.filter(pl.col("element") != pl.col("bus_breaker_bus_id")).join(
                reported_per_section, on=["contingency", "voltage_level_id"], how="anti"
            ),
            # A monitored bus breaker bus is reported by its own id in one contingency and by a busbar section of it
            # in another. Everything in it is one electrical bus, so where its own row is missing that row is its.
            reported_by_own_id.filter(pl.col("element") == pl.col("bus_breaker_bus_id")).join(
                own_rows.select("contingency", "element"), on=["contingency", "element"], how="anti"
            ),
        ],
        how="vertical_relaxed",
    )
    node_results = pl.concat([own_rows, shared_rows], how="diagonal_relaxed")
    # remove not monitored buses
    node_results = node_results.drop_nulls("element")

    # Merge the actual voltage level in kV
    node_results = node_results.join(
        voltage_levels,
        left_on=["voltage_level_id"],
        right_on=["id"],
        how="left",
    )

    # set timestamp column
    node_results = node_results.with_columns(timestep=pl.lit(timestep))

    node_results = node_results.rename({"v_mag": "vm", "v_angle": "va"})

    # Calculate the values

    basecase_contingency_id = ""

    if method == "dc":
        node_results = node_results.with_columns(
            pl.when(pl.col("va").is_not_null())
            .then(pl.col("nominal_v"))  # fill vm with nominal v if va is present
            .otherwise(pl.col("vm"))  # keep original vm
            .alias("vm")
        )
    basecase_vm = (
        node_results.filter(pl.col("contingency") == basecase_contingency_id)
        .select("timestep", "element", pl.col("vm").alias("vm_basecase"))
        .unique(subset=["timestep", "element"], keep="first")
    )
    node_results = node_results.join(basecase_vm, on=["timestep", "element"], how="left")
    node_results = node_results.with_columns((pl.col("vm") - pl.col("nominal_v")).alias("vm_deviation"))
    node_results = node_results.with_columns(
        (pl.col("vm_deviation") / (pl.col("high_voltage_limit") - pl.col("nominal_v"))).alias("deviation_to_max")
    )
    node_results = node_results.with_columns(
        (pl.col("vm_deviation") / (pl.col("nominal_v") - pl.col("low_voltage_limit"))).alias("deviation_to_min")
    )
    node_results = node_results.with_columns(
        pl.when(pl.col("vm_deviation") >= 0)
        .then(pl.col("deviation_to_max"))
        .otherwise(pl.col("deviation_to_min"))  # keep original vm
        .alias("vm_loading")
    )
    node_results = node_results.with_columns(_vm_basecase_deviation().alias("vm_basecase_deviation"))

    failed_node_results = get_failed_node_results_polars(timestep, failed_outages, monitored_buses)

    # TODO: va_loading is not defined yet
    node_results = node_results.cast({"timestep": pl.Int64})

    # TODO: add p and q calculation at the node
    node_results = node_results.with_columns(
        p=pl.lit(float("nan")),  # TODO
        q=pl.lit(float("nan")),  # TODO
        element_name=pl.lit(""),  # will be filled later
        contingency_name=pl.lit(""),  # will be filled later
    )

    node_results = node_results.select(
        [
            "timestep",
            "contingency",
            "element",
            "vm",
            "va",
            "vm_loading",
            "p",
            "q",
            "vm_basecase_deviation",
            "element_name",
            "contingency_name",
        ]
    )
    all_node_results = pl.concat([node_results, failed_node_results])

    return all_node_results


@pa.check_types
def get_branch_limits_polars(branch_limits: pl.LazyFrame, timestep: int) -> patpl.LazyFrame[BranchLimitSchemaPolars]:
    """Convert the prepared branch limits into one row per branch side and limit name.

    Parameters
    ----------
    branch_limits : pl.LazyFrame
        The prepared branch limits with the columns element_id, side and one column per name in BRANCH_LIMIT_NAMES.
    timestep : int
        The timestep the limits are valid for.

    Returns
    -------
    patpl.LazyFrame[BranchLimitSchemaPolars]
        The limits that exist, one row per branch side and limit name.
    """
    existing_columns = branch_limits.collect_schema().names()
    return (
        branch_limits.with_columns(
            *[pl.lit(None, dtype=pl.Float64).alias(name) for name in BRANCH_LIMIT_NAMES if name not in existing_columns]
        )
        .select("element_id", "side", *BRANCH_LIMIT_NAMES)
        .cast({"side": pl.Int64, **{name: pl.Float64 for name in BRANCH_LIMIT_NAMES}})
        .unpivot(on=list(BRANCH_LIMIT_NAMES), index=["element_id", "side"], variable_name="limit_name", value_name="limit")
        .filter(pl.col("limit").is_not_null() & pl.col("limit").is_not_nan())
        .rename({"element_id": "element"})
        .with_columns(timestep=pl.lit(timestep, dtype=pl.Int64))
        .select("timestep", "element", "side", "limit_name", "limit")
    )


def get_monitored_branch_limits_polars(
    net: Network, nminus1_definition: Nminus1Definition, timestep: int
) -> patpl.LazyFrame[BranchLimitSchemaPolars]:
    """Read the current limits of the monitored branches from the network, as a contingency analysis would report them.

    Use this to refresh the limits of existing results after the limits on the network changed, without a new analysis.
    Currents do not depend on limits, so the refreshed results equal those of an analysis run after the change.

    Parameters
    ----------
    net : Network
        The network holding the current limits.
    nminus1_definition : Nminus1Definition
        The N-1 definition holding the monitored branches.
    timestep : int
        The timestep the limits are valid for.

    Returns
    -------
    patpl.LazyFrame[BranchLimitSchemaPolars]
        The limits of the monitored branch sides, one row per branch side and limit name.
    """
    monitored_branch_ids = get_monitored_branch_ids_for_powsybl(nminus1_definition, net.get_branches(attributes=["type"]))
    monitored_trafo3w_ids = get_monitored_trafo3w_ids_for_powsybl(
        nminus1_definition, net.get_3_windings_transformers(attributes=[]).index
    )
    prepared_limits = resolve_branch_limits_for_powsybl(
        net, monitored_branches=[*monitored_branch_ids, *monitored_trafo3w_ids]
    )
    return get_branch_limits_polars(pl.from_pandas(prepared_limits, include_index=True, nan_to_null=False).lazy(), timestep)


@pa.check_types
def get_branch_results_polars(
    branch_results: pl.LazyFrame,
    three_winding_results: pl.LazyFrame,
    monitored_branches: list[str],
    monitored_trafo3w: list[str],
    failed_outages: list[str],
    timestep: int,
    branch_limits: pl.LazyFrame,
) -> patpl.LazyFrame[BranchResultSchemaPolars]:
    """Get the branch results for the given outages and timestep.

    Parameters
    ----------
    branch_results : pl.LazyFrame
        The branch results from the powsybl security analysis
    three_winding_results : pl.LazyFrame
        The three winding transformer results from the powsybl security analysis
    monitored_branches : list[str]
        The list of monitored branches with 2 sides to get the branch results for
    monitored_trafo3w : list[str]
        The list of monitored three winding transformers to get the branch results for
    failed_outages : list[str]
        The list of failed outages to get nan-branch results for
    timestep : int
        The timestep to get the branch results for
    branch_limits : pl.LazyFrame
        The branch limits from the powsybl network

    Returns
    -------
    patpl.DataFrame[BranchResultSchemaPolars]
        The polars branch results for the given outages and timestep
    """
    # Align all indizes
    branch_results = branch_results.drop("operator_strategy_id")
    branch_results = branch_results.rename({"contingency_id": "contingency", "branch_id": "element"})
    three_winding_results = three_winding_results.rename({"contingency_id": "contingency", "transformer_id": "element"})

    side_one_results = (
        pl.concat(
            [
                branch_results.select(["contingency", "element", "p1", "q1", "i1"]),
                three_winding_results.select(["contingency", "element", "p1", "q1", "i1"]),
            ]
        )
        .with_columns(side=pl.lit(BranchSide.ONE.value))
        .rename({"p1": "p", "q1": "q", "i1": "i"})
    )
    side_two_results = (
        pl.concat(
            [
                branch_results.select(["contingency", "element", "p2", "q2", "i2"]),
                three_winding_results.select(["contingency", "element", "p2", "q2", "i2"]),
            ]
        )
        .with_columns(side=pl.lit(BranchSide.TWO.value))
        .rename({"p2": "p", "q2": "q", "i2": "i"})
    )
    side_three_results = (
        three_winding_results.select(["contingency", "element", "p3", "q3", "i3"])
        .with_columns(side=pl.lit(BranchSide.THREE.value))
        .rename({"p3": "p", "q3": "q", "i3": "i"})
    )
    # Combine and Add timestep column
    converted_branch_results = pl.concat([side_one_results, side_two_results, side_three_results]).with_columns(
        timestep=pl.lit(timestep)
    )
    converted_branch_results = converted_branch_results.cast({"timestep": pl.Int64, "side": pl.Int64})
    branch_limits = branch_limits.cast({"side": pl.Int64, "value": pl.Float64})

    if not converted_branch_results.limit(1).collect().is_empty():
        converted_branch_results = (
            converted_branch_results.join(
                branch_limits, left_on=["element", "side"], right_on=["element_id", "side"], how="left"
            )  # m:1 join
            .with_columns(loading=pl.col("i") / pl.col("value"))
            .drop("value")
        )
    else:
        # add i column
        converted_branch_results = converted_branch_results.with_columns(i=pl.lit(float("nan")))
        # add loading column
        converted_branch_results = converted_branch_results.with_columns(loading=pl.lit(float("nan")))
        # cast null to str
        converted_branch_results = converted_branch_results.cast({"contingency": pl.String, "element": pl.String})
    # fill loading nulls with nans for loading
    converted_branch_results = converted_branch_results.with_columns(pl.col("loading").fill_null(float("nan")))
    # add empty element_name and contingency_name columns to match the schema
    converted_branch_results = converted_branch_results.with_columns(
        element_name=pl.lit(""),
        contingency_name=pl.lit(""),
    )

    # Add results for non convergent contingencies
    failed_branch_results = get_failed_branch_results_polars(timestep, failed_outages, monitored_branches, monitored_trafo3w)

    converted_branch_results = converted_branch_results.select(
        [
            "timestep",
            "contingency",
            "element",
            "side",
            "p",
            "q",
            "i",
            "loading",
            "element_name",
            "contingency_name",
        ]
    )
    converted_branch_results = pl.concat([converted_branch_results, failed_branch_results])

    return converted_branch_results


@pa.check_types
def get_va_diff_results_polars(
    bus_results: pl.LazyFrame,
    outages: list[str],
    va_diff_with_buses: pl.LazyFrame,
    bus_map: pl.LazyFrame,
    timestep: int,
    bus_components: Optional[pl.LazyFrame] = None,
) -> patpl.LazyFrame[VADiffResultSchemaPolars]:
    """Get the voltage angle difference results for the given outages and bus results.

    Parameters
    ----------
    bus_results : pl.LazyFrame
        The dataframe containing the bus results of powsybl contingency analysis.
    outages : list[str]
        The list of outages to be considered. These are the contingency ids that are outaged.
    va_diff_with_buses : pl.LazyFrame
        The dataframe containing the voltage angle difference results with the bus pairs that need checking.
    bus_map: pl.LazyFrame
        A mapping from busbar sections to bus breaker buses. This is used to convert the busbar sections to bus breaker buses
        in the Node Breaker model.
    timestep : int
        The timestep of the results.
    bus_components : Optional[pl.LazyFrame]
        The synchronous component of the bus result ids (``bus_id``, ``synchronous_component``), for results that span
        several islands. Two buses in different islands have no angle difference: each island has its own angle
        reference.

    Returns
    -------
    VADiffResultSchemaPolars
        The dataframe containing the voltage angle difference results for the given outages.
    """
    basecase_in_result = ""
    # A switch without bus breaker buses of its own (not retained) comes without bus ids: keep the keys strings
    iteration_va_diff = va_diff_with_buses.filter(pl.col("contingency").is_in([basecase_in_result, *outages])).with_columns(
        pl.col("bus_breaker_bus1_id").cast(pl.String), pl.col("bus_breaker_bus2_id").cast(pl.String)
    )

    iteration_va_diff = iteration_va_diff.with_columns(timestep=pl.lit(timestep).cast(pl.Int64))
    # Map busbar sections where there are any. For the rest use the bus_breaker_bus_id from the results (here the bus id)
    bus_map_for_join = bus_map.select(
        pl.col("id").cast(pl.String),
        pl.col("bus_breaker_bus_id").cast(pl.String),
    )
    bus_results = bus_results.with_columns(
        pl.col("contingency_id").cast(pl.String),
        pl.col("bus_id").cast(pl.String),
    )
    if bus_components is None:
        bus_results = bus_results.with_columns(pl.lit(None, dtype=pl.Int64).alias("synchronous_component"))
    else:
        bus_results = bus_results.join(
            bus_components.select(pl.col("bus_id").cast(pl.String), "synchronous_component").unique(subset=["bus_id"]),
            on="bus_id",
            how="left",
        )
    bus_results = bus_results.join(bus_map_for_join, left_on=["bus_id"], right_on=["id"], how="left")  # m:1 join
    bus_results = bus_results.with_columns(pl.coalesce("bus_breaker_bus_id", "bus_id").alias("bus_breaker_bus_id"))

    # get the voltage angles for both buses in the va_diff definition
    bus_angles = bus_results.select("contingency_id", "bus_breaker_bus_id", "v_angle", "synchronous_component")
    for side in ("1", "2"):
        iteration_va_diff = iteration_va_diff.join(
            bus_angles.rename({"v_angle": f"v_angle_{side}", "synchronous_component": f"component_{side}"}),
            left_on=["contingency", f"bus_breaker_bus{side}_id"],
            right_on=["contingency_id", "bus_breaker_bus_id"],
            how="left",
        )  # m:1 join

    # Calculate the voltage angle difference; there is none between two islands
    same_island = (
        pl.col("component_1").is_null() | pl.col("component_2").is_null() | (pl.col("component_1") == pl.col("component_2"))
    )
    iteration_va_diff = iteration_va_diff.with_columns(
        pl.when(same_island)
        .then(pl.col("v_angle_1") - pl.col("v_angle_2"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("va_diff")
    ).drop("component_1", "component_2")

    # drop duplicates
    iteration_va_diff = iteration_va_diff.unique()

    # add empty element_name and contingency_name columns to match the schema
    iteration_va_diff = iteration_va_diff.with_columns(
        element_name=pl.lit(""),  # will be filled later
        contingency_name=pl.lit(""),  # will be filled later
    )

    iteration_va_diff = iteration_va_diff.select(
        [
            "timestep",
            "contingency",
            "element",
            "va_diff",
            "element_name",
            "contingency_name",
        ]
    )

    return iteration_va_diff


def update_basename_polars(
    result_df: LoadflowResultTablePolars,
    basecase_name: Optional[str] = None,
) -> LoadflowResultTablePolars:
    """Update the basecase name in the results dataframes.

    This function updates the contingency index level of the results dataframes to
    reflect the basecase name. If the basecase is not included in the run, it will
    remove it from the results. Powsybl includes the basecase as an empty string by default.

    The Dataframes are expected to have a multi-index with a "contingency" level.
    The Dataframes are updated inplace.

    Parameters
    ----------
    result_df: LoadflowResultTablePolars
        The dataframe containing the branch / node / VADiff results
    basecase_name: Optional[str], optional
        The name of the basecase contingency, if it is included in the run. Otherwise None, by default None

    Returns
    -------
    LoadflowResultTablePolars
        The updated dataframes with the basecase name set or removed.
    """
    if basecase_name is not None:
        # Replace the empty string with the basecase name
        result_df = result_df.with_columns(
            pl.when(pl.col("contingency") == "")
            .then(pl.lit(basecase_name))
            .otherwise(pl.col("contingency"))
            .alias("contingency")
        )

    else:
        # Remove the basecase from the results if it is not included in the run
        # A plain lazy filter can trigger a Polars optimizer bug here and resurrect
        # projected source columns like `p1` from the pre-conversion branch plan.
        # Adding a temporary row index changes the plan shape without changing the
        # result rows, which keeps the filter stable for disconnected-branch cases.
        # Issue: https://github.com/pola-rs/polars/issues/27509
        result_df = result_df.with_row_index("_row_idx").filter(pl.col("contingency") != "").drop("_row_idx")
    return result_df


def add_name_column_polars(
    result_df: LoadflowResultTablePolars,
    name_map: dict[str, str],
    index_level: str = "element",
) -> LoadflowResultTablePolars:
    """Translate the element ids in the results dataframes to the original names.

    This function translates the element names in the results dataframes to the original names
    from the Powsybl network. This is useful for debugging and for displaying the results.

    Parameters
    ----------
    result_df: LoadflowResultTablePolars
        The dataframe containing the node / branch / VADiff results
    name_map: dict[str | str]
        A mapping from the element ids to the original names. This is used to translate the element names in the results.
    index_level: str, optional
        The index level storing the ids that should be mapped to the names. by default "element" for the monitored elements.

    Returns
    -------
    LoadflowResultTablePolars
        The updated dataframe with the ids translated to the original names.
    """
    result_df = result_df.with_columns(
        pl.col(index_level)
        .replace_strict(name_map, default=pl.col(f"{index_level}_name").fill_null(""))
        .alias(f"{index_level}_name")
    )

    # fill nulls with empty string
    result_df = result_df.with_columns(
        pl.col(f"{index_level}_name").cast(pl.String).fill_null("").replace(["NaN", "nan"], ["", ""])
    )
    return result_df


@pa.check_types
def get_failed_node_results_polars(
    timestep: int, failed_outages: list[str], monitored_nodes: list[str]
) -> patpl.LazyFrame[NodeResultSchemaPolars]:
    """Get the failed node results for the given outages and timestep.

    A wrapper around get_failed_node_results to convert the pandas dataframe to a polars dataframe.

    Parameters
    ----------
    timestep : int
        The timestep to get the node results for
    failed_outages : list[str]
        The list of failed outages to get nan-node results for
    monitored_nodes : list[str]
        The list of monitored nodes to get the node results for

    Returns
    -------
    patpl.DataFrame[NodeResultSchemaPolars]
        The polars dataframe containing the failed node results for the given outages and timestep
    """
    failed_node_results = get_failed_node_results(timestep, failed_outages, monitored_nodes)
    failed_node_results = pl.from_pandas(failed_node_results, include_index=True, nan_to_null=False).lazy()
    failed_node_results = failed_node_results.cast({"timestep": pl.Int64})
    return failed_node_results


@pa.check_types
def get_failed_branch_results_polars(
    timestep: int, failed_outages: list[str], monitored_branches: list[str], monitored_trafo3w: list[str]
) -> patpl.LazyFrame[BranchResultSchemaPolars]:
    """Get the failed branch results for the given outages and timestep.

    A wrapper around get_failed_branch_results to convert the pandas dataframe to a polars dataframe.

    Parameters
    ----------
    timestep : int
        The timestep to get the branch results for
    failed_outages : list[str]
        The list of failed outages to get nan-branch results for
    monitored_branches : list[str]
        The list of monitored branches with 2 sides to get the branch results for
    monitored_trafo3w : list[str]
        The list of monitored three winding transformers to get the branch results for

    Returns
    -------
    patpl.DataFrame[BranchResultSchemaPolars]
        The polars dataframe containing the failed branch results for the given outages and timestep
    """
    failed_branch_results = get_failed_branch_results(timestep, failed_outages, monitored_branches, monitored_trafo3w)
    failed_branch_results = pl.from_pandas(failed_branch_results, include_index=True, nan_to_null=False).lazy()
    failed_branch_results = failed_branch_results.cast({"timestep": pl.Int64, "side": pl.Int64})
    return failed_branch_results


class PostContingencyResultPolars(pal.DataFrameModel):
    """The post contingency results of a security analysis, one row per contingency.

    A polars mirror of pypowsybl PostContingencyResult without its limit violations, which are in the limit violation
    table.
    """

    contingency_id: pl.String = pal.Field()
    """The id of the contingency."""

    status: pl.String = pal.Field(isin=tuple(item.value for item in ConvergenceStatus))
    """The name of the computation status of the contingency, e.g. CONVERGED or NO_IMPACT."""

    disconnected_elements: pl.List(pl.String) = pal.Field()
    """The ids of the elements powsybl disconnected for the contingency."""


@pa.check_types
def get_post_contingency_results(
    post_contingency_results: Sequence[Any],
) -> patpl.LazyFrame[PostContingencyResultPolars]:
    """Mirror the native post contingency results as a polars frame.

    Parameters
    ----------
    post_contingency_results : Sequence[Any]
        The native pypowsybl PostContingencyResult objects.

    Returns
    -------
    patpl.LazyFrame[PostContingencyResultPolars]
        One row per post contingency result.
    """
    return pl.LazyFrame(
        {
            "contingency_id": [result.contingency_id for result in post_contingency_results],
            "status": [result.status.name for result in post_contingency_results],
            "disconnected_elements": [list(result.disconnected_elements) for result in post_contingency_results],
        },
        schema={"contingency_id": pl.String, "status": pl.String, "disconnected_elements": pl.List(pl.String)},
    )


@pa.check_types
def get_connectivity_results(
    post_contingency_results: patpl.LazyFrame[PostContingencyResultPolars],
) -> patpl.LazyFrame[ConnectivityResultSchemaPolars]:
    """Build the connectivity table from the elements powsybl disconnected for each contingency.

    The disconnected elements are the outaged elements, the elements tripped to isolate them and the elements of any
    island cut off. Powsybl has no outage groups and does not split them into islands, so the outage group id is the
    contingency id. Contingencies without a powsybl result, e.g. propagated outages without impact, have no rows.

    Parameters
    ----------
    post_contingency_results : patpl.LazyFrame[PostContingencyResultPolars]
        The post contingency results, see get_post_contingency_results.

    Returns
    -------
    patpl.LazyFrame[ConnectivityResultSchemaPolars]
        One row per contingency and disconnected element.
    """
    return (
        post_contingency_results.select(
            pl.col("contingency_id").alias("contingency"),
            pl.col("disconnected_elements").list.sort().alias("element"),
            pl.col("contingency_id").alias("outage_group_id"),
        )
        .explode("element")
        .drop_nulls("element")
    )
