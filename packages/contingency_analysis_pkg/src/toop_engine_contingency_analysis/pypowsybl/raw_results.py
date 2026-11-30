# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Raw security analysis results, completed where OpenLoadFlow reports nothing.

OpenLoadFlow solves a contingency in every synchronous component it impacts and reports only those: a component the
contingency does not change has no rows, and a contingency that changes nothing at all has no result. Both are in
their base case state, so the helpers here copy the base case rows on the raw result frames (the frames of
``get_ca_bus_results`` and friends). The rest of the result processing does not need to know where a row came from.

The slack of a security analysis is chosen here too, see ``resolve_slack_buses``.
"""

from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field

import pandas as pd
import polars as pl
import pypowsybl
import structlog
from pypowsybl.network import Network

logger = structlog.get_logger(__name__)

# The contingency id powsybl gives the pre-contingency rows of a security analysis
BASECASE_IN_RESULT = ""

BUS_RESULT_SCHEMA = {
    "contingency_id": pl.String,
    "operator_strategy_id": pl.String,
    "voltage_level_id": pl.String,
    "bus_id": pl.String,
    "v_mag": pl.Float64,
    "v_angle": pl.Float64,
}
BRANCH_RESULT_SCHEMA = {
    "contingency_id": pl.String,
    "operator_strategy_id": pl.String,
    "branch_id": pl.String,
    "p1": pl.Float64,
    "q1": pl.Float64,
    "i1": pl.Float64,
    "p2": pl.Float64,
    "q2": pl.Float64,
    "i2": pl.Float64,
    "flow_transfer": pl.Float64,
}
THREE_WINDINGS_RESULT_SCHEMA = {
    "contingency_id": pl.String,
    "transformer_id": pl.String,
    "p1": pl.Float64,
    "q1": pl.Float64,
    "i1": pl.Float64,
    "p2": pl.Float64,
    "q2": pl.Float64,
    "i2": pl.Float64,
    "p3": pl.Float64,
    "q3": pl.Float64,
    "i3": pl.Float64,
}


@dataclass
class RawSecurityResults:
    """The raw result frames of a security analysis: one row per contingency and bus, branch or 3w transformer."""

    bus_results: pl.LazyFrame
    branch_results: pl.LazyFrame
    three_windings_transformer_results: pl.LazyFrame


@dataclass
class SynchronousComponents:
    """The synchronous components of a network, by the ids a security analysis reports and takes as contingencies.

    Powsybl numbers the components by size, 0 is the main one. Disconnected elements are not in the maps.
    """

    bus: dict[str, int]
    """Busbar section and bus breaker bus id -> component: the ids bus results come with."""
    branch: dict[str, int]
    three_windings_transformer: dict[str, int]
    element: dict[str, frozenset[int]] = field(default_factory=dict)
    """Any id a contingency can hold -> the components its outage changes.

    A branch, transformer, injection, busbar section or bus breaker bus changes its own component, an HVDC line the
    ones of its converter stations and a tie line the ones of its dangling lines. A retained switch changes the
    components of its two sides, any other switch every component of its voltage level."""

    def touched_by(self, element_ids: Collection[str]) -> frozenset[int]:
        """Return the components the outage of *element_ids* changes."""
        return frozenset().union(*(self.element.get(element, frozenset()) for element in element_ids))

    def bus_frame(self) -> pl.LazyFrame:
        """Return the component of every bus result id, as ``bus_id`` and ``synchronous_component``."""
        return pl.LazyFrame(
            {"bus_id": list(self.bus), "synchronous_component": list(self.bus.values())},
            schema={"bus_id": pl.String, "synchronous_component": pl.Int64},
        )


def _conform(frame: pl.LazyFrame, schema: Mapping[str, pl.DataType]) -> pl.LazyFrame:
    names = frame.collect_schema().names()
    return frame.select(
        [
            pl.col(name).cast(dtype) if name in names else pl.lit(None, dtype=dtype).alias(name)
            for name, dtype in schema.items()
        ]
    )


def conform_raw_results(raw: RawSecurityResults) -> RawSecurityResults:
    """Give the raw frames exactly the canonical columns and dtypes.

    An empty powsybl result comes with null-typed id columns, which cannot be concatenated with filled ones.
    """
    return RawSecurityResults(
        _conform(raw.bus_results, BUS_RESULT_SCHEMA),
        _conform(raw.branch_results, BRANCH_RESULT_SCHEMA),
        _conform(raw.three_windings_transformer_results, THREE_WINDINGS_RESULT_SCHEMA),
    )


def _copy_basecase_rows(
    frame: pl.LazyFrame,
    id_column: str,
    targets: pl.LazyFrame,
    element_components: Mapping[str, int] | None = None,
    own_voltage_levels: Mapping[str, Collection[str]] | None = None,
) -> pl.LazyFrame:
    """Append the base case rows of *frame* once more for every row of *targets*.

    *targets* has a ``contingency_id`` column. With *element_components* it also has ``synchronous_component``, and a
    contingency gets only the rows of the elements in its components. A row the contingency has already stands.
    With *own_voltage_levels* (bus results only), a voltage level in it is copied to the contingencies it is given
    for and to no other.
    """
    columns = frame.collect_schema().names()
    base = frame.filter(pl.col("contingency_id") == BASECASE_IN_RESULT).drop("contingency_id")
    if element_components is None:
        copies = base.join(targets, how="cross")
    else:
        component_of = pl.LazyFrame(
            {id_column: list(element_components), "synchronous_component": list(element_components.values())},
            schema={id_column: pl.String, "synchronous_component": pl.Int64},
        )
        copies = base.join(component_of, on=id_column, how="inner").join(targets, on="synchronous_component", how="inner")
    if own_voltage_levels:
        pairs = [(contingency_id, level) for contingency_id, levels in own_voltage_levels.items() for level in levels]
        asked_for = pl.LazyFrame(pairs, schema={"contingency_id": pl.String, "voltage_level_id": pl.String}, orient="row")
        of_single_contingencies = pl.col("voltage_level_id").is_in(sorted({level for _, level in pairs}))
        copies = pl.concat(
            [
                copies.filter(~of_single_contingencies).select(columns),
                copies.filter(of_single_contingencies)
                .select(columns)
                .join(asked_for, on=["contingency_id", "voltage_level_id"], how="semi"),
            ]
        )
    reported = frame.select("contingency_id", id_column)
    return pl.concat([frame, copies.select(columns).join(reported, on=["contingency_id", id_column], how="anti")])


def copy_basecase_rows(
    raw: RawSecurityResults,
    contingency_ids: Collection[str],
    own_voltage_levels: Mapping[str, Collection[str]] | None = None,
) -> RawSecurityResults:
    """Give each of *contingency_ids* the base case rows, which is what a contingency without impact needs.

    Parameters
    ----------
    raw : RawSecurityResults
        Conformed raw results holding the base case rows (contingency id ``""``).
    contingency_ids : Collection[str]
        The contingencies to give the base case rows.
    own_voltage_levels : Mapping[str, Collection[str]] | None
        Contingency id to the voltage levels whose buses are reported in that contingency only. The base case holds
        them for all of these contingencies; a contingency gets only its own.

    Returns
    -------
    RawSecurityResults
        *raw* with the copies appended.
    """
    if not contingency_ids:
        return raw
    targets = pl.LazyFrame({"contingency_id": list(contingency_ids)}, schema={"contingency_id": pl.String})
    return RawSecurityResults(
        _copy_basecase_rows(raw.bus_results, "bus_id", targets, own_voltage_levels=own_voltage_levels),
        _copy_basecase_rows(raw.branch_results, "branch_id", targets),
        _copy_basecase_rows(raw.three_windings_transformer_results, "transformer_id", targets),
    )


def fill_untouched_components(
    raw: RawSecurityResults,
    contingencies: Mapping[str, Sequence[str]],
    components: SynchronousComponents,
    own_voltage_levels: Mapping[str, Collection[str]] | None = None,
) -> RawSecurityResults:
    """Give each contingency the base case rows of the synchronous components it does not change.

    OpenLoadFlow reports a contingency only in the components it impacts. In the others nothing changes, so their
    base case rows are their post-contingency rows. A component the contingency has an element in is left as
    reported: what is missing there was lost with the contingency. So is a row the analysis reports for a component
    the contingency has no element in, e.g. behind an HVDC link.

    Parameters
    ----------
    raw : RawSecurityResults
        Conformed raw results holding the base case rows (contingency id ``""``). A component the base case does not
        solve has no rows there and so none to copy.
    contingencies : Mapping[str, Sequence[str]]
        The contingencies to fill, as contingency id to the ids of its elements. These are the solved ones: a failed
        contingency has no rows at all.
    components : SynchronousComponents
        The components of the network the analysis ran on.
    own_voltage_levels : Mapping[str, Collection[str]] | None
        Contingency id to the voltage levels whose buses are reported in that contingency only. The base case holds
        them for all of these contingencies; a contingency gets only its own.

    Returns
    -------
    RawSecurityResults
        *raw* with the copies appended.
    """
    all_components = {*components.bus.values(), *components.branch.values(), *components.three_windings_transformer.values()}
    untouched = [
        (contingency_id, component)
        for contingency_id, elements in contingencies.items()
        for component in sorted(all_components - components.touched_by(elements))
    ]
    if not untouched:
        return raw
    targets = pl.LazyFrame(untouched, schema={"contingency_id": pl.String, "synchronous_component": pl.Int64}, orient="row")
    return RawSecurityResults(
        _copy_basecase_rows(raw.bus_results, "bus_id", targets, components.bus, own_voltage_levels),
        _copy_basecase_rows(raw.branch_results, "branch_id", targets, components.branch),
        _copy_basecase_rows(
            raw.three_windings_transformer_results, "transformer_id", targets, components.three_windings_transformer
        ),
    )


def get_synchronous_components(net: Network) -> SynchronousComponents:
    """Read the synchronous components of the working variant, see ``SynchronousComponents``."""
    buses = net.get_buses(attributes=["synchronous_component", "voltage_level_id"])
    component_of_bus = buses["synchronous_component"]

    def first_side(frame: pd.DataFrame) -> dict[str, int]:
        """Return the component of the first bus column that is on a bus."""
        components = frame.apply(lambda bus_ids: bus_ids.map(component_of_bus)).bfill(axis=1).iloc[:, 0].dropna()
        return {str(key): int(value) for key, value in components.items()}

    bus = {
        **first_side(net.get_bus_breaker_view_buses(attributes=["bus_id"])),
        **first_side(net.get_busbar_sections(attributes=["bus_id"])),
    }
    branch = first_side(net.get_branches(attributes=["bus1_id", "bus2_id"]))
    three_windings = first_side(net.get_3_windings_transformers(attributes=["bus1_id", "bus2_id", "bus3_id"]))
    injection = first_side(net.get_injections(attributes=["bus_id"]))

    voltage_level: dict[str, set[int]] = {}
    for voltage_level_id, component in zip(buses["voltage_level_id"], component_of_bus, strict=True):
        voltage_level.setdefault(str(voltage_level_id), set()).add(int(component))
    switches = net.get_switches(attributes=["voltage_level_id", "bus_breaker_bus1_id", "bus_breaker_bus2_id"])
    switch: dict[str, frozenset[int]] = {}
    for switch_id, level, *sides in switches.itertuples(name=None):
        # The two sides of a switch that is not retained are one bus breaker bus, which the switch frame does not name
        on_a_bus = frozenset(bus[side] for side in sides if side in bus)
        switch[str(switch_id)] = on_a_bus or frozenset(voltage_level.get(str(level), ()))

    def of_parts(frame: pd.DataFrame) -> dict[str, frozenset[int]]:
        """Return the components of the injections that stand for an element that is no connectable itself."""
        return {
            str(key): frozenset(injection[part] for part in row if part in injection)
            for key, row in zip(frame.index, frame.to_numpy(), strict=True)
        }

    element = {
        **switch,
        **of_parts(net.get_hvdc_lines(attributes=["converter_station1_id", "converter_station2_id"])),
        **of_parts(net.get_tie_lines(attributes=["dangling_line1_id", "dangling_line2_id"])),
        **{key: frozenset({value}) for own in (injection, bus, three_windings, branch) for key, value in own.items()},
    }
    return SynchronousComponents(bus, branch, three_windings, element)


def resolve_slack_buses(net: Network, slack_ids: Sequence[str]) -> list[str]:
    """Bus view ids for slack ids on the working variant.

    An injection id (e.g. the slack generator) stands for the bus it is connected to and a bus breaker bus for the bus
    it is part of; a bus view id stands for itself. OpenLoadFlow builds its buses from the network before it applies
    a contingency, so these are the ids a security analysis selects its slack by, whatever its contingencies switch.
    Disconnected injections and ids that are none of these are left out, with a warning.
    """
    injection_buses = net.get_injections(attributes=["bus_id"])["bus_id"]
    bus_breaker_buses = net.get_bus_breaker_view_buses(attributes=["bus_id"])["bus_id"]
    bus_ids = set(net.get_buses(attributes=[]).index)
    resolved, unresolved = [], []
    for slack_id in slack_ids:
        if slack_id in injection_buses.index:
            bus_id = injection_buses[slack_id]
        elif slack_id in bus_breaker_buses.index:
            bus_id = bus_breaker_buses[slack_id]
        else:
            bus_id = slack_id if slack_id in bus_ids else ""
        if isinstance(bus_id, str) and bus_id:
            resolved.append(bus_id)
        else:
            unresolved.append(slack_id)
    if unresolved:
        # Without a slack to name the load flow parameters decide, which is not what was asked for
        logger.warning("powsybl_slack_override_not_connected", slack_ids=unresolved)
    return list(dict.fromkeys(resolved))


def with_slack_buses(
    lf_params: pypowsybl.loadflow.Parameters, slack_bus_ids: Sequence[str]
) -> pypowsybl.loadflow.Parameters:
    """Copy *lf_params* to select the given buses as slack, by name; without buses the copy is unchanged."""
    params = deepcopy(lf_params)
    if slack_bus_ids:
        # A slack terminal stored in the network would take precedence over the names
        params.read_slack_bus = False
        provider = dict(params.provider_parameters or {})
        provider.update({"slackBusSelectionMode": "NAME", "slackBusesIds": ",".join(slack_bus_ids)})
        params.provider_parameters = provider
    return params
