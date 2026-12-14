# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import pandas as pd
import pytest
from pydantic import ValidationError
from toop_engine_interfaces.node_breaker_update import (
    ChangeOrigin,
    NodeBreakerUpdate,
    SwitchRole,
    get_topology_size_metrics,
    merge_node_breaker_updates,
)


def _metadata(origin: str = "human", action_set_index: int | None = None, metadata_index: int = 0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "metadata_index": [metadata_index],
            "origin": [origin],
            "action_set_index": pd.array([action_set_index], dtype="Int64"),
            "station_name": [None],
            "voltage_level": [None],
        }
    )


def _switch_updates(metadata_index: int = 0, role: str = SwitchRole.ASSET_BUSBAR_DISCONNECTOR) -> pd.DataFrame:
    return pd.DataFrame({"grid_model_id": ["switch-1"], "open": [True], "role": [role], "metadata_index": [metadata_index]})


def _pst_updates(metadata_index: int = 0) -> pd.DataFrame:
    return pd.DataFrame({"grid_model_id": ["pst-1"], "tap": [12], "metadata_index": [metadata_index]})


def test_node_breaker_update_keeps_where_each_change_comes_from() -> None:
    metadata = pd.DataFrame(
        {
            "metadata_index": [0, 1, 2, 3],
            "origin": [ChangeOrigin.LOCAL_ACTION, ChangeOrigin.DISCONNECTION, ChangeOrigin.PST_SETPOINT, ChangeOrigin.HUMAN],
            "action_set_index": pd.array([3, 2, 0, None], dtype="Int64"),
            "station_name": ["Station A", None, None, "Station B"],
            "voltage_level": [380.0, None, None, 220.0],
        }
    )
    switch_updates = pd.DataFrame(
        {
            "grid_model_id": ["coupler", "line-breaker", "hand-edited"],
            "open": [True, True, False],
            "role": [SwitchRole.COUPLER_BREAKER, SwitchRole.ASSET_BREAKER, SwitchRole.ASSET_BUSBAR_DISCONNECTOR],
            "metadata_index": [0, 1, 3],
        }
    )
    pst_updates = pd.DataFrame({"grid_model_id": ["pst-1"], "tap": [12], "metadata_index": [2]})

    update = NodeBreakerUpdate(switch_updates=switch_updates, pst_updates=pst_updates, metadata=metadata)

    changes = pd.concat([update.switch_updates, update.pst_updates])[["grid_model_id", "metadata_index"]]
    origins = changes.merge(update.metadata, on="metadata_index").drop(columns="metadata_index")
    assert origins.astype(object).where(origins.notna(), None).to_dict(orient="records") == [
        {
            "grid_model_id": "coupler",
            "origin": "local_action",
            "action_set_index": 3,
            "station_name": "Station A",
            "voltage_level": 380.0,
        },
        {
            "grid_model_id": "line-breaker",
            "origin": "disconnection",
            "action_set_index": 2,
            "station_name": None,
            "voltage_level": None,
        },
        {
            "grid_model_id": "hand-edited",
            "origin": "human",
            "action_set_index": None,
            "station_name": "Station B",
            "voltage_level": 220.0,
        },
        {
            "grid_model_id": "pst-1",
            "origin": "pst_setpoint",
            "action_set_index": 0,
            "station_name": None,
            "voltage_level": None,
        },
    ]


@pytest.mark.parametrize(
    ("origin", "action_set_index", "reason"),
    [
        ("operator", None, "isin"),
        ("local_action", -1, "greater_than_or_equal_to"),
        ("local_action", None, "action_set_index exactly"),
        ("human", 0, "action_set_index exactly"),
    ],
    ids=["unknown-origin", "negative-action-set-index", "action-without-action-set-index", "human-with-action-set-index"],
)
def test_node_breaker_update_rejects_metadata_when_a_value_is_invalid(
    origin: str, action_set_index: int | None, reason: str
) -> None:
    with pytest.raises(ValidationError, match=reason):
        NodeBreakerUpdate(
            switch_updates=_switch_updates(),
            pst_updates=_pst_updates(),
            metadata=_metadata(origin=origin, action_set_index=action_set_index),
        )


def test_node_breaker_update_rejects_metadata_when_a_metadata_index_repeats() -> None:
    metadata = pd.concat([_metadata(), _metadata(origin="local_action", action_set_index=1)], ignore_index=True)

    with pytest.raises(ValidationError, match="duplicate"):
        NodeBreakerUpdate(switch_updates=_switch_updates(), pst_updates=_pst_updates(), metadata=metadata)


@pytest.mark.parametrize("table", ["switch_updates", "pst_updates"])
def test_node_breaker_update_rejects_changes_when_a_grid_model_id_repeats(table: str) -> None:
    changes = {"switch_updates": _switch_updates(), "pst_updates": _pst_updates()}
    changes[table] = pd.concat([changes[table], changes[table]], ignore_index=True)

    with pytest.raises(ValidationError, match="grid_model_id' contains duplicate values"):
        NodeBreakerUpdate(**changes, metadata=_metadata())


@pytest.mark.parametrize(
    ("switch_metadata_index", "pst_metadata_index"), [(1, 0), (0, 1)], ids=["switch-update", "pst-update"]
)
def test_node_breaker_update_rejects_changes_when_they_point_to_missing_metadata(
    switch_metadata_index: int, pst_metadata_index: int
) -> None:
    with pytest.raises(ValidationError, match="metadata index 1"):
        NodeBreakerUpdate(
            switch_updates=_switch_updates(metadata_index=switch_metadata_index),
            pst_updates=_pst_updates(metadata_index=pst_metadata_index),
            metadata=_metadata(),
        )


def test_node_breaker_update_rejects_metadata_when_a_row_has_no_changes() -> None:
    metadata = pd.concat([_metadata(), _metadata(origin="disconnection", action_set_index=4, metadata_index=1)])

    with pytest.raises(ValidationError, match="metadata index 1 has no changes"):
        NodeBreakerUpdate(switch_updates=_switch_updates(), pst_updates=_pst_updates(), metadata=metadata)


@pytest.mark.parametrize("role", ["selector", "coupler", "busbar_disconnector", "breaker"])
def test_node_breaker_update_rejects_switch_updates_when_the_role_is_unknown(role: str) -> None:
    with pytest.raises(ValidationError, match="isin"):
        NodeBreakerUpdate(switch_updates=_switch_updates(role=role), pst_updates=_pst_updates(), metadata=_metadata())


@pytest.mark.parametrize(
    "role",
    [
        "asset_busbar_disconnector",
        "asset_breaker",
        "asset_disconnector",
        "coupler_busbar_disconnector",
        "coupler_breaker",
        "coupler_disconnector",
    ],
)
def test_node_breaker_update_accepts_switch_updates_when_the_role_names_the_bay_and_the_switch_position(
    role: str,
) -> None:
    update = NodeBreakerUpdate(switch_updates=_switch_updates(role=role), pst_updates=_pst_updates(), metadata=_metadata())

    assert update.switch_updates["role"].tolist() == [role]


def test_node_breaker_update_rejects_switch_updates_when_the_role_column_is_missing() -> None:
    with pytest.raises(ValidationError, match="role' not in dataframe"):
        NodeBreakerUpdate(
            switch_updates=_switch_updates().drop(columns="role"), pst_updates=_pst_updates(), metadata=_metadata()
        )


@pytest.mark.parametrize("changes", ["switch_updates", "pst_updates"])
def test_node_breaker_update_rejects_changes_when_the_metadata_index_column_is_missing(changes: str) -> None:
    updates = {"switch_updates": _switch_updates(), "pst_updates": _pst_updates()}
    updates[changes] = updates[changes].drop(columns="metadata_index")

    with pytest.raises(ValidationError, match="metadata_index' not in dataframe"):
        NodeBreakerUpdate(**updates, metadata=_metadata())


def test_node_breaker_update_rejects_pst_updates_when_the_tap_is_not_an_integer() -> None:
    pst_updates = pd.DataFrame({"grid_model_id": ["pst-1"], "tap": ["twelve"], "metadata_index": [0]})

    with pytest.raises(ValidationError, match="'tap'"):
        NodeBreakerUpdate(switch_updates=_switch_updates(), pst_updates=pst_updates, metadata=_metadata())


_ROLE_BY_SWITCH = {"coupler": SwitchRole.COUPLER_BREAKER, "line-breaker": SwitchRole.ASSET_BREAKER}


def _single_row_update(
    origin: str, action_set_index: int | None, open_by_switch: dict[str, bool], tap_by_pst: dict[str, int] | None = None
) -> NodeBreakerUpdate:
    tap_by_pst = tap_by_pst or {}
    return NodeBreakerUpdate(
        switch_updates=pd.DataFrame(
            {
                "grid_model_id": pd.Series(list(open_by_switch), dtype=object),
                "open": pd.Series(list(open_by_switch.values()), dtype=bool),
                "role": pd.Series(
                    [_ROLE_BY_SWITCH.get(switch, SwitchRole.ASSET_BUSBAR_DISCONNECTOR) for switch in open_by_switch],
                    dtype=object,
                ),
                "metadata_index": pd.Series([0] * len(open_by_switch), dtype="int64"),
            }
        ),
        pst_updates=pd.DataFrame(
            {
                "grid_model_id": pd.Series(list(tap_by_pst), dtype=object),
                "tap": pd.Series(list(tap_by_pst.values()), dtype="int64"),
                "metadata_index": pd.Series([0] * len(tap_by_pst), dtype="int64"),
            }
        ),
        metadata=_metadata(origin=origin, action_set_index=action_set_index),
    )


def test_merge_node_breaker_updates_keeps_every_change_with_its_metadata_when_the_changes_are_disjoint() -> None:
    local_action = _single_row_update(ChangeOrigin.LOCAL_ACTION, 3, {"coupler": True})
    disconnection = _single_row_update(ChangeOrigin.DISCONNECTION, 2, {"line-breaker": True})
    pst_setpoint = _single_row_update(ChangeOrigin.PST_SETPOINT, 0, {}, {"pst-1": 12})

    merged = merge_node_breaker_updates([local_action, disconnection, pst_setpoint])

    assert merged.metadata[["metadata_index", "origin", "action_set_index"]].to_dict(orient="records") == [
        {"metadata_index": 0, "origin": "local_action", "action_set_index": 3},
        {"metadata_index": 1, "origin": "disconnection", "action_set_index": 2},
        {"metadata_index": 2, "origin": "pst_setpoint", "action_set_index": 0},
    ]
    assert merged.switch_updates.to_dict(orient="records") == [
        {"grid_model_id": "coupler", "open": True, "role": "coupler_breaker", "metadata_index": 0},
        {"grid_model_id": "line-breaker", "open": True, "role": "asset_breaker", "metadata_index": 1},
    ]
    assert merged.pst_updates.to_dict(orient="records") == [{"grid_model_id": "pst-1", "tap": 12, "metadata_index": 2}]


def test_merge_node_breaker_updates_lets_the_later_update_decide_when_both_change_a_switch_or_pst() -> None:
    first = _single_row_update(ChangeOrigin.HUMAN, None, {"shared": False, "other": True}, {"pst-1": 3})
    second = _single_row_update(ChangeOrigin.HUMAN, None, {"shared": True}, {"pst-1": 7})

    merged = merge_node_breaker_updates([first, second])

    assert merged.switch_updates.to_dict(orient="records") == [
        {"grid_model_id": "other", "open": True, "role": "asset_busbar_disconnector", "metadata_index": 0},
        {"grid_model_id": "shared", "open": True, "role": "asset_busbar_disconnector", "metadata_index": 1},
    ]
    assert merged.pst_updates.to_dict(orient="records") == [{"grid_model_id": "pst-1", "tap": 7, "metadata_index": 1}]


def test_merge_node_breaker_updates_raises_when_a_later_update_takes_all_changes_of_a_metadata_row() -> None:
    local_action = _single_row_update(ChangeOrigin.LOCAL_ACTION, 1, {"shared": False})
    disconnection = _single_row_update(ChangeOrigin.DISCONNECTION, 0, {"shared": True})

    with pytest.raises(ValidationError, match="metadata index 0 has no changes"):
        merge_node_breaker_updates([local_action, disconnection])


def test_get_topology_size_metrics_counts_only_the_asset_busbar_disconnectors_as_switching_distance() -> None:
    update = NodeBreakerUpdate(
        switch_updates=pd.DataFrame(
            {
                "grid_model_id": [
                    "asset-busbar-disconnector-1",
                    "asset-busbar-disconnector-2",
                    "asset-breaker",
                    "asset-disconnector",
                    "coupler-busbar-disconnector",
                    "coupler-breaker",
                    "coupler-disconnector",
                ],
                "open": [True, False, True, True, False, True, True],
                "role": [
                    "asset_busbar_disconnector",
                    "asset_busbar_disconnector",
                    "asset_breaker",
                    "asset_disconnector",
                    "coupler_busbar_disconnector",
                    "coupler_breaker",
                    "coupler_disconnector",
                ],
                "metadata_index": [0, 0, 0, 0, 0, 0, 0],
            }
        ),
        pst_updates=_pst_updates(),
        metadata=_metadata(),
    )

    assert get_topology_size_metrics(update) == {"switching_distance": 2}
