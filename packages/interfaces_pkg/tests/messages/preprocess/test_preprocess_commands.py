# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path

import pytest
from beartype.typing import Callable
from pydantic import ValidationError
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    BaseImporterParameters,
    CgmesImporterParameters,
    Command,
    DoubleLimits,
    ImporterParameters,
    LimitAdjustmentParameters,
    PreprocessParameters,
    ShutdownCommand,
    StartPreprocessingCommand,
    Trafo3wLegMonitoring,
)


def get_unwrapped_function(func: Callable) -> Callable:
    """Utility function to get the original function from a beartype and jaxtyping decorated function, by unwrapping all layers of decoration.

    Parameters
    ----------
    func : Callable
        The decorated function.

    Returns
    -------
     Callable
         The original function, with all layers of decoration removed."""
    while hasattr(func, "__wrapped__"):
        func = func.__wrapped__
    return func


def test_limit_adjustment_parameters():
    params = LimitAdjustmentParameters(
        n_0_factor=1.2,
        n_1_factor=1.4,
        n_0_min_increase=0.05,
        n_1_min_increase=0.05,
    )
    assert params.n_0_factor == 1.2
    assert params.n_1_factor == 1.4
    assert params.n_0_min_increase == 0.05
    assert params.n_1_min_increase == 0.05

    n0_params = params.get_parameters_for_case("n_0")
    assert n0_params == (1.2, 0.05)

    n1_params = params.get_parameters_for_case("n_1")
    assert n1_params == (1.4, 0.05)

    with pytest.raises(ValueError):
        get_unwrapped_function(params.get_parameters_for_case)(params, "invalid_case")

    with pytest.raises(ValidationError):
        LimitAdjustmentParameters(
            n_0_factor=-1.2,
            n_1_factor=1.4,
            n_0_min_increase=0.05,
            n_1_min_increase=0.05,
        )

    assert params.model_dump_json() is not None


def test_double_limits_rejects_unknown_field_when_extra_given() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        DoubleLimits(lower=0.9, unknown_margin=0.1)


def test_base_importer_parameters():
    params = BaseImporterParameters(
        area_settings=AreaSettings(
            control_area=["BE", "D2"],
            view_area=["LU", "D4"],
            nminus1_area=["FR", "D8"],
            cutoff_voltage=220,
        ),
        data_folder=Path("/some/path"),
        data_type="cgmes",
        grid_model_file=Path("/some/grid/model.zip"),
    )
    assert params.area_settings.control_area == ["BE", "D2"]
    assert params.area_settings.view_area == ["LU", "D4"]
    assert params.area_settings.nminus1_area == ["FR", "D8"]
    assert params.area_settings.cutoff_voltage == 220
    assert params.data_folder == Path("/some/path")
    assert params.data_type == "cgmes"
    assert params.grid_model_file == Path("/some/grid/model.zip")
    assert params.area_settings.dso_trafo_weight == 1.0
    assert params.area_settings.border_line_weight == 1.0

    assert params.model_dump_json() is not None

    params2 = BaseImporterParameters.model_validate_json(params.model_dump_json())
    assert params == params2
    assert params.area_settings == params2.area_settings

    with pytest.raises(ValidationError):
        params = BaseImporterParameters(
            area_settings=AreaSettings(
                control_area=["D1", "D2"],
                view_area=["D3", "D4"],
                nminus1_area=["D5", "D6"],
                cutoff_voltage=220,
            ),
            data_folder=Path("/some/path"),
            grid_model_file=Path("/some/grid/model.zip"),
            data_type="Not a valid type",
        )

    limit_params = LimitAdjustmentParameters(
        n_0_factor=1.2,
        n_1_factor=1.4,
        n_0_min_increase=0.05,
        n_1_min_increase=0.05,
    )

    params = BaseImporterParameters(
        area_settings=AreaSettings(
            control_area=["BE", "D2"],
            view_area=["LU", "D4"],
            nminus1_area=["FR", "D8"],
            cutoff_voltage=220,
            dso_trafo_weight=2.0,
            border_line_weight=2.0,
            dso_trafo_factors=limit_params,
            border_line_factors=limit_params,
        ),
        data_folder=Path("/some/path"),
        data_type="cgmes",
        grid_model_file=Path("/some/grid/model.zip"),
    )
    assert params.area_settings.dso_trafo_weight == 2.0
    assert params.area_settings.border_line_weight == 2.0


def test_importer_parameters_reject_former_nminus1_definition_file_name() -> None:
    """A command with the former field name fails instead of silently falling back to the mask-derived definition."""
    with pytest.raises(ValidationError, match="renamed to input_nminus1_definition_file"):
        CgmesImporterParameters(
            data_folder=Path("/some/path"),
            grid_model_file=Path("/some/grid/model.zip"),
            nminus1_definition_file=Path("/some/input_nminus1_definition.json"),
        )


def test_cgmes_import_parameter():
    params = CgmesImporterParameters(
        data_folder=Path("/some/path"),
        grid_model_file=Path("/some/cgmes/model.zip"),
    )
    assert params.area_settings.control_area == ["BE"]
    assert params.area_settings.view_area == ["BE", "LU", "D4", "D2", "NL", "FR"]
    assert params.area_settings.nminus1_area == ["BE"]
    assert params.area_settings.cutoff_voltage == 220
    assert params.data_folder == Path("/some/path")
    assert params.grid_model_file == Path("/some/cgmes/model.zip")
    assert params.data_type == "cgmes"


def test_importer_parameters_security_analysis_settings():
    params = CgmesImporterParameters(data_folder=Path("/some/path"), grid_model_file=Path("/some/cgmes/model.zip"))
    assert params.n_contingency_worker == 8
    assert params.contingency_batch_size is None

    params = params.model_copy(update={"n_contingency_worker": 2, "contingency_batch_size": 100})
    assert CgmesImporterParameters.model_validate_json(params.model_dump_json()) == params

    for invalid in ({"n_contingency_worker": 0}, {"contingency_batch_size": 0}, {"contingency_batch_size": -1}):
        with pytest.raises(ValidationError):
            CgmesImporterParameters(data_folder=Path("/some/path"), grid_model_file=Path("/some/cgmes/model.zip"), **invalid)


def test_preprocess_parameters_ignore_removed_initial_loadflow_settings():
    params = PreprocessParameters.model_validate(
        {"initial_loadflow_processes": 4, "initial_loadflow_contingency_batch_size": 100}
    )

    assert params == PreprocessParameters()


def test_start_preprocessing_command():
    importer_params = CgmesImporterParameters(data_folder=Path("/some/path"), grid_model_file=Path("/some/cgmes/model.zip"))
    preprocess_params = PreprocessParameters(compute_branch_actions=True)
    command = StartPreprocessingCommand(
        importer_parameters=importer_params, preprocess_parameters=preprocess_params, preprocess_id="test_id"
    )
    assert command.importer_parameters == importer_params
    assert command.preprocess_parameters == preprocess_params
    assert command.preprocess_id == "test_id"


def test_start_preprocessing_command_rejects_ucte_data_type() -> None:
    with pytest.raises(ValidationError, match="data_type"):
        StartPreprocessingCommand.model_validate(
            {
                "importer_parameters": {
                    "data_folder": "/some/path",
                    "grid_model_file": "/some/ucte/file.uct",
                    "data_type": "ucte",
                },
                "preprocess_id": "test_id",
            }
        )


def test_importer_parameters_warn_ignore_list_file_deprecated_when_given() -> None:
    with pytest.warns(DeprecationWarning, match="ignore_list_file is deprecated and ignored"):
        parameters = ImporterParameters(
            data_folder=Path("/some/path"),
            grid_model_file=Path("/some/grid.xiidm"),
            area_settings=AreaSettings(control_area=["BE"], view_area=["BE"], nminus1_area=["BE"]),
            ignore_list_file=Path("/some/ignore_list.csv"),
        )

    assert parameters.ignore_list_file == Path("/some/ignore_list.csv")


def test_shutdown_command():
    command = ShutdownCommand(exit_code=0)
    assert command.exit_code == 0

    command = ShutdownCommand()
    assert command.exit_code == 0


def test_command_wrapper():
    start_command = StartPreprocessingCommand(
        importer_parameters=CgmesImporterParameters(
            data_folder=Path("/some/path"), grid_model_file=Path("/some/cgmes/model.zip")
        ),
        preprocess_parameters=PreprocessParameters(),
        preprocess_id="test_id",
    )
    command = Command(command=start_command)
    assert command.command == start_command

    shutdown_command = ShutdownCommand(exit_code=1)
    command = Command(command=shutdown_command)
    assert command.command == shutdown_command


@pytest.mark.parametrize("leg_monitoring", list(Trafo3wLegMonitoring))
def test_importer_parameters_trafo3w_leg_monitoring_defaults_to_all_legs_and_round_trips(
    leg_monitoring: Trafo3wLegMonitoring,
) -> None:
    params = CgmesImporterParameters(data_folder=Path("/some/path"), grid_model_file=Path("/some/grid/model.zip"))
    assert params.trafo3w_leg_monitoring == Trafo3wLegMonitoring.ALL_LEGS

    configured = params.model_copy(update={"trafo3w_leg_monitoring": leg_monitoring})
    assert f'"trafo3w_leg_monitoring":"{leg_monitoring.value}"' in configured.model_dump_json()
    assert CgmesImporterParameters.model_validate_json(configured.model_dump_json()).trafo3w_leg_monitoring == leg_monitoring


def _importer_parameters_dict(**extra: object) -> dict:
    return {
        "data_folder": "/some/path",
        "grid_model_file": "/some/grid/model.xiidm",
        "area_settings": {"control_area": ["1"], "view_area": ["LU"], "nminus1_area": ["D8"]},
        **extra,
    }


def test_area_settings_accepts_iso_ucte_and_entsoe_codes_when_mixed() -> None:
    area_settings = AreaSettings(control_area=["D8", "B", "LU"], view_area=["D8", "DE"], nminus1_area=[""])

    assert area_settings.control_area == ["D8", "B", "LU"]
    assert area_settings.view_area == ["D8", "DE"]


@pytest.mark.parametrize("code", ["D6", "X", "S3", "BEL"])
def test_area_settings_rejects_code_when_it_matches_no_substation_attribute(code: str) -> None:
    with pytest.raises(ValidationError):
        AreaSettings(control_area=[code], view_area=[], nminus1_area=[])


def test_importer_parameters_need_area_settings_when_constructed() -> None:
    with pytest.raises(ValidationError, match="area_settings"):
        ImporterParameters(data_folder=Path("/some/path"), grid_model_file=Path("/some/grid/model.xiidm"))


def test_importer_parameters_have_no_data_type_when_constructed() -> None:
    params = ImporterParameters.model_validate(_importer_parameters_dict())

    assert params.data_type is None
    assert params.area_settings.control_area == ["1"]


def test_cgmes_importer_parameters_warn_when_constructed() -> None:
    with pytest.warns(DeprecationWarning, match="CgmesImporterParameters is deprecated"):
        params = CgmesImporterParameters(data_folder=Path("/some/path"), grid_model_file=Path("/some/grid/model.zip"))

    assert isinstance(params, ImporterParameters)


def test_start_preprocessing_command_validates_importer_parameters_when_data_type_missing() -> None:
    command = StartPreprocessingCommand.model_validate(
        {"importer_parameters": _importer_parameters_dict(), "preprocess_id": "test_id"}
    )

    assert type(command.importer_parameters) is ImporterParameters


def test_start_preprocessing_command_keeps_former_cgmes_default_areas_when_data_type_cgmes() -> None:
    raw_parameters = {"data_folder": "/some/path", "grid_model_file": "/some/grid/model.zip", "data_type": "cgmes"}

    with pytest.warns(DeprecationWarning):
        command = StartPreprocessingCommand.model_validate({"importer_parameters": raw_parameters, "preprocess_id": "x"})

    assert type(command.importer_parameters) is CgmesImporterParameters
    assert command.importer_parameters.area_settings.control_area == ["BE"]


def test_start_preprocessing_command_round_trips_importer_parameters_when_serialized() -> None:
    command = StartPreprocessingCommand.model_validate(
        {"importer_parameters": _importer_parameters_dict(), "preprocess_id": "test_id"}
    )

    assert StartPreprocessingCommand.model_validate_json(command.model_dump_json()) == command
