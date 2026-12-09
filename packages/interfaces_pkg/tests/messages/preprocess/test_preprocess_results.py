# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path

import pytest
from pydantic import ValidationError
from toop_engine_interfaces.messages.lf_service.stored_loadflow_reference import StoredLoadflowReference
from toop_engine_interfaces.messages.preprocess.preprocess_results import (
    DynamicInformationStats,
    ErrorResult,
    ImportResult,
    NoOptimizationRequiredResult,
    PreprocessingStartedResult,
    PreprocessingSuccessResult,
    Result,
)


def test_ucte_import_result_defaults(tmp_path):
    tmp_path = Path(tmp_path)
    result = ImportResult(data_folder=tmp_path)
    assert isinstance(result, ImportResult)
    assert result.data_folder == tmp_path


@pytest.mark.parametrize("grid_type", ["power_factory", "hybrid"])
def test_import_result_rejects_grid_types_without_a_powsybl_import(tmp_path: Path, grid_type: str) -> None:
    with pytest.raises(ValidationError, match="grid_type"):
        ImportResult(data_folder=tmp_path, grid_type=grid_type)


def test_dynamic_information_stats_defaults():
    result = DynamicInformationStats()
    assert isinstance(result, DynamicInformationStats)


def test_preprocessing_success_result_defaults(tmp_path):
    result = PreprocessingSuccessResult(
        data_folder=tmp_path,
        static_information_stats=DynamicInformationStats(),
        initial_loadflow=StoredLoadflowReference(relative_path="does/not/exist"),
        initial_metrics={"max_flow_artificial_limit_n_1": 1.5, "overload_energy_artificial_limit_n_1": 2.0},
        importer_results=ImportResult(data_folder=tmp_path),
    )
    assert isinstance(result, PreprocessingSuccessResult)
    assert result.data_folder == tmp_path
    assert isinstance(result.static_information_stats, DynamicInformationStats)
    assert isinstance(result.importer_results, ImportResult)


def test_preprocessing_started_result_defaults():
    result = PreprocessingStartedResult()
    assert isinstance(result, PreprocessingStartedResult)
    assert result.result_type == "preprocessing_started"


def test_error_result_defaults():
    result = ErrorResult(error="An error occurred")
    assert isinstance(result, ErrorResult)
    assert result.error == "An error occurred"
    assert result.result_type == "error"
    with pytest.raises(ValidationError):
        ErrorResult(error=123)


def test_result():
    error_result = ErrorResult(error="Test error")
    result = Result(preprocess_id="id123", runtime=1.23, result=error_result)
    assert isinstance(result, Result)
    assert isinstance(result.result, ErrorResult)
    assert result.result.error == "Test error"


def test_result_with_preprocessing_started_result():
    started_result = PreprocessingStartedResult()
    result = Result(preprocess_id="id456", runtime=0.0, result=started_result)
    assert isinstance(result, Result)
    assert isinstance(result.result, PreprocessingStartedResult)
    assert result.result.result_type == "preprocessing_started"

    with pytest.raises(ValidationError):
        Result(preprocess_id="id", runtime=-1, result=PreprocessingStartedResult())


def test_result_with_no_optimization_required_result(tmp_path) -> None:
    """The importer no-optimization result is discriminated and serializable."""
    result = Result(
        preprocess_id="id789",
        runtime=1.0,
        result=NoOptimizationRequiredResult(
            data_folder=tmp_path,
            importer_results=ImportResult(data_folder=tmp_path, optimization_required=False),
        ),
    )

    parsed = Result.model_validate_json(result.model_dump_json())
    assert isinstance(parsed.result, NoOptimizationRequiredResult)
    assert not parsed.result.importer_results.optimization_required
