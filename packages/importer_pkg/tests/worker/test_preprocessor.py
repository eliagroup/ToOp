# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fsspec.implementations.local import LocalFileSystem
from toop_engine_importer.pypowsybl_import import preprocessing
from toop_engine_importer.pypowsybl_import.preprocessing import ImportedGridModel
from toop_engine_importer.worker import preprocessor
from toop_engine_importer.worker.preprocessor import _determine_optimization_required
from toop_engine_interfaces.loadflow_results_polars import LoadflowResultsPolars
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    CgmesImporterParameters,
    PreprocessParameters,
    StartPreprocessingCommand,
)
from toop_engine_interfaces.messages.preprocess.preprocess_results import (
    ImportResult,
    NoOptimizationRequiredResult,
)
from toop_engine_interfaces.status_update import empty_status_update_fn

ASSET_TOPOLOGY_RUNTIME_STATE_PATH = Path("initial_topology/asset_topology_runtime_state.json")
ASSET_TOPOLOGY_RUNTIME_PATH = Path("initial_topology/asset_topology_runtime.json")


def test_run_preprocessing_marks_optimization_not_required(
    cgmes_importer_parameters: CgmesImporterParameters,
) -> None:
    """Persist the importer overload decision and skip the DC preprocessing."""
    start_command = StartPreprocessingCommand(
        importer_parameters=cgmes_importer_parameters,
        preprocess_parameters=PreprocessParameters(minimum_initial_ac_overload_current=0.0),
        preprocess_id="test_ID",
    )
    import_result = ImportResult(
        data_folder=cgmes_importer_parameters.data_folder,
        overload_current_artificial_limit_n_0=0.0,
        overload_current_artificial_limit_n_1=0.0,
    )
    imported_grid_model = ImportedGridModel(
        import_result=import_result,
        initial_loadflow=MagicMock(spec=LoadflowResultsPolars),
        initial_metrics={},
    )

    with (
        patch.object(preprocessor.preprocessing, "import_grid_with_security_analysis", return_value=imported_grid_model),
        patch.object(preprocessor, "store_initial_ca_results"),
        patch.object(preprocessor, "preprocess") as preprocess,
    ):
        result = preprocessor.run_preprocessing(
            start_command=start_command,
            unprocessed_gridfile_fs=LocalFileSystem(),
            processed_gridfile_fs=LocalFileSystem(),
            loadflow_result_fs=LocalFileSystem(),
            status_update_fn=empty_status_update_fn,
        )

    assert isinstance(result, NoOptimizationRequiredResult)
    assert not result.importer_results.optimization_required
    preprocess.assert_not_called()


def test_run_preprocessing_raises_if_base_case_does_not_converge(
    cgmes_importer_parameters: CgmesImporterParameters,
) -> None:
    """A diverging base case stops the preprocessing before the initial loadflow is stored."""
    start_command = StartPreprocessingCommand(
        importer_parameters=cgmes_importer_parameters,
        preprocess_id="test_ID",
    )
    with (
        patch.object(
            preprocessor.preprocessing,
            "import_grid_with_security_analysis",
            side_effect=preprocessing.BaseCaseNotConvergedError("The base case loadflow did not converge"),
        ),
        patch.object(preprocessor, "store_initial_ca_results") as store_initial_ca_results,
        pytest.raises(preprocessing.BaseCaseNotConvergedError),
    ):
        preprocessor.run_preprocessing(
            start_command=start_command,
            unprocessed_gridfile_fs=LocalFileSystem(),
            processed_gridfile_fs=LocalFileSystem(),
            loadflow_result_fs=LocalFileSystem(),
            status_update_fn=empty_status_update_fn,
        )

    store_initial_ca_results.assert_not_called()


def test_determine_optimization_required() -> None:
    """Only complete AC metrics at or below the configured threshold skip optimization."""
    below_threshold = ImportResult(
        data_folder=Path("grid"),
        overload_current_artificial_limit_n_0=0.0,
        overload_current_artificial_limit_n_1=0.0,
    )
    above_threshold = below_threshold.model_copy(update={"overload_current_artificial_limit_n_1": 1.0})
    missing_metric = below_threshold.model_copy(update={"overload_current_artificial_limit_n_1": None})

    assert not _determine_optimization_required(below_threshold, minimum_initial_ac_overload_current=0.0)
    assert _determine_optimization_required(below_threshold, minimum_initial_ac_overload_current=None)
    assert _determine_optimization_required(above_threshold, minimum_initial_ac_overload_current=0.0)
    assert _determine_optimization_required(missing_metric, minimum_initial_ac_overload_current=0.0)
