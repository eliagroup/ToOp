# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Loadflow result helpers for polars LazyFrames or DataFrames.

Holds functions to work with the loadflow results interfaces.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from beartype.typing import Callable, Literal, Optional, Sequence, TypeAlias, TypedDict
from fsspec import AbstractFileSystem
from jaxtyping import Bool, Float
from toop_engine_interfaces.loadflow_result_filter import LoadflowResultFilter
from toop_engine_interfaces.loadflow_results import (
    BranchSide,
    ConvergenceStatus,
)
from toop_engine_interfaces.loadflow_results_polars import (
    LIMIT_VIOLATION_FIELDS,
    BranchLimitSchemaPolars,
    BranchResultSchemaPolars,
    CascadeResultSchemaPolars,
    ConnectivityResultSchemaPolars,
    ConvergedSchemaPolars,
    LimitViolationSchemaPolars,
    LoadflowResultsPolars,
    NodeResultSchemaPolars,
    RegulatingElementResultSchemaPolars,
    SppsResultsSchemaPolars,
    SwitchResultsSchemaPolars,
    VADiffResultSchemaPolars,
)
from toop_engine_interfaces.messages.lf_service.stored_loadflow_reference import StoredLoadflowReference
from toop_engine_interfaces.nminus1_definition import GridElement, Nminus1Definition

LimitViolationField: TypeAlias = Literal["branch_violations", "node_violations", "va_diff_violations"]


class LimitViolationFrames(TypedDict):
    """The limit violation frames of LoadflowResultsPolars, one key per entry of LIMIT_VIOLATION_FIELDS."""

    branch_violations: Optional[pl.LazyFrame]
    node_violations: Optional[pl.LazyFrame]
    va_diff_violations: Optional[pl.LazyFrame]


def _limit_violation_frames(get_frame: Callable[[LimitViolationField], Optional[pl.LazyFrame]]) -> LimitViolationFrames:
    """Collect one frame per limit violation field.

    Parameters
    ----------
    get_frame : Callable[[LimitViolationField], Optional[pl.LazyFrame]]
        Returns the frame for a field name, None if there is none.

    Returns
    -------
    LimitViolationFrames
        The frames keyed by their field name in LoadflowResultsPolars.
    """
    return LimitViolationFrames(
        branch_violations=get_frame("branch_violations"),
        node_violations=get_frame("node_violations"),
        va_diff_violations=get_frame("va_diff_violations"),
    )


def _scan_optional_frame(fs: AbstractFileSystem, file_path: str) -> Optional[pl.LazyFrame]:
    """Scan an optional frame written by save_loadflow_results_polars, None if it was not stored.

    Parameters
    ----------
    fs : AbstractFileSystem
        The filesystem to read from.
    file_path : str
        The path of the parquet file.

    Returns
    -------
    Optional[pl.LazyFrame]
        The frame, or None if the file does not exist.
    """
    if not fs.exists(file_path):
        return None
    with fs.open(file_path, "rb") as f:
        return pl.scan_parquet(f)


def save_loadflow_results_polars(
    fs: AbstractFileSystem, file_path: str | Path, loadflows: LoadflowResultsPolars
) -> StoredLoadflowReference:
    """Save loadflow results to a file in hdf5 format.

    Parameters
    ----------
    fs : AbstractFileSystem
        The filesystem to use to save the results. This can be a local filesystem or an object store like S3 or Azure, using
        the fsspec library. For writing to local disk, you should use the DirFilesystem to inject a base path like this:
        ```python
        from fsspec.implementations.local import DirFileSystem
        fs = DirFileSystem(base_path="/path/to/base")
        ```
        Similarly, buckets can be used with the appropriate fsspec filesystem like adbs
    file_path: str | Path
        The file path where to save the results to. This is relative to the base name or bucket defined in the storage
    loadflows : LoadflowResultsPolars
        The loadflow results to save.

    Returns
    -------
    StoredLoadflowReference
        A reference to the stored loadflow results.
    """
    file_path = str(file_path)
    fs.makedirs(file_path, exist_ok=True)
    metadata = {
        "job_id": loadflows.job_id,
        "warnings": loadflows.warnings,
        # Records which rows could have been dropped. None means nothing was filtered.
        "result_filter": loadflows.result_filter.model_dump() if loadflows.result_filter is not None else None,
    }
    with fs.open(file_path + "/metadata.json", "w") as f:
        json.dump(metadata, f)

    for name in ("branch_results", "node_results", "regulating_element_results", "converged", "va_diff_results"):
        frame = getattr(loadflows, name)
        assert frame is not None, f"Cannot save loadflow results without {name}"
        with fs.open(file_path + f"/{name}.parquet", "wb") as f:
            frame.sink_parquet(f)
    for name in (
        "branch_limits",
        "connectivity_result",
        "cascade_results",
        "switch_results",
        "spps_results",
        *LIMIT_VIOLATION_FIELDS,
    ):
        frame = getattr(loadflows, name)
        if frame is not None:
            with fs.open(file_path + f"/{name}.parquet", "wb") as f:
                frame.sink_parquet(f)
        elif fs.exists(file_path + f"/{name}.parquet"):
            # The loader only checks for existence, so a leftover file would be read as this result's frame
            fs.rm(file_path + f"/{name}.parquet")

    return StoredLoadflowReference(
        relative_path=str(file_path),
    )


def load_loadflow_results_polars(
    fs: AbstractFileSystem, reference: StoredLoadflowReference, validate: bool = True
) -> LoadflowResultsPolars:
    """Load loadflow results from a StoredLoadflowReference.

    Parameters
    ----------
    fs: AbstractFileSystem
        The filesystem to use to load the results. This can be a local filesystem or an object store like S3 or Azure, using
        the fsspec library.
    reference: StoredLoadflowReference
        The reference to the stored loadflow results.
    validate: bool
        Whether to validate the loaded results against the schemas defined in the interfaces.
        For dataframes with a lot of data this can take a few seconds.

    Returns
    -------
    LoadflowResults
        The loaded loadflow results.
    """
    file_path = str(reference.relative_path)
    with fs.open(file_path + "/metadata.json", "r") as f:
        metadata = json.load(f)
    job_id = metadata["job_id"]
    warnings = metadata["warnings"]
    # Absent from results stored before the filter existed, which is the same thing as unfiltered.
    stored_filter = metadata.get("result_filter")
    result_filter = LoadflowResultFilter.model_validate(stored_filter) if stored_filter is not None else None

    with fs.open(file_path + "/branch_results.parquet", "rb") as f:
        branch_results = pl.scan_parquet(f)
    branch_limits = _scan_optional_frame(fs, file_path + "/branch_limits.parquet")
    with fs.open(file_path + "/node_results.parquet", "rb") as f:
        node_results = pl.scan_parquet(f)
    with fs.open(file_path + "/regulating_element_results.parquet", "rb") as f:
        regulating_element_results = pl.scan_parquet(f)
    with fs.open(file_path + "/converged.parquet", "rb") as f:
        converged = pl.scan_parquet(f)
    with fs.open(file_path + "/va_diff_results.parquet", "rb") as f:
        va_diff_results = pl.scan_parquet(f)
    cascade_results = _scan_optional_frame(fs, file_path + "/cascade_results.parquet")
    switch_results = _scan_optional_frame(fs, file_path + "/switch_results.parquet")
    spps_results = _scan_optional_frame(fs, file_path + "/spps_results.parquet")
    connectivity_result = _scan_optional_frame(fs, file_path + "/connectivity_result.parquet")
    violations = _limit_violation_frames(lambda name: _scan_optional_frame(fs, file_path + f"/{name}.parquet"))

    if validate:
        return LoadflowResultsPolars(
            job_id=job_id,
            branch_results=BranchResultSchemaPolars.validate(branch_results),
            branch_limits=(BranchLimitSchemaPolars.validate(branch_limits) if branch_limits is not None else None),
            node_results=NodeResultSchemaPolars.validate(node_results),
            regulating_element_results=RegulatingElementResultSchemaPolars.validate(regulating_element_results),
            converged=ConvergedSchemaPolars.validate(converged),
            va_diff_results=VADiffResultSchemaPolars.validate(va_diff_results),
            cascade_results=(CascadeResultSchemaPolars.validate(cascade_results) if cascade_results is not None else None),
            switch_results=(SwitchResultsSchemaPolars.validate(switch_results) if switch_results is not None else None),
            spps_results=(SppsResultsSchemaPolars.validate(spps_results) if spps_results is not None else None),
            connectivity_result=(
                ConnectivityResultSchemaPolars.validate(connectivity_result) if connectivity_result is not None else None
            ),
            **_limit_violation_frames(
                lambda name: LimitViolationSchemaPolars.validate(frame) if (frame := violations[name]) is not None else None
            ),
            warnings=warnings,
            result_filter=result_filter,
        )

    return LoadflowResultsPolars.model_construct(
        job_id=job_id,
        branch_results=branch_results,
        branch_limits=branch_limits,
        node_results=node_results,
        regulating_element_results=regulating_element_results,
        converged=converged,
        va_diff_results=va_diff_results,
        cascade_results=cascade_results,
        switch_results=switch_results,
        spps_results=spps_results,
        connectivity_result=connectivity_result,
        **violations,
        warnings=warnings,
        result_filter=result_filter,
    )


def concatenate_loadflow_results_polars(
    loadflow_results_list: list[LoadflowResultsPolars],
) -> LoadflowResultsPolars:
    """Concatenate the results of the loadflow results.

    Parameters
    ----------
    loadflow_results_list : list
        The list of loadflow results to concatenate

    Returns
    -------
    LoadflowResultsPolars
        The concatenated loadflow results
    """
    assert len(loadflow_results_list) > 0, "The list of loadflow results must not be empty"
    assert all(loadflow_results_list[0].job_id == res.job_id for res in loadflow_results_list), (
        "All loadflow results must have the same job_id"
    )
    # make sure None values are not included in the concatenation
    branch_results_list = [res.branch_results for res in loadflow_results_list if res.branch_results is not None]
    branch_limits_list = [res.branch_limits for res in loadflow_results_list if res.branch_limits is not None]
    node_results_list = [res.node_results for res in loadflow_results_list if res.node_results is not None]
    regulating_element_results_list = [
        res.regulating_element_results for res in loadflow_results_list if res.regulating_element_results is not None
    ]
    converged_list = [res.converged for res in loadflow_results_list if res.converged is not None]
    va_diff_results_list = [res.va_diff_results for res in loadflow_results_list if res.va_diff_results is not None]
    switch_results_list = [res.switch_results for res in loadflow_results_list if res.switch_results is not None]
    spps_results_list = [res.spps_results for res in loadflow_results_list if res.spps_results is not None]
    cascade_results_list = [res.cascade_results for res in loadflow_results_list if res.cascade_results is not None]
    connectivity_result_list = [
        res.connectivity_result for res in loadflow_results_list if res.connectivity_result is not None
    ]

    def concat_violations(name: LimitViolationField) -> Optional[pl.LazyFrame]:
        """Concatenate one limit violation frame of all results, None if no result has it."""
        frames: list[pl.LazyFrame] = [frame for res in loadflow_results_list if (frame := getattr(res, name)) is not None]
        return pl.concat(frames, how="diagonal") if frames else None

    violations = _limit_violation_frames(concat_violations)

    # how="diagonal" aligns by column name, tolerating per-outage column-order differences
    # (e.g. an empty schema-derived frame vs a built one).
    branch_results = pl.concat(branch_results_list, how="diagonal")
    # Every batch of contingencies repeats the limits of the monitored branches
    branch_limits = (
        pl.concat(branch_limits_list, how="diagonal").unique(subset=["timestep", "element", "side", "limit_name"])
        if branch_limits_list
        else None
    )
    node_results = pl.concat(node_results_list, how="diagonal")
    regulating_element_results = pl.concat(regulating_element_results_list, how="diagonal")
    converged = pl.concat(converged_list, how="diagonal")
    va_diff_results = pl.concat(va_diff_results_list, how="diagonal")
    switch_results = pl.concat(switch_results_list, how="diagonal") if switch_results_list else None
    spps_results = pl.concat(spps_results_list, how="diagonal") if spps_results_list else None
    cascade_results = pl.concat(cascade_results_list, how="diagonal") if cascade_results_list else None
    connectivity_result = pl.concat(connectivity_result_list, how="diagonal") if connectivity_result_list else None
    warnings = [warning for lf_results in loadflow_results_list for warning in lf_results.warnings]
    # model_construct: the per-outage frames are eager DataFrames (the field type is LazyFrame);
    # skip validation here and rely on the final schema conversion.
    return LoadflowResultsPolars.model_construct(
        job_id=loadflow_results_list[0].job_id,
        branch_results=branch_results,
        branch_limits=branch_limits,
        node_results=node_results,
        regulating_element_results=regulating_element_results,
        converged=converged,
        va_diff_results=va_diff_results,
        switch_results=switch_results,
        spps_results=spps_results,
        cascade_results=cascade_results,
        connectivity_result=connectivity_result,
        **violations,
        warnings=warnings,
    )


def _filtered(frame: Optional[pl.LazyFrame], condition: pl.Expr) -> Optional[pl.LazyFrame]:
    """Filter a result frame, keeping an absent frame None."""
    return frame.filter(condition) if frame is not None else None


def _filter_limit_violations(loadflow_results: LoadflowResultsPolars, condition: pl.Expr) -> LimitViolationFrames:
    """Filter every limit violation frame of the results, keeping the absent ones None.

    Parameters
    ----------
    loadflow_results : LoadflowResultsPolars
        The loadflow results holding the limit violation frames, see LIMIT_VIOLATION_FIELDS.
    condition : pl.Expr
        The filter condition, applied to each frame that is present.

    Returns
    -------
    LimitViolationFrames
        The filtered frames keyed by their field name in LoadflowResultsPolars, None where the results have no frame.
    """
    return _limit_violation_frames(lambda name: _filtered(getattr(loadflow_results, name), condition))


def select_timestep_polars(loadflow_results: LoadflowResultsPolars, timestep: int) -> LoadflowResultsPolars:
    """Select a single timestep from the loadflow results.

    Parameters
    ----------
    loadflow_results : LoadflowResultsPolars
        The loadflow results to select the timestep from.
    timestep : int
        The timestep to select.

    Returns
    -------
    LoadflowResultsPolars
        The loadflow results for the selected timestep.
    """
    in_timestep = pl.col("timestep") == timestep
    return LoadflowResultsPolars(
        job_id=loadflow_results.job_id,
        branch_results=_filtered(loadflow_results.branch_results, in_timestep),
        branch_limits=_filtered(loadflow_results.branch_limits, in_timestep),
        node_results=_filtered(loadflow_results.node_results, in_timestep),
        regulating_element_results=_filtered(loadflow_results.regulating_element_results, in_timestep),
        converged=_filtered(loadflow_results.converged, in_timestep),
        va_diff_results=_filtered(loadflow_results.va_diff_results, in_timestep),
        cascade_results=_filtered(loadflow_results.cascade_results, in_timestep),
        # The connectivity table has no timestep column, it is kept as it is
        connectivity_result=loadflow_results.connectivity_result,
        **_filter_limit_violations(loadflow_results, in_timestep),
        warnings=loadflow_results.warnings,
    )


def subset_contingencies_polars(loadflow_results: LoadflowResultsPolars, contingencies: list[str]) -> LoadflowResultsPolars:
    """Subset the loadflow results to a list of contingencies.

    Parameters
    ----------
    loadflow_results : LoadflowResultsPolars
        The loadflow results to subset.
    contingencies : list[str]
        The list of contingencies to subset to.

    Returns
    -------
    LoadflowResultsPolars
        The loadflow results for the selected contingencies.
    """
    in_contingencies = pl.col("contingency").is_in(contingencies)
    return LoadflowResultsPolars(
        job_id=loadflow_results.job_id,
        branch_results=_filtered(loadflow_results.branch_results, in_contingencies),
        branch_limits=loadflow_results.branch_limits,
        node_results=_filtered(loadflow_results.node_results, in_contingencies),
        regulating_element_results=_filtered(loadflow_results.regulating_element_results, in_contingencies),
        converged=_filtered(loadflow_results.converged, in_contingencies),
        va_diff_results=_filtered(loadflow_results.va_diff_results, in_contingencies),
        cascade_results=_filtered(loadflow_results.cascade_results, in_contingencies),
        connectivity_result=_filtered(loadflow_results.connectivity_result, in_contingencies),
        **_filter_limit_violations(loadflow_results, in_contingencies),
        warnings=loadflow_results.warnings,
    )


def extract_branch_results_polars(
    branch_results: pl.LazyFrame,
    timestep: int,
    contingencies: list[str],
    monitored_branches: Sequence[GridElement],
    basecase: str,
) -> tuple[Float[np.ndarray, " n_branches_monitored"], Float[np.ndarray, " n_contingencies n_branches_monitored"]]:
    """Extract the branch results for a specific timestep.

    Parameters
    ----------
    branch_results: pl.LazyFrame,
        The branch results dataframe to extract the branch results from.
    timestep : int
        The selected timestep to pull from the loadflow results.
    basecase : str
        The basecase contingency id to use for the N-0 results.
    contingencies : list[str]
        The list of contingencies to extract the results for.
    monitored_branches : list[GridElement]
        The list of monitored branches to extract the results for.
        buses switches etc should not be included here, only branches.

    Returns
    -------
    Float[np.ndarray, " n_contingencies n_branches_monitored"]
        The branch results with the following:
        - shape (n_contingencies, n_branches_monitored)
        - only the p values of the monitored branches at the from-end
        - For three winding transformers, the p values are split into three rows for each side (hv, mv, lv).
    """
    assert basecase not in contingencies, "Basecase contingency should not be in the list of N-k contingencies"
    n_monitored_branches = len(monitored_branches)
    n_contingencies = len(contingencies)
    if (n_monitored_branches == 0) or (n_contingencies == 0 and basecase is None):
        # If there are no monitored branches, return empty arrays
        return (
            np.full((n_monitored_branches,), np.nan, dtype=float),
            np.full((n_contingencies, n_monitored_branches), np.nan, dtype=float),
        )
    # Get the branch results for the given job_id and timestep
    three_winding_side_dict = {
        "trafo3w_hv": BranchSide.ONE.value,
        "trafo3w_mv": BranchSide.TWO.value,
        "trafo3w_lv": BranchSide.THREE.value,
    }
    all_cases = [basecase, *contingencies]

    normal_branches_ids = [elem.id for elem in monitored_branches if elem.type not in three_winding_side_dict]

    timestep_df = branch_results.select(pl.col("timestep").unique())
    contingency_df = timestep_df.join(pl.LazyFrame({"contingency": all_cases}), how="cross")

    normal_branch_df = contingency_df.join(pl.LazyFrame({"element": normal_branches_ids}), how="cross").with_columns(
        side=BranchSide.ONE.value
    )

    trafo3w_dfs = []
    for trafo_type, side in three_winding_side_dict.items():
        three_winding_branches = [element.id for element in monitored_branches if element.type == trafo_type]
        trafo_side_df = contingency_df.join(pl.LazyFrame({"element": three_winding_branches}), how="cross").with_columns(
            side=side
        )
        trafo3w_dfs.append(trafo_side_df)
    all_branches_df = pl.concat([normal_branch_df, *trafo3w_dfs], how="vertical")

    merge_columns = ["timestep", "contingency", "element", "side"]
    all_p_results = (
        all_branches_df.join(
            branch_results.filter(pl.col("timestep") == timestep).select([*merge_columns, "p"]), on=merge_columns, how="left"
        )
        .fill_null(0.0)
        .fill_nan(0.0)
    )

    n_0_results = all_p_results.filter(pl.col("contingency") == basecase).collect()
    n_0_vector = n_0_results["p"].to_numpy()

    sort_by = [
        pl.col("contingency").cast(pl.Enum(contingencies)),
        pl.col("element").cast(pl.Enum([elem.id for elem in monitored_branches])),
    ]
    is_not_basecase = pl.col("contingency") != basecase
    n_1_results = all_p_results.filter(is_not_basecase).sort(sort_by).collect()
    n_1_array = n_1_results["p"].to_numpy().reshape(n_contingencies, n_monitored_branches)
    return n_0_vector, n_1_array


def extract_node_matrices_polars(
    node_results: pl.LazyFrame,
    timestep: int,
    contingencies: list[str],
    monitored_nodes: Sequence[GridElement],
    basecase: str = "BASECASE",
) -> tuple[
    Float[np.ndarray, " n_nodes_monitored"],
    Float[np.ndarray, "  n_nodes_monitored"],
    Float[np.ndarray, " n_contingencies n_nodes_monitored"],
    Float[np.ndarray, " n_contingencies n_nodes_monitored"],
]:
    """Extract the node results for a specific timestep.

    Parameters
    ----------
    node_results: pl.LazyFrame,
        The node results polars dataframe to extract the node results from.
    timestep : int
        The selected timestep to pull from the loadflow results.
    basecase : str
        The basecase contingency id to use for the N-0 results.
    contingencies : list[str]
        The list of contingencies to extract the results for.
    monitored_nodes : list[GridElement]
        The list of monitored nodes to extract the results for.
        buses switches etc should not be included here, only nodes.

    Returns
    -------
    vm_n0 : Float[np.ndarray, " n_nodes_monitored"]
        The voltage magnitude results for the basecase contingency at the monitored nodes.
    va_n0 : Float[np.ndarray, " n_nodes_monitored"]
        The voltage angle results for the basecase contingency at the monitored nodes.
    vm_n1 : Float[np.ndarray, " n_contingencies n_nodes_monitored"]
        The voltage magnitude results for the contingencies at the monitored nodes.
    va_n1 : Float[np.ndarray, " n_contingencies n_nodes_monitored"]
        The voltage angle results for the contingencies at the monitored nodes.
    """
    assert basecase not in contingencies, "Basecase contingency should not be in the list of N-k contingencies"
    n_contingencies = len(contingencies)
    n_monitored_nodes = len(monitored_nodes)
    if (n_monitored_nodes == 0) or (n_contingencies == 0 and basecase is None):
        # If there are no monitored nodes, return empty arrays
        return (
            np.full(n_monitored_nodes, np.nan, dtype=float),
            np.full(n_monitored_nodes, np.nan, dtype=float),
            np.full((n_contingencies, n_monitored_nodes), np.nan, dtype=float),
            np.full((n_contingencies, n_monitored_nodes), np.nan, dtype=float),
        )

    # Get the node results for the given job_id and timestep
    contingency_df = pl.LazyFrame({"contingency": [basecase, *contingencies]})
    all_cases_df = contingency_df.join(pl.LazyFrame({"element": [elem.id for elem in monitored_nodes]}), how="cross")
    timestep_results = all_cases_df.join(
        node_results.filter(pl.col("timestep") == timestep).select(["contingency", "element", "vm", "va"]),
        on=["contingency", "element"],
        how="left",
    )
    v_n0 = timestep_results.filter(pl.col("contingency") == basecase).select(["vm", "va"]).collect()
    vm_n0 = v_n0["vm"].to_numpy()
    va_n0 = v_n0["va"].to_numpy()

    v_n1 = timestep_results.filter(pl.col("contingency") != basecase).select(["vm", "va"]).collect()
    vm_n1 = v_n1["vm"].to_numpy()
    va_n1 = v_n1["va"].to_numpy()
    # reshape the results to have the contingencies as first dimension
    vm_n1_reshaped = vm_n1.reshape(len(contingencies), len(monitored_nodes))
    va_n1_reshaped = va_n1.reshape(len(contingencies), len(monitored_nodes))
    return vm_n0, va_n0, vm_n1_reshaped, va_n1_reshaped


def extract_solver_matrices_polars(
    loadflow_results: LoadflowResultsPolars,
    nminus1_definition: Nminus1Definition,
    timestep: int,
) -> tuple[
    Float[np.ndarray, " n_branches_monitored"],
    Float[np.ndarray, " n_solver_contingencies n_branches_monitored"],
    Bool[np.ndarray, " n_solver_contingencies"],
]:
    """Extract the N-0 and N-1 matrices in a similar format to the DC solver.

    Parameters
    ----------
    loadflow_results : LoadflowResults
        The loadflow results to extract the matrices from.
    nminus1_definition : Nminus1Definition
        The N-1 definition to use for the contingencies and monitored elements.
    timestep : int
        The selected timestep to pull from the loadflow results.

    Returns
    -------
    Float[np.ndarray, " n_branches_monitored"]
        The N-0 matrix
    Float[np.ndarray, " n_solver_contingencies n_branches_monitored"]
        The N-1 matrix
    Bool[np.ndarray, " n_solver_contingencies"]
        The convergence status of the contingencies in the N-1 matrix
        True if converged or not calculated, False if not converged.
    """
    basecase = next((cont for cont in nminus1_definition.contingencies if cont.is_basecase()), None)
    assert basecase is not None, "No basecase contingency found in the N-1 definition."
    contingency_order = [cont.id for cont in nminus1_definition.contingencies if not cont.is_basecase()]

    assert loadflow_results.converged is not None, "Loadflow results without convergence information"
    assert loadflow_results.branch_results is not None, "Loadflow results without branch results"
    # Only consider the selected timestep
    timestep_filter = pl.col("timestep") == timestep
    # For n-1 results, only consider non-basecase contingencies
    not_basecase_filter = pl.col("contingency") != basecase.id
    # A contingency is considered successful if it converged or if no calculation was performed
    # (e.g. for disconnected elements)
    filtered_converged = (
        loadflow_results.converged.filter(timestep_filter & not_basecase_filter).select(["contingency", "status"]).collect()
    )
    success_by_contingency = {
        row["contingency"]: row["status"] in ConvergenceStatus.converged_values()
        for row in filtered_converged.iter_rows(named=True)
    }
    success = np.array(
        [success_by_contingency.get(contingency_id, False) for contingency_id in contingency_order], dtype=bool
    )

    branch_elements = [elem for elem in nminus1_definition.monitored_elements if elem.kind == "branch"]
    n_0_vector, n1_matrix = extract_branch_results_polars(
        branch_results=loadflow_results.branch_results,
        timestep=timestep,
        contingencies=contingency_order,
        monitored_branches=branch_elements,
        basecase=basecase.id,
    )

    return n_0_vector, n1_matrix, success


# TODO: this is now a duplication of powsybls violation table
def extract_worst_case_branch_results_polars(
    loadflow_results: LoadflowResultsPolars,
    nminus1_definition: Nminus1Definition,
    timestep: int,
    field: Literal["i", "p"] = "i",
) -> pl.DataFrame:
    """Extract the worst absolute N-0 and N-1 value of every monitored branch and side.

    Parameters
    ----------
    loadflow_results : LoadflowResultsPolars
        The loadflow results to extract the values from.
    nminus1_definition : Nminus1Definition
        The N-1 definition holding the basecase contingency and the monitored branches.
    timestep : int
        The selected timestep to pull from the loadflow results.
    field : Literal["i", "p"]
        The branch result to aggregate, the current in A or the active power in MW.

    Returns
    -------
    pl.DataFrame
        One row per monitored branch and side that has a result, with the columns element, side, n0 and n1.
        n0 is the absolute basecase value, null if the basecase has no result for the branch.
        n1 is the maximum absolute value over all converged non-basecase contingencies. It falls back to n0
        for branches without any N-1 result.
    """
    basecase = next((cont for cont in nminus1_definition.contingencies if cont.is_basecase()), None)
    assert basecase is not None, "No basecase contingency found in the N-1 definition."

    assert loadflow_results.converged is not None, "Loadflow results without convergence information"
    assert loadflow_results.branch_results is not None, "Loadflow results without branch results"
    timestep_filter = pl.col("timestep") == timestep
    usable_status = list(ConvergenceStatus.converged_values())
    usable_contingencies = loadflow_results.converged.filter(
        timestep_filter & (pl.col("contingency") != basecase.id) & pl.col("status").is_in(usable_status)
    ).select("contingency")

    branch_ids = [elem.id for elem in nminus1_definition.monitored_elements if elem.kind == "branch"]
    values = (
        loadflow_results.branch_results.filter(timestep_filter & pl.col("element").is_in(branch_ids))
        .select("contingency", "element", "side", value=pl.col(field).abs())
        .drop_nulls("value")
        .drop_nans("value")
    )

    group_columns = ["element", "side"]
    n_0 = values.filter(pl.col("contingency") == basecase.id).group_by(group_columns).agg(pl.col("value").max().alias("n0"))
    n_1 = (
        values.join(usable_contingencies, on="contingency", how="semi")
        .group_by(group_columns)
        .agg(pl.col("value").max().alias("n1"))
    )
    return (
        n_0.join(n_1, on=group_columns, how="full", coalesce=True)
        .with_columns(pl.col("n1").fill_null(pl.col("n0")))
        .sort(group_columns)
        .collect()
    )
