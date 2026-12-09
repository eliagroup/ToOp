# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path

import numpy as np
import pandera as pa
import polars as pl
import pytest
from fsspec.implementations.dirfs import DirFileSystem
from pandera.config import ValidationDepth
from pandera.errors import SchemaError
from polars.testing import assert_frame_equal
from test_loadflow_results_new import get_loadflow_results_example
from toop_engine_interfaces.loadflow_result_helpers import (
    concatenate_loadflow_results,
    convert_pandas_loadflow_results_to_polars,
    convert_polars_loadflow_results_to_pandas,
    load_loadflow_results,
    save_loadflow_results,
    select_timestep,
)
from toop_engine_interfaces.loadflow_result_helpers_polars import (
    concatenate_loadflow_results_polars,
    extract_branch_results_polars,
    extract_node_matrices_polars,
    extract_solver_matrices_polars,
    extract_worst_case_branch_results_polars,
    load_loadflow_results_polars,
    save_loadflow_results_polars,
    select_timestep_polars,
    subset_contingencies_polars,
)
from toop_engine_interfaces.loadflow_results_polars import (
    LIMIT_VIOLATION_FIELDS,
    BranchResultSchemaPolars,
    LimitViolationSchemaPolars,
    LoadflowResultsPolars,
)
from toop_engine_interfaces.nminus1_definition import Contingency, GridElement, MonitoredElement, Nminus1Definition


def test_save_and_load_loadflow_results_polars(tmp_path):
    loadflow_results_polars = convert_pandas_loadflow_results_to_polars(
        get_loadflow_results_example(job_id="test", timestep=0, size=5)
    )
    fs = DirFileSystem(tmp_path)
    ref = save_loadflow_results_polars(fs, "test_loadflow_results", loadflow_results_polars)
    loadflow_results_loaded = load_loadflow_results_polars(fs, ref)
    assert loadflow_results_loaded == loadflow_results_polars


def test_save_and_load_loadflow_results_no_validate_polars(tmp_path):
    loadflow_results_polars = convert_pandas_loadflow_results_to_polars(
        get_loadflow_results_example(job_id="test", timestep=0, size=5)
    )

    fs = DirFileSystem(tmp_path)
    ref = save_loadflow_results_polars(fs, "test_loadflow_results", loadflow_results_polars)
    loadflow_results_loaded = load_loadflow_results_polars(fs, ref, validate=False)
    assert loadflow_results_polars == loadflow_results_loaded, "Loadflow results should be equal even when validate is False"


def test_loadflow_results_polars_equality_compares_lazyframe_contents():
    """Verify equality compares collected LazyFrame contents rather than query plans."""
    frame_data = {"contingency": ["BASECASE"], "value": [1.0]}
    left = LoadflowResultsPolars(
        job_id="job",
        branch_results=pl.LazyFrame(frame_data),
        node_results=pl.LazyFrame(frame_data),
        regulating_element_results=pl.LazyFrame(frame_data),
        converged=pl.LazyFrame(frame_data),
        va_diff_results=pl.LazyFrame(frame_data),
    )
    right = LoadflowResultsPolars(
        job_id="job",
        branch_results=pl.LazyFrame(frame_data).filter(pl.col("value") > 0),
        node_results=pl.LazyFrame(frame_data).filter(pl.col("value") > 0),
        regulating_element_results=pl.LazyFrame(frame_data).filter(pl.col("value") > 0),
        converged=pl.LazyFrame(frame_data).filter(pl.col("value") > 0),
        va_diff_results=pl.LazyFrame(frame_data).filter(pl.col("value") > 0),
    )

    assert left == right


def test_load_loadflow_results_polars_without_cascade_file_returns_none(tmp_path):
    loadflow_results_polars = convert_pandas_loadflow_results_to_polars(
        get_loadflow_results_example(job_id="test", timestep=0, size=2)
    )

    fs = DirFileSystem(tmp_path)
    ref = save_loadflow_results_polars(fs, "test_loadflow_results", loadflow_results_polars)
    loaded_results = load_loadflow_results_polars(fs, ref)

    assert loaded_results.cascade_results is None


def _limit_violations(timestep: int, contingencies: list[str]) -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "timestep": [timestep] * len(contingencies),
            "contingency": contingencies,
            "element": ["L1"] * len(contingencies),
            "subject_name": [""] * len(contingencies),
            "limit_type": ["CURRENT"] * len(contingencies),
            "limit_name": ["permanent"] * len(contingencies),
            "limit": [500.0] * len(contingencies),
            "acceptable_duration": [2147483647] * len(contingencies),
            "limit_reduction": [1.0] * len(contingencies),
            "value": [600.0] * len(contingencies),
            "loading": [1.2] * len(contingencies),
            "side": ["ONE"] * len(contingencies),
        },
        schema=LimitViolationSchemaPolars.empty().schema,
    )


def test_limit_violations_are_carried_through_the_helpers(tmp_path: Path) -> None:
    results = convert_pandas_loadflow_results_to_polars(get_loadflow_results_example(job_id="test", timestep=0, size=2))
    results.branch_violations = _limit_violations(0, ["BASECASE", "c1"])
    results.node_violations = _limit_violations(0, ["c1"]).with_columns(limit_type=pl.lit("LOW_VOLTAGE"), side=pl.lit(""))
    results.va_diff_violations = _limit_violations(0, ["BASECASE"]).with_columns(
        limit_type=pl.lit("LOW_VOLTAGE_ANGLE"), side=pl.lit("")
    )

    fs = DirFileSystem(tmp_path)
    ref = save_loadflow_results_polars(fs, "with_violations", results)
    assert load_loadflow_results_polars(fs, ref) == results
    assert load_loadflow_results_polars(fs, ref, validate=False) == results

    without = results.model_copy(update=dict.fromkeys(LIMIT_VIOLATION_FIELDS))
    loaded = load_loadflow_results_polars(fs, save_loadflow_results_polars(fs, "with_violations", without))
    assert all(getattr(loaded, name) is None for name in LIMIT_VIOLATION_FIELDS), "leftover files are removed"
    assert results != without

    second = results.model_copy(update={"branch_violations": _limit_violations(1, ["c2"])})
    concatenated = concatenate_loadflow_results_polars([results, second])
    assert concatenated.branch_violations.collect()["contingency"].to_list() == ["BASECASE", "c1", "c2"]
    assert len(concatenated.node_violations.collect()) == 2

    assert select_timestep_polars(concatenated, 1).branch_violations.collect()["contingency"].to_list() == ["c2"]
    subset = subset_contingencies_polars(results, ["c1"])
    assert subset.branch_violations.collect()["contingency"].to_list() == ["c1"]
    assert subset.node_violations.collect()["contingency"].to_list() == ["c1"]
    assert subset.va_diff_violations.collect().is_empty()


def test_connectivity_result_is_carried_through_the_helpers(tmp_path: Path) -> None:
    """Saving, loading, subsetting, concatenating and selecting a timestep keep the connectivity table."""
    results = convert_pandas_loadflow_results_to_polars(get_loadflow_results_example(job_id="test", timestep=0, size=2))
    results.connectivity_result = pl.LazyFrame(
        {"contingency": ["c1", "c1", "c2"], "element": ["L1", "G1", "L2"], "outage_group_id": ["c1", "c1", "c2"]}
    )

    def connectivity_rows(loadflow_results: LoadflowResultsPolars) -> list[tuple[str, str, str]]:
        return sorted(loadflow_results.connectivity_result.collect().rows())

    fs = DirFileSystem(tmp_path)
    loaded = load_loadflow_results_polars(fs, save_loadflow_results_polars(fs, "with_connectivity", results))
    assert connectivity_rows(loaded) == connectivity_rows(results)

    without = results.model_copy(update={"connectivity_result": None})
    reloaded = load_loadflow_results_polars(fs, save_loadflow_results_polars(fs, "with_connectivity", without))
    assert reloaded.connectivity_result is None, "a leftover file is removed"

    first = subset_contingencies_polars(results, ["c1"])
    assert connectivity_rows(first) == [("c1", "G1", "c1"), ("c1", "L1", "c1")]
    merged = concatenate_loadflow_results_polars([first, subset_contingencies_polars(results, ["c2"])])
    assert connectivity_rows(merged) == connectivity_rows(results)
    assert connectivity_rows(select_timestep_polars(results, 0)) == connectivity_rows(results), (
        "the table has no timestep column, so it is kept as it is"
    )


def test_limit_violations_are_carried_to_pandas(tmp_path: Path) -> None:
    results = convert_pandas_loadflow_results_to_polars(get_loadflow_results_example(job_id="test", timestep=0, size=2))
    results.branch_violations = _limit_violations(0, ["BASECASE", "c1"])
    results.node_violations = _limit_violations(0, ["c1"]).with_columns(
        limit_type=pl.lit("LOW_VOLTAGE"), side=pl.lit(""), loading=pl.lit(None, dtype=pl.Float64)
    )

    pandas_results = convert_polars_loadflow_results_to_pandas(results)
    assert pandas_results.branch_violations.index.names == [
        "timestep", "contingency", "element", "side", "limit_type", "limit_name"
    ]  # fmt: skip
    assert pandas_results.node_violations.index.get_level_values("side").tolist() == [""], "powsybl's empty side"
    assert pandas_results.va_diff_violations is None
    assert convert_pandas_loadflow_results_to_polars(pandas_results) == results

    fs = DirFileSystem(tmp_path)
    loaded = load_loadflow_results(fs, save_loadflow_results(fs, "pandas_violations", pandas_results))
    assert loaded == pandas_results
    assert loaded.va_diff_violations is None

    second = convert_polars_loadflow_results_to_pandas(
        results.model_copy(update={"branch_violations": _limit_violations(1, ["c2"])})
    )
    concatenated = concatenate_loadflow_results([pandas_results, second])
    assert concatenated.branch_violations.index.get_level_values("contingency").tolist() == ["BASECASE", "c1", "c2"]
    assert concatenated.va_diff_violations is None
    assert select_timestep(concatenated, 1).branch_violations.index.get_level_values("contingency").tolist() == ["c2"]


def test_extract_branch_results():
    contingencies = ["BASECASE", "contingency"]
    lf_result = get_loadflow_results_example(job_id="test_job", timestep=0, size=50, contingencies=contingencies)
    lf_polars = convert_pandas_loadflow_results_to_polars(lf_result)
    monitored_elements = lf_result.branch_results.reset_index()["element"].unique().tolist()
    n1_contingencies = [
        Contingency(id=cont, elements=[GridElement(id=cont, name=cont, kind="branch", type="line")])
        for cont in contingencies[1:]
    ]
    n1_contingencies.insert(0, Contingency(id="BASECASE", elements=[]))
    n1_monitored_elements = [MonitoredElement(id=elem, name=elem, kind="branch", type="line") for elem in monitored_elements]
    nminus1_def = Nminus1Definition(
        monitored_elements=n1_monitored_elements,
        contingencies=n1_contingencies,
    )
    branch_results, matrix = extract_branch_results_polars(
        lf_polars.branch_results,
        basecase="BASECASE",
        timestep=0,
        contingencies=[contingency.id for contingency in nminus1_def.contingencies if not contingency.is_basecase()],
        monitored_branches=[element for element in nminus1_def.monitored_elements if element.kind == "branch"],
    )
    assert matrix.shape == (len(nminus1_def.contingencies) - 1, len(nminus1_def.monitored_elements))


def test_concatenate_loadflow_results_polars():
    res_1_pandas = get_loadflow_results_example(
        job_id="test_job", timestep=0, size=5, contingencies=["BASECASE", "contingency1"]
    )
    res_2_pandas = get_loadflow_results_example(job_id="test_job", timestep=1, size=5, contingencies=["contingency2"])
    res_1 = convert_pandas_loadflow_results_to_polars(res_1_pandas)
    res_2 = convert_pandas_loadflow_results_to_polars(res_2_pandas)

    res = concatenate_loadflow_results_polars([res_1, res_2])

    assert len(res.warnings) == len(res_1.warnings) + len(res_2.warnings)

    res_branch_results = res.branch_results.collect()
    res_node_results = res.node_results.collect()
    res_regulating_element_results = res.regulating_element_results.collect()
    res_va_diff_results = res.va_diff_results.collect()
    res_converged = res.converged.collect()

    res_1_branch_results = res_1.branch_results.collect()
    res_1_node_results = res_1.node_results.collect()
    res_1_regulating_element_results = res_1.regulating_element_results.collect()
    res_1_va_diff_results = res_1.va_diff_results.collect()
    res_1_converged = res_1.converged.collect()

    res_2_branch_results = res_2.branch_results.collect()
    res_2_node_results = res_2.node_results.collect()
    res_2_regulating_element_results = res_2.regulating_element_results.collect()
    res_2_va_diff_results = res_2.va_diff_results.collect()
    res_2_converged = res_2.converged.collect()

    assert len(res_branch_results) == len(res_1_branch_results) + len(res_2_branch_results)
    assert len(res_node_results) == len(res_1_node_results) + len(res_2_node_results)
    assert len(res_regulating_element_results) == len(res_1_regulating_element_results) + len(
        res_2_regulating_element_results
    )
    assert len(res_va_diff_results) == len(res_1_va_diff_results) + len(res_2_va_diff_results)
    assert len(res_converged) == len(res_1_converged) + len(res_2_converged)

    assert_frame_equal_kwargs = {
        "check_row_order": False,
        "check_column_order": False,
        "check_dtypes": True,
        "check_exact": False,
        "abs_tol": 10e-6,
    }
    assert_frame_equal(
        res_node_results.filter(pl.col("timestep").is_in([0])), res_1_node_results, **assert_frame_equal_kwargs
    )
    assert_frame_equal(
        res_node_results.filter(pl.col("timestep").is_in([1])), res_2_node_results, **assert_frame_equal_kwargs
    )
    assert_frame_equal(
        res_branch_results.filter(pl.col("timestep").is_in([0])), res_1_branch_results, **assert_frame_equal_kwargs
    )
    assert_frame_equal(
        res_branch_results.filter(pl.col("timestep").is_in([1])), res_2_branch_results, **assert_frame_equal_kwargs
    )
    assert_frame_equal(
        res_regulating_element_results.filter(pl.col("timestep").is_in([0])),
        res_1_regulating_element_results,
        **assert_frame_equal_kwargs,
    )
    assert_frame_equal(
        res_regulating_element_results.filter(pl.col("timestep").is_in([1])),
        res_2_regulating_element_results,
        **assert_frame_equal_kwargs,
    )
    assert_frame_equal(
        res_va_diff_results.filter(pl.col("timestep").is_in([0])), res_1_va_diff_results, **assert_frame_equal_kwargs
    )
    assert_frame_equal(
        res_va_diff_results.filter(pl.col("timestep").is_in([1])), res_2_va_diff_results, **assert_frame_equal_kwargs
    )
    assert_frame_equal(res_converged.filter(pl.col("timestep").is_in([0])), res_1_converged, **assert_frame_equal_kwargs)
    assert_frame_equal(res_converged.filter(pl.col("timestep").is_in([1])), res_2_converged, **assert_frame_equal_kwargs)

    other_job_res = res_2.model_copy(update={"job_id": "other_test_job"})
    with pytest.raises(AssertionError):
        concatenate_loadflow_results_polars([res_1, other_job_res])

    with pytest.raises(AssertionError):
        concatenate_loadflow_results_polars([])


@pytest.fixture
def sample_loadflow_results_polars():
    # Create minimal polars DataFrames with a 'contingency' column
    branch_results = pl.LazyFrame({"contingency": ["c1", "c2", "c3"], "val": [1.0, 2.0, 3.0]})
    node_results = pl.LazyFrame({"contingency": ["c1", "c2", "c3"], "val": [10.0, 20.0, 30.0]})
    regulating_element_results = pl.LazyFrame({"contingency": ["c1", "c2", "c3"], "val": [100.0, 200.0, 300.0]})
    converged = pl.LazyFrame({"contingency": ["c1", "c2", "c3"], "status": [True, False, True]})
    va_diff_results = pl.LazyFrame({"contingency": ["c1", "c2", "c3"], "diff": [0.1, 0.2, 0.3]})
    return LoadflowResultsPolars(
        job_id="job-123",
        branch_results=branch_results,
        node_results=node_results,
        regulating_element_results=regulating_element_results,
        converged=converged,
        va_diff_results=va_diff_results,
        warnings=["warn1"],
    )


def test_subset_contingencies_polars_basic(sample_loadflow_results_polars):
    contingencies = ["c1", "c3"]
    result = subset_contingencies_polars(sample_loadflow_results_polars, contingencies)
    # Collect all LazyFrames to DataFrames for assertion
    branch_df = result.branch_results.collect()
    node_df = result.node_results.collect()
    reg_elem_df = result.regulating_element_results.collect()
    converged_df = result.converged.collect()
    va_diff_df = result.va_diff_results.collect()

    for df in [branch_df, node_df, reg_elem_df, converged_df, va_diff_df]:
        assert set(df["contingency"].to_list()) == set(contingencies)
        assert all(c in contingencies for c in df["contingency"].to_list())

    assert result.job_id == "job-123"
    assert result.warnings == ["warn1"]


def test_subset_contingencies_polars_empty_contingencies(sample_loadflow_results_polars):
    contingencies = []
    result = subset_contingencies_polars(sample_loadflow_results_polars, contingencies)
    # All DataFrames should be empty
    assert result.branch_results.collect().height == 0
    assert result.node_results.collect().height == 0
    assert result.regulating_element_results.collect().height == 0
    assert result.converged.collect().height == 0
    assert result.va_diff_results.collect().height == 0


def test_subset_contingencies_polars_no_match(sample_loadflow_results_polars):
    contingencies = ["not_present"]
    result = subset_contingencies_polars(sample_loadflow_results_polars, contingencies)
    # All DataFrames should be empty
    assert result.branch_results.collect().height == 0
    assert result.node_results.collect().height == 0
    assert result.regulating_element_results.collect().height == 0
    assert result.converged.collect().height == 0
    assert result.va_diff_results.collect().height == 0


def test_subset_contingencies_polars_all_contingencies(sample_loadflow_results_polars):
    contingencies = ["c1", "c2", "c3"]
    result = subset_contingencies_polars(sample_loadflow_results_polars, contingencies)
    # All DataFrames should have all rows
    assert result.branch_results.collect().height == 3
    assert result.node_results.collect().height == 3
    assert result.regulating_element_results.collect().height == 3
    assert result.converged.collect().height == 3
    assert result.va_diff_results.collect().height == 3


def test_select_timestep_polars_filters_all_frames() -> None:
    pandas_results = get_loadflow_results_example(job_id="test_job", timestep=0, size=2)
    cascade_df = (
        pl.DataFrame(
            {
                "timestep": [0, 1],
                "contingency": ["BASECASE", "BASECASE"],
                "cascade_number": [0, 0],
                "element_mrid": ["element-1", "element-2"],
                "element_id": ["element-1", "element-2"],
                "contingency_outage_id": ["outage-1", "outage-2"],
                "contingency_name": ["", ""],
                "element_outage_group_id": ["group-1", "group-2"],
                "element_name": ["Element 1", "Element 2"],
                "cascade_reason": ["OVERLOAD", "DISTANCE"],
                "loading": [120.0, 130.0],
                "r_ohm": [1.0, 2.0],
                "x_ohm": [3.0, 4.0],
                "distance_protection_severity": ["HIGH", "LOW"],
                "activated_schemes_per_iter": ["[]", "[]"],
            }
        )
        .to_pandas()
        .set_index(["timestep", "contingency", "cascade_number", "element_mrid"])
    )
    pandas_results = pandas_results.model_copy(update={"cascade_results": cascade_df})
    polars_results = convert_pandas_loadflow_results_to_polars(pandas_results)

    selected_results = select_timestep_polars(polars_results, 0)

    assert selected_results.branch_results.collect()["timestep"].unique().to_list() == [0]
    assert selected_results.node_results.collect()["timestep"].unique().to_list() == [0]
    assert selected_results.converged.collect()["timestep"].unique().to_list() == [0]
    assert selected_results.cascade_results.collect()["timestep"].unique().to_list() == [0]


def test_extract_node_matrices_polars_reindexes_missing_nodes_with_nan() -> None:
    lf_result = get_loadflow_results_example(
        job_id="test_job", timestep=0, size=2, contingencies=["BASECASE", "contingency_1"]
    )
    lf_polars = convert_pandas_loadflow_results_to_polars(lf_result)
    monitored_nodes = [
        MonitoredElement(id="node_0", name="node_0", kind="bus", type="busbar_section"),
        MonitoredElement(id="missing_node", name="missing_node", kind="bus", type="busbar_section"),
    ]

    vm_n0, va_n0, vm_n1, va_n1 = extract_node_matrices_polars(
        lf_polars.node_results,
        timestep=0,
        contingencies=["contingency_1"],
        monitored_nodes=monitored_nodes,
        basecase="BASECASE",
    )

    assert vm_n0.shape == (2,)
    assert va_n0.shape == (2,)
    assert vm_n1.shape == (1, 2)
    assert va_n1.shape == (1, 2)
    assert vm_n0[0] == pytest.approx(0.0)
    assert np.isnan(vm_n0[1])
    assert np.isnan(va_n1[0, 1])


def test_extract_solver_matrices_polars_marks_only_converged_and_no_calculation_as_success() -> None:
    lf_result = get_loadflow_results_example(
        job_id="test_job", timestep=0, size=2, contingencies=["BASECASE", "contingency1", "contingency2"]
    )
    converged = lf_result.converged.copy()
    converged.loc[(0, "contingency1"), "status"] = "NO_CALCULATION"
    converged.loc[(0, "contingency2"), "status"] = "FAILED"
    lf_result = lf_result.model_copy(update={"converged": converged})
    lf_polars = convert_pandas_loadflow_results_to_polars(lf_result)
    monitored_elements = lf_result.branch_results.reset_index()["element"].unique().tolist()
    nminus1_def = Nminus1Definition(
        monitored_elements=[MonitoredElement(id=elem, name=elem, kind="branch", type="line") for elem in monitored_elements],
        contingencies=[
            Contingency(id="BASECASE", elements=[]),
            Contingency(
                id="contingency1", elements=[GridElement(id="contingency1", name="contingency1", kind="branch", type="line")]
            ),
            Contingency(
                id="contingency2", elements=[GridElement(id="contingency2", name="contingency2", kind="branch", type="line")]
            ),
        ],
    )

    n_0, n_1, success = extract_solver_matrices_polars(lf_polars, nminus1_def, timestep=0)

    assert n_0.shape == (len(monitored_elements),)
    assert n_1.shape == (2, len(monitored_elements))
    assert success.tolist() == [True, False]


def test_extract_worst_case_branch_results_polars() -> None:
    nan = float("nan")
    rows = [
        # (contingency, element, i)
        ("BASECASE", "L1", 10.0),
        ("BASECASE", "L2", 20.0),
        ("BASECASE", "L3", 5.0),
        ("BASECASE", "X", 1.0),
        ("C1", "L1", -30.0),
        ("C1", "L2", 25.0),
        ("C1", "L3", nan),
        ("C2", "L1", 999.0),
        ("C2", "L2", 999.0),
        ("C3", "L1", 12.0),
    ]
    branch_results = pl.LazyFrame(
        {
            "timestep": [0] * len(rows),
            "contingency": [row[0] for row in rows],
            "element": [row[1] for row in rows],
            "side": [1] * len(rows),
            "i": [row[2] for row in rows],
        }
    )
    converged = pl.LazyFrame(
        {
            "timestep": [0] * 4,
            "contingency": ["BASECASE", "C1", "C2", "C3"],
            "status": ["CONVERGED", "CONVERGED", "FAILED", "NO_CALCULATION"],
        }
    )
    lf_results = LoadflowResultsPolars(job_id="job", branch_results=branch_results, converged=converged)
    nminus1_def = Nminus1Definition(
        monitored_elements=[MonitoredElement(id=elem, kind="branch", type="LINE") for elem in ["L1", "L2", "L3"]],
        contingencies=[
            Contingency(id=cont, elements=[])
            if cont == "BASECASE"
            else Contingency(id=cont, elements=[GridElement(id=cont, kind="branch", type="LINE")])
            for cont in ["BASECASE", "C1", "C2", "C3"]
        ],
    )

    worst = extract_worst_case_branch_results_polars(lf_results, nminus1_def, timestep=0)

    assert worst.columns == ["element", "side", "n0", "n1"]
    assert worst["element"].to_list() == ["L1", "L2", "L3"]
    assert worst["n0"].to_list() == [10.0, 20.0, 5.0]
    # C2 failed and is ignored, the NaN row of L3 is ignored and falls back to n0
    assert worst["n1"].to_list() == [30.0, 25.0, 5.0]


def test_branch_result_schema_polars_rejects_invalid_side():
    """BranchResultSchemaPolars must reject invalid sides for eager and lazy frames."""
    loadflow_results_polars = convert_pandas_loadflow_results_to_polars(
        get_loadflow_results_example(job_id="test", timestep=0, size=2)
    )
    branch_results = loadflow_results_polars.branch_results.collect()
    invalid_results = branch_results.with_columns(pl.col("side").replace(1, 99))

    with pa.config.config_context(validation_depth=ValidationDepth.SCHEMA_AND_DATA):
        BranchResultSchemaPolars.validate(branch_results)
        BranchResultSchemaPolars.validate(branch_results.lazy()).collect()
        with pytest.raises(SchemaError):
            BranchResultSchemaPolars.validate(invalid_results)
        with pytest.raises(SchemaError):
            BranchResultSchemaPolars.validate(invalid_results.lazy()).collect()


def test_branch_limits_survive_pandas_roundtrip_and_persistence(tmp_path: Path) -> None:
    results = convert_pandas_loadflow_results_to_polars(get_loadflow_results_example(job_id="test", timestep=0, size=2))
    results.branch_limits = pl.LazyFrame(
        {
            "timestep": [0, 0],
            "element": ["L1", "L1"],
            "side": [1, 2],
            "limit_name": ["permanent", "permanent"],
            "limit": [5.0, 6.0],
        }
    )

    pandas_results = convert_polars_loadflow_results_to_pandas(results)
    assert pandas_results.branch_limits["limit"].tolist() == [5.0, 6.0]
    back = convert_pandas_loadflow_results_to_polars(pandas_results)
    assert_frame_equal(back.branch_limits.collect(), results.branch_limits.collect(), check_dtype=False)

    fs = DirFileSystem(tmp_path)
    loaded = load_loadflow_results(fs, save_loadflow_results(fs, "limits", pandas_results))
    assert loaded.branch_limits["limit"].tolist() == [5.0, 6.0]
    assert select_timestep(loaded, 1).branch_limits.empty
