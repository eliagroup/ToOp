# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Defines performance-improved polars versions of the loadflow results.

The loadflow results here mirror what is defined in loadflow_results.py, but use polars dataframes which are faster.
"""

import pandera.polars as pal
import pandera.typing.polars as patpl
import polars as pl
from beartype.typing import Optional, Union
from polars.testing import assert_frame_equal
from pydantic import BaseModel, Field
from toop_engine_interfaces.loadflow_result_filter import LoadflowResultFilter
from toop_engine_interfaces.loadflow_results import (
    LIMIT_VIOLATION_FIELDS,
    BranchResultSchema,
    CascadeResultSchema,
    ConnectivityResultSchema,
    ConvergedSchema,
    LimitViolationSchema,
    NodeResultSchema,
    RegulatingElementResultSchema,
    SppsResultsSchema,
    SwitchResultsSchema,
    VADiffResultSchema,
)


class BranchResultSchemaPolars(pal.DataFrameModel, BranchResultSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of BranchResultSchema."""

    pass


class BranchLimitSchemaPolars(pal.DataFrameModel):
    """The current limits of the branch sides, one row per limit name.

    Like the limit violations of powsybl, a branch side can have several limits. Metrics evaluate the branch currents
    against each of them, so the loading per limit does not have to be stored per result row.
    """

    timestep: pl.Int64 = pal.Field()
    """The timestep these limits are valid for."""

    element: pl.String = pal.Field()
    """The branch that the limit belongs to."""

    side: pl.Int64 = pal.Field()
    """The side of the branch that the limit belongs to."""

    limit_name: pl.String = pal.Field()
    """The name of the limit, e.g. permanent_limit, N-1, artificial_limit_n_0, artificial_limit_n_1."""

    limit: pl.Float64 = pal.Field()
    """The current limit in A."""


class LimitViolationSchemaPolars(pal.DataFrameModel, LimitViolationSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of LimitViolationSchema."""

    pass


class NodeResultSchemaPolars(pal.DataFrameModel, NodeResultSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of NodeResultSchema."""

    pass


class ConnectivityResultSchemaPolars(pal.DataFrameModel, ConnectivityResultSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of ConnectivityResultSchema."""

    pass


class VADiffResultSchemaPolars(pal.DataFrameModel, VADiffResultSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of VADiffResultSchema."""

    pass


class SwitchResultsSchemaPolars(pal.DataFrameModel, SwitchResultsSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of SwitchResultsSchema."""

    pass


class RegulatingElementResultSchemaPolars(pal.DataFrameModel, RegulatingElementResultSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of RegulatingElementResultSchema."""

    pass


class ConvergedSchemaPolars(pal.DataFrameModel, ConvergedSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of ConvergedSchema."""

    pass


class SppsResultsSchemaPolars(pal.DataFrameModel, SppsResultsSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of SppsResultsSchema."""

    pass


class CascadeResultSchemaPolars(pal.DataFrameModel, CascadeResultSchema):  # ty: ignore[invalid-generic-class] # pandera reuses the pandas schema fields for polars
    """Polars variant of CascadeResultSchema."""

    pass


LoadflowResultTablePolars = Union[
    patpl.LazyFrame[NodeResultSchemaPolars],
    patpl.LazyFrame[BranchResultSchemaPolars],
    patpl.LazyFrame[VADiffResultSchemaPolars],
    patpl.LazyFrame[ConnectivityResultSchemaPolars],
    patpl.LazyFrame[SwitchResultsSchemaPolars],
    patpl.LazyFrame[RegulatingElementResultSchemaPolars],
    patpl.LazyFrame[ConvergedSchemaPolars],
    patpl.LazyFrame[SppsResultsSchemaPolars],
    patpl.LazyFrame[CascadeResultSchemaPolars],
    patpl.LazyFrame[LimitViolationSchemaPolars],
]


class LoadflowResultsPolars(BaseModel):
    """A container for the loadflow results for a computation job."""

    job_id: str
    """The id of the computation job that created these loadflows"""

    branch_results: Union[patpl.LazyFrame[BranchResultSchemaPolars], pl.LazyFrame, None] = None
    """The results for the branches. If no branches are monitored, this is the empty DataFrame.
    Non converging contingencys/timesteps are to be omitted"""

    branch_limits: Union[patpl.LazyFrame[BranchLimitSchemaPolars], pl.LazyFrame, None] = None
    """The current limits of the monitored branch sides, one row per limit name.
    None if the backend does not provide them, in which case the loading of the branch results is all there is."""

    node_results: Union[patpl.LazyFrame[NodeResultSchemaPolars], pl.LazyFrame, None] = None
    """The results for the nodes. If no nodes are monitored, this is the empty DataFrame."""

    regulating_element_results: Union[patpl.LazyFrame[RegulatingElementResultSchemaPolars], pl.LazyFrame, None] = None
    """The results for the regulating elements. If no regulating elements are monitored, this is the empty DataFrame."""

    converged: Union[patpl.LazyFrame[ConvergedSchemaPolars], pl.LazyFrame, None] = None
    """The convergence information for each timestep and contingency.
    If there were non-converging loadflows for some timesteps/contingencys, these results should be omitted from the other
    tables.
    """

    va_diff_results: Union[patpl.LazyFrame[VADiffResultSchemaPolars], pl.LazyFrame, None] = None
    """The voltage angle difference results for each timestep and contingency.
    Considers the ends of the outaged branch, aswell as all open switches in monitored elements.
    """

    switch_results: Union[patpl.LazyFrame[SwitchResultsSchemaPolars], pl.LazyFrame, None] = None
    """The results for the switches.

    Contains aggregated power flow and injection results per switch for each
    timestep and contingency.

    Switch results are computed by aggregating contributions from all elements
    (branches and buses) electrically connected to one side of the switch.
    This represents the power flowing through the switch.

    If no switches are monitored, this is the empty DataFrame.
    For non-converging contingencies/timesteps, result values are present but set to NaN.
    """

    connectivity_result: Union[patpl.LazyFrame[ConnectivityResultSchemaPolars], pl.LazyFrame, None] = None
    """Connectivity mapping between contingencies and affected grid elements.
        This DataFrame defines which elements become unavailable for each contingency,
        based on outage group logic. Each row represents a (contingency, element) pair,
        indicating that the element is part of the outage group triggered by the
        contingency.
    """

    warnings: list[str] = Field(default_factory=list)
    """Global warnings that occured during the computation (e.g. monitored elements/contingencies that were not found)"""

    result_filter: Optional[LoadflowResultFilter] = None
    """The filter policy these results were produced under, or None if they were not filtered.

    Rows the policy dropped are simply absent, so without this a reader cannot tell a contingency that stayed quiet from
    one that was never computed. It is carried through save/load, so a stored result always says what it was filtered by.
    """

    spps_results: Union[patpl.LazyFrame[SppsResultsSchemaPolars], pl.LazyFrame, None] = None
    """SpPS run summaries, concatenated in single-outage order. Empty when no
    SpPS was recorded (default)."""

    cascade_results: Union[patpl.LazyFrame[CascadeResultSchemaPolars], pl.LazyFrame, None] = None
    """Cascade simulation events. Empty when cascade simulation is disabled or has no events."""

    branch_violations: Union[patpl.LazyFrame[LimitViolationSchemaPolars], pl.LazyFrame, None] = None
    """The branch limit violations (current, active and apparent power) as reported by the security analysis.
    None if the backend does not report violations."""

    node_violations: Union[patpl.LazyFrame[LimitViolationSchemaPolars], pl.LazyFrame, None] = None
    """All other limit violations reported by the security analysis, e.g. low and high voltage violations keyed by
    voltage level. None if the backend does not report violations."""

    va_diff_violations: Union[patpl.LazyFrame[LimitViolationSchemaPolars], pl.LazyFrame, None] = None
    """The voltage angle limit violations reported by the security analysis, keyed by the voltage angle limit.
    None if the backend does not report violations."""

    class Config:
        """Pydantic configuration for the LoadflowResultsPolars model."""

        arbitrary_types_allowed = True
        """Allow arbitrary types in the model."""

    @property
    def uses_limit_violations(self) -> bool:
        """Whether the contingency results come from the limit violation table instead of monitored elements.

        The violation table runner always sets the branch violations, an empty table if nothing is violated, so an
        empty table means no N-1 violation. The monitored element runner leaves them None.
        """
        return self.branch_violations is not None

    def __eq__(self, lf_result: object) -> bool:
        """Compare two LoadflowResults objects for equality.

        Rounds floats to 6 decimal places for comparison.
        This is necessary because floating point arithmetic can lead to small differences in the results.

        Ignores the order of the DataFrames, but checks that the indices are equal.

        Note: This functions is not very efficient and can take up to half a minute for >10Mio rows.

        Parameters
        ----------
        lf_result : LoadflowResults
            The LoadflowResults object to compare with.

        Returns
        -------
        bool
            True if the two LoadflowResults objects are equal, False otherwise.
        """
        rounding_accuracy = 1e-6

        if not isinstance(lf_result, LoadflowResultsPolars):
            return False

        job_match = self.job_id == lf_result.job_id
        warnings_match = self.warnings == lf_result.warnings
        simple_checks = job_match and warnings_match
        if not simple_checks:
            return False

        def assert_optional_frame_equal(left: pl.LazyFrame | None, right: pl.LazyFrame | None) -> None:
            """Assert that optional polars frames are equal.

            Parameters
            ----------
            left : pl.LazyFrame | None
                First optional frame.
            right : pl.LazyFrame | None
                Second optional frame.

            Raises
            ------
            AssertionError
                If one frame is None and the other is not, or if frame contents differ.
            """
            if left is None or right is None:
                if left is not right:
                    raise AssertionError("One frame is None and the other is not.")
                return
            row_identifier_columns = [
                column
                for column in ("timestep", "contingency", "element", "side", "limit_type", "limit_name", "cascade_number")
                if column in left.collect_schema().names()
            ]
            assert_frame_equal(
                left.fill_nan(None).sort(row_identifier_columns).collect(),
                right.fill_nan(None).sort(row_identifier_columns).collect(),
                check_row_order=True,
                check_column_order=False,
                check_dtypes=True,
                check_exact=False,
                abs_tol=rounding_accuracy,
            )

        try:
            assert_optional_frame_equal(self.branch_results, lf_result.branch_results)
            # The pandas representation has no limits, so they are only compared if both sides have them
            if self.branch_limits is not None and lf_result.branch_limits is not None:
                assert_optional_frame_equal(self.branch_limits, lf_result.branch_limits)
            assert_optional_frame_equal(self.node_results, lf_result.node_results)
            assert_optional_frame_equal(self.regulating_element_results, lf_result.regulating_element_results)
            assert_optional_frame_equal(self.va_diff_results, lf_result.va_diff_results)
            assert_optional_frame_equal(self.converged, lf_result.converged)
            assert_optional_frame_equal(self.spps_results, lf_result.spps_results)
            assert_optional_frame_equal(self.cascade_results, lf_result.cascade_results)
            for name in LIMIT_VIOLATION_FIELDS:
                assert_optional_frame_equal(getattr(self, name), getattr(lf_result, name))
        except AssertionError:
            return False

        return True
