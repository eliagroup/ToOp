# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Module containing helper functions to interact with interfaces."""

from copy import deepcopy
from functools import lru_cache

import pandas as pd
import pandera.polars as pal
import polars as pl
from beartype.typing import Any, Type, TypeVar
from pandera.pandas import DataFrameModel, Index
from pandera.pandas import typing as pat


@lru_cache(maxsize=None)
def _get_empty_dataframe_from_model_cached(model: Type[DataFrameModel]) -> pd.DataFrame:
    """Create an empty DataFrame based on the provided DataFrameModel and cache the result.

    DO NOT CALL THIS FUNCTION DIRECTLY
        Use get_empty_dataframe_from_model instead.
        Otherwise calls to loc may override the cache.

    Parameters
    ----------
    model : Type[DataFrameModel]
        The DataFrameModel from which to create the empty DataFrame.

    Returns
    -------
    pd.DataFrame
        An empty DataFrame with the correct index and columns as defined in the model.

    Raises
    ------
    ValueError
        If no index is found in the DataFrameModel, but it has been defined.
    """
    schema = model.to_schema()
    index = schema.index
    if index is None:
        indizes = {}
    elif isinstance(index, Index):
        for field, (annotation, _) in model.__fields__.items():
            if annotation.origin in pat.get_index_types():
                indizes = {field: index._dtype}
                break
        else:
            raise ValueError("No index found in the DataFrameModel. Please ensure that at least one field is an index type.")
    else:
        indizes = index.dtypes
    columns = schema.dtypes
    all_columns = {**indizes, **columns}

    df = pd.DataFrame(columns=pd.Index(all_columns.keys())).astype({col: str(dtype) for col, dtype in all_columns.items()})
    if indizes:
        df = df.set_index(list(indizes.keys()))
    return df


DataFrameModelT = TypeVar("DataFrameModelT", bound=DataFrameModel)


def get_empty_dataframe_from_model(model: Type[DataFrameModelT]) -> pat.DataFrame[DataFrameModelT]:
    """Create an empty DataFrame based on the provided DataFrameModel.

    Parameters
    ----------
    model : Type[DataFrameModelT]
        The DataFrameModel from which to create the empty DataFrame.

    Returns
    -------
    pat.DataFrame[DataFrameModelT]
        An empty DataFrame with the correct index and columns as defined in the model.

    Raises
    ------
    ValueError
        If no index is found in the DataFrameModel, but it has been defined.
    """
    # The cache erases the schema of the model it was called with, and validating every copy would defeat its purpose
    cached_df: Any = _get_empty_dataframe_from_model_cached(model)
    empty_df: pat.DataFrame[DataFrameModelT] = deepcopy(cached_df)
    return empty_df


@lru_cache(maxsize=None)
def _get_empty_polars_dataframe_from_model_cached(model: Type[pal.DataFrameModel]) -> pl.DataFrame:
    """Create an empty polars DataFrame based on the provided polars DataFrameModel and cache the result.

    DO NOT CALL THIS FUNCTION DIRECTLY
        Use get_empty_polars_dataframe_from_model instead, which hands out a clone.

    Parameters
    ----------
    model : Type[pal.DataFrameModel]
        The polars DataFrameModel from which to create the empty DataFrame.

    Returns
    -------
    pl.DataFrame
        An empty DataFrame with the columns and dtypes defined in the model.
    """
    schema = model.to_schema()
    return pl.DataFrame(schema={name: dtype.type for name, dtype in schema.dtypes.items()})


def get_empty_polars_dataframe_from_model(model: Type[pal.DataFrameModel]) -> pl.DataFrame:
    """Create an empty polars DataFrame based on the provided polars DataFrameModel.

    Polars has no index, so the pandas index levels of the underlying schema are plain
    columns here. The column order follows the model's field order.

    Parameters
    ----------
    model : Type[pal.DataFrameModel]
        The polars DataFrameModel from which to create the empty DataFrame.

    Returns
    -------
    pl.DataFrame
        An empty DataFrame with the columns and dtypes defined in the model.
    """
    return _get_empty_polars_dataframe_from_model_cached(model).clone()
