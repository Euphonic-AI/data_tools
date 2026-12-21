# standard library
import pytest
import time
import datetime
from pathlib import Path
import json

# third-party
import numpy as np
import pandas as pd

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.tool_docstring_utilities import get_docstrings
from common_core.tools.tool_decorator import define_tool
from common_core.tools import tools


def test_inspect_columns_info_single_frame():
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/statistics/statistics.csv")}
    )
    results = tools["inspect_columns_info"](msg)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.iloc[0]["name"] == "col1"
    assert result.iloc[0]["source"] == "input"
    assert result.iloc[0]["dtype"] == "int64"
    assert result.iloc[0]["unique"] == 10
    assert result.iloc[0]["null"] == 0


def test_inspect_columns_info_all_null_columns():
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=pd.DataFrame({"col1": [None, None, None]})
            )
        }
    )
    results = tools["inspect_columns_info"](msg)
    assert results.data["output"].dataframe is not None

    assert results.data["output"].dataframe["top"].iloc[0] is None
    assert results.data["output"].dataframe["freq"].iloc[0] is None
    assert results.data["output"].dataframe["count"].iloc[0] == 0
    assert results.data["output"].dataframe["null"].iloc[0] == 3


def test_inspect_columns_info_single_frame_extended():
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/statistics/statistics.csv")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_extended_info_bool": True},
    )
    results = tools["inspect_columns_info"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.iloc[0]["name"] == "col1"
    assert result.iloc[0]["source"] == "input"
    assert result.iloc[0]["dtype"] == "int64"
    assert result.iloc[0]["unique"] == 10
    assert result.iloc[0]["null"] == 0
    assert result.iloc[0]["top"] == 1
    assert result.iloc[0]["freq"] == 1
    assert result.iloc[0]["count"] == 10
    assert result.iloc[0]["mean"] == 5.5
    assert pytest.approx(result.iloc[0]["std"], 0.001) == 3.027
    assert result.iloc[0]["min"] == 1.0
    assert result.iloc[0]["max"] == 10.0
    assert result.iloc[0]["median"] == 5.5
    assert result.iloc[0]["q1"] == 3.250
    assert result.iloc[0]["q2"] == 5.50
    assert result.iloc[0]["q3"] == 7.75
    assert result.iloc[0]["skew"] == 0
    assert pytest.approx(result.iloc[0]["kurtosis"], 0.1) == -1.2
    assert result.iloc[0]["iqr"] == 4.5


def test_inspect_columns_info_single_frame_extended_with_dictionary():
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/statistics/statistics.csv")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_extended_info_bool": True},
    )

    # Adding a dictionary to the input data
    input_df = msg.data["input"].dataframe
    input_df["dictionary"] = [{"key": f"value{i}"} for i in range(len(input_df))]
    msg.data["input"].dataframe = input_df

    results = tools["inspect_columns_info"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.iloc[0]["name"] == "col1"
    assert result.iloc[0]["source"] == "input"
    assert result.iloc[0]["dtype"] == "int64"
    assert result.iloc[0]["unique"] == 10
    assert result.iloc[0]["null"] == 0
    assert result.iloc[0]["top"] == 1
    assert result.iloc[0]["freq"] == 1
    assert result.iloc[0]["count"] == 10
    assert result.iloc[0]["mean"] == 5.5
    assert pytest.approx(result.iloc[0]["std"], 0.001) == 3.027
    assert result.iloc[0]["min"] == 1.0
    assert result.iloc[0]["max"] == 10.0
    assert result.iloc[0]["median"] == 5.5
    assert result.iloc[0]["q1"] == 3.250
    assert result.iloc[0]["q2"] == 5.50
    assert result.iloc[0]["q3"] == 7.75
    assert result.iloc[0]["skew"] == 0
    assert pytest.approx(result.iloc[0]["kurtosis"], 0.1) == -1.2
    assert result.iloc[0]["iqr"] == 4.5


def test_inspect_columns_info_multi_frame():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/statistics/statistics.csv"),
            "other": ServiceData.from_uri("./tests/data/statistics/statistics.csv"),
        }
    )
    results = tools["inspect_columns_info"](msg)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.iloc[0]["name"] == "col1"
    assert result.iloc[0]["source"] == "input"
    assert result.iloc[0]["dtype"] == "int64"
    assert result.iloc[0]["unique"] == 10
    assert result.iloc[0]["null"] == 0

    assert result["source"].unique().tolist() == ["input", "other"]


def test_transform_sample_dataframe_first():
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/statistics/statistics.csv")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 5,
            "dataframe_sampling_method_str": "first",
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.shape[0] == 5
    assert result.shape[1] == 6
    assert result.iloc[0]["col1"] == 1
    assert result.iloc[1]["col1"] == 2
    assert result.iloc[2]["col1"] == 3
    assert result.iloc[3]["col1"] == 4
    assert result.iloc[4]["col1"] == 5


def test_transform_sample_dataframe_last():
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/statistics/statistics.csv")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 5,
            "dataframe_sampling_method_str": "last",
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.shape[0] == 5
    assert result.shape[1] == 6
    assert result.iloc[0]["col1"] == 6
    assert result.iloc[1]["col1"] == 7
    assert result.iloc[2]["col1"] == 8
    assert result.iloc[3]["col1"] == 9
    assert result.iloc[4]["col1"] == 10


def test_transform_sample_dataframe_random():
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/statistics/statistics.csv")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 5,
            "dataframe_sampling_method_str": "random",
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.shape[0] == 5
    assert result.shape[1] == 6
    assert result.iloc[0]["col1"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert result.iloc[1]["col1"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert result.iloc[2]["col1"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert result.iloc[3]["col1"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert result.iloc[4]["col1"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def test_transform_sample_dataframe_random_fraction():
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/statistics/statistics.csv")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 0.33,
            "dataframe_sampling_method_str": "random_fraction",
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.shape[0] == 3
    assert result.shape[1] == 6
    assert result.iloc[0]["col1"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert result.iloc[1]["col1"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert result.iloc[2]["col1"] in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def test_transform_sample_dataframe_empty_dataframe():
    # Create empty dataframe with specific columns and dtypes
    empty_df = pd.DataFrame(
        {
            "col1": pd.Series(dtype="int64"),
            "col2": pd.Series(dtype="float64"),
            "col3": pd.Series(dtype="object"),
            "col4": pd.Series(dtype="bool"),
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=empty_df)}
    )

    # Test with 'first' method
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 5,
            "dataframe_sampling_method_str": "first",
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None
    result = results.data["output"].dataframe
    assert result.empty
    assert list(result.columns) == ["col1", "col2", "col3", "col4"]
    assert result["col1"].dtype == "int64"
    assert result["col2"].dtype == "float64"
    assert result["col3"].dtype == "object"
    assert result["col4"].dtype == "bool"

    # Test with 'last' method
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 5,
            "dataframe_sampling_method_str": "last",
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None
    result = results.data["output"].dataframe
    assert result.empty
    assert list(result.columns) == ["col1", "col2", "col3", "col4"]

    # Test with 'random' method
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 5,
            "dataframe_sampling_method_str": "random",
            "dataframe_random_seed_int": 42,
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None
    result = results.data["output"].dataframe
    assert result.empty
    assert list(result.columns) == ["col1", "col2", "col3", "col4"]

    # Test with 'random_fraction' method
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 0.5,
            "dataframe_sampling_method_str": "random_fraction",
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None
    result = results.data["output"].dataframe
    assert result.empty
    assert list(result.columns) == ["col1", "col2", "col3", "col4"]


def test_transform_sample_dataframe_with_groupby():
    """Test transform_sample_dataframe with groupby functionality."""
    # Create a DataFrame with groups
    df = pd.DataFrame(
        {
            "category": ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
            "value": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "id": range(12),
        }
    )
    msg = ServiceMessage(
        metadata={},
        data={"input": ServiceData(uri="about:blank", dataframe=df)},
    )

    # Test with 'first' method and groupby
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 2,
            "dataframe_sampling_method_str": "first",
            "dataframe_groupby_column_names_list": ["category"],
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    result = results.data["output"].dataframe

    # Should have 2 rows per category (A, B, C) = 6 total
    assert len(result) == 6
    # Check that we have 2 from each category
    assert len(result[result["category"] == "A"]) == 2
    assert len(result[result["category"] == "B"]) == 2
    assert len(result[result["category"] == "C"]) == 2
    # Check that we got the first 2 from each category
    assert list(result[result["category"] == "A"]["value"].values) == [1, 2]
    assert list(result[result["category"] == "B"]["value"].values) == [5, 6]
    assert list(result[result["category"] == "C"]["value"].values) == [9, 10]

    # Test with 'last' method and groupby
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 2,
            "dataframe_sampling_method_str": "last",
            "dataframe_groupby_column_names_list": ["category"],
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    result = results.data["output"].dataframe

    # Should have 2 rows per category (A, B, C) = 6 total
    assert len(result) == 6
    # Check that we got the last 2 from each category
    assert list(result[result["category"] == "A"]["value"].values) == [3, 4]
    assert list(result[result["category"] == "B"]["value"].values) == [7, 8]
    assert list(result[result["category"] == "C"]["value"].values) == [11, 12]

    # Test with 'random' method and groupby
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 2,
            "dataframe_sampling_method_str": "random",
            "dataframe_random_seed_int": 42,
            "dataframe_groupby_column_names_list": ["category"],
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    result = results.data["output"].dataframe

    # Should have 2 rows per category (A, B, C) = 6 total
    assert len(result) == 6
    assert len(result[result["category"] == "A"]) == 2
    assert len(result[result["category"] == "B"]) == 2
    assert len(result[result["category"] == "C"]) == 2

    # Test with 'random_fraction' method and groupby
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 0.5,
            "dataframe_sampling_method_str": "random_fraction",
            "dataframe_random_seed_int": 42,
            "dataframe_groupby_column_names_list": ["category"],
        },
    )
    results = tools["transform_sample_dataframe"](msg, config)
    result = results.data["output"].dataframe

    # Should have 50% from each category (2 rows each) = 6 total
    assert len(result) == 6
    assert len(result[result["category"] == "A"]) == 2
    assert len(result[result["category"] == "B"]) == 2
    assert len(result[result["category"] == "C"]) == 2

    # Test with invalid groupby column
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sample_size": 2,
            "dataframe_sampling_method_str": "first",
            "dataframe_groupby_column_names_list": ["invalid_column"],
        },
    )
    with pytest.raises(ValueError, match="Group by columns not found in DataFrame"):
        tools["transform_sample_dataframe"](msg, config)
