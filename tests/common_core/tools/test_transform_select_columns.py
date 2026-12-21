# standard library
import pytest

# third-party
import pandas as pd

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.transform_select_columns import transform_select_columns


def test_transform_select_columns():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_names_list": ["col1"]},
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 1)


def test_transform_select_columns_missing_column():
    """Test that selecting non-existent columns raises ValueError"""
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_names_list": ["col1", "col4"]},
    )
    with pytest.raises(ValueError) as exc_info:
        transform_select_columns(msg, config)
    assert "The following columns were not found in the DataFrame: ['col4']" in str(
        exc_info.value
    )


def test_transform_select_columns_all_missing():
    """Test that selecting only non-existent columns raises ValueError"""
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_names_list": ["col3", "col4", "col5"]},
    )
    with pytest.raises(ValueError) as exc_info:
        transform_select_columns(msg, config)
    assert (
        "The following columns were not found in the DataFrame: ['col3', 'col4', 'col5']"
        in str(exc_info.value)
    )


def test_transform_select_columns_empty_dataframe():
    """Test that selecting columns from an empty DataFrame raises ValueError"""
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/empty.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_names_list": ["col1"]},
    )
    # Empty DataFrame has no columns, so selecting 'col1' should raise ValueError
    with pytest.raises(ValueError) as exc_info:
        transform_select_columns(msg, config)
    assert "The following columns were not found in the DataFrame: ['col1']" in str(
        exc_info.value
    )


def test_transform_select_columns_drop_only():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_drop_columns_list": ["col2"]},
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 1)
    assert "col1" in results.data["output"].dataframe.columns
    assert "col2" not in results.data["output"].dataframe.columns


def test_transform_select_columns_select_and_drop():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_names_list": ["col1", "col2"],
            "dataframe_drop_columns_list": ["col2"],
        },
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 1)
    assert "col1" in results.data["output"].dataframe.columns
    assert "col2" not in results.data["output"].dataframe.columns


def test_transform_select_columns_no_parameters():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={},
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert list(results.data["output"].dataframe.columns) == ["col1", "col2"]


def test_transform_select_columns_drop_nonexistent():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_drop_columns_list": ["col3", "col4"]},
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert list(results.data["output"].dataframe.columns) == ["col1", "col2"]


def test_transform_select_columns_select_and_drop_with_missing():
    """Test that selecting non-existent columns raises ValueError even when drop is also specified"""
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_names_list": ["col1", "col3"],  # col3 doesn't exist
            "dataframe_drop_columns_list": ["col1"],
        },
    )
    with pytest.raises(ValueError) as exc_info:
        transform_select_columns(msg, config)
    assert "The following columns were not found in the DataFrame: ['col3']" in str(
        exc_info.value
    )


def test_transform_select_columns_empty_dataframe_passthrough():
    """Test that empty DataFrame passes through when no columns are specified"""
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/empty.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={},  # No parameters - should pass through
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (0, 0)
    assert list(results.data["output"].dataframe.columns) == []


def test_transform_select_columns_dynamic_column():
    """Test selecting columns from a DataFrame column containing a list object"""
    # Create a DataFrame with a column containing a list of column names
    df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
            "col3": ["x", "y", "z"],
            "columns_to_select": [
                ["col1", "col2"],
                ["col1", "col2"],
                ["col1", "col2"],
            ],
        }
    )
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_select_column_names_column": "columns_to_select"},
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert set(results.data["output"].dataframe.columns) == {"col1", "col2"}


def test_transform_select_columns_dynamic_column_string():
    """Test selecting columns from a DataFrame column containing a string representation of a list"""
    df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
            "col3": ["x", "y", "z"],
            "columns_to_select": [
                "['col1', 'col2']",
                "['col1', 'col2']",
                "['col1', 'col2']",
            ],
        }
    )
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_select_column_names_column": "columns_to_select"},
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert set(results.data["output"].dataframe.columns) == {"col1", "col2"}


def test_transform_select_columns_dynamic_and_static():
    """Test combining static and dynamic column selection"""
    df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
            "col3": ["x", "y", "z"],
            "col4": [10, 20, 30],
            "columns_to_select": [["col1"], ["col1"], ["col1"]],
        }
    )
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_names_list": ["col2", "col3"],
            "dataframe_select_column_names_column": "columns_to_select",
        },
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 3)
    # Union of both lists
    assert set(results.data["output"].dataframe.columns) == {"col1", "col2", "col3"}


def test_transform_select_columns_dynamic_and_drop():
    """Test dynamic column selection with dropping"""
    df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
            "col3": ["x", "y", "z"],
            "columns_to_select": [
                ["col1", "col2", "col3"],
                ["col1", "col2", "col3"],
                ["col1", "col2", "col3"],
            ],
        }
    )
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_select_column_names_column": "columns_to_select",
            "dataframe_drop_columns_list": ["col3"],
        },
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert set(results.data["output"].dataframe.columns) == {"col1", "col2"}


def test_transform_select_columns_dynamic_column_not_found():
    """Test that missing dynamic column raises ValueError"""
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_select_column_names_column": "nonexistent_column"},
    )
    with pytest.raises(ValueError) as exc_info:
        transform_select_columns(msg, config)
    assert (
        "Column 'nonexistent_column' specified in dataframe_select_column_names_column"
        in str(exc_info.value)
    )


def test_transform_select_columns_dynamic_column_string_and_static():
    """Test combining static and dynamic column selection with string representation"""
    df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
            "col3": ["x", "y", "z"],
            "col4": [10, 20, 30],
            "columns_to_select": ["['col1']", "['col1']", "['col1']"],
        }
    )
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_names_list": ["col2", "col3"],
            "dataframe_select_column_names_column": "columns_to_select",
        },
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 3)
    # Union of both lists
    assert set(results.data["output"].dataframe.columns) == {"col1", "col2", "col3"}


def test_transform_select_columns_dynamic_column_string_and_drop():
    """Test dynamic column selection with dropping using string representation"""
    df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
            "col3": ["x", "y", "z"],
            "columns_to_select": [
                "['col1', 'col2', 'col3']",
                "['col1', 'col2', 'col3']",
                "['col1', 'col2', 'col3']",
            ],
        }
    )
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_select_column_names_column": "columns_to_select",
            "dataframe_drop_columns_list": ["col3"],
        },
    )
    results = transform_select_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert set(results.data["output"].dataframe.columns) == {"col1", "col2"}


def test_transform_select_columns_dynamic_column_not_list():
    """Test that dynamic column must contain a list or valid list string"""
    df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
            "columns_to_select": [123, 456, 789],  # Invalid: integer values
        }
    )
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_select_column_names_column": "columns_to_select"},
    )
    with pytest.raises(ValueError) as exc_info:
        transform_select_columns(msg, config)
    assert "must contain a list" in str(exc_info.value)


def test_transform_select_columns_dynamic_column_invalid_string():
    """Test that invalid string representation raises ValueError"""
    df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
            "columns_to_select": [
                "not_a_list",
                "also_not_a_list",
                "still_not_a_list",
            ],
        }
    )
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_select_column_names_column": "columns_to_select"},
    )
    with pytest.raises(ValueError) as exc_info:
        transform_select_columns(msg, config)
    assert "could not be parsed as a list" in str(exc_info.value)


def test_transform_select_columns_dynamic_column_empty_dataframe():
    """Test that dynamic column selection on empty dataframe returns metadata unchanged"""
    df = pd.DataFrame({"columns_to_select": []})
    msg = ServiceMessage(
        metadata={"test_key": "test_value"},
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        },
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_select_column_names_column": "columns_to_select"},
    )
    results = transform_select_columns(msg, config)
    assert results.metadata.get("test_key") == "test_value"
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (0, 1)
