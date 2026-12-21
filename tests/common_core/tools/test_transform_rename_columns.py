# standard library
import pytest

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.transform_rename_columns import transform_rename_columns


def test_transform_rename_columns_list():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_names_list": ["new_col1", "new_col2"]},
    )
    results = transform_rename_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert results.data["output"].dataframe.columns.tolist() == ["new_col1", "new_col2"]


def test_transform_rename_columns_dict():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_names_dict": {"col1": "key", "col2": "value"}},
    )

    results = transform_rename_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert results.data["output"].dataframe.columns.tolist() == ["key", "value"]


def test_transform_rename_columns_list_too_short():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_names_list": ["col1"]},
    )

    with pytest.raises(ValueError):
        transform_rename_columns(msg, config)


def test_transform_rename_columns_dict_ignore_extra():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    # only rename column 1; preserve "col2", should be ignored by rename tool
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_names_dict": {"col1": "Column 1"}},
    )

    results = transform_rename_columns(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert results.data["output"].dataframe.columns.tolist() == ["Column 1", "col2"]


def test_transform_rename_columns_list_and_dict_error():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_names_list": ["col1", "col2"],
            "dataframe_column_names_dict": {"col1": "Column 1", "col2": "Column 2"},
        },
    )

    with pytest.raises(ValueError):
        transform_rename_columns(msg, config)


def test_transform_rename_columns_no_parameters_error():
    """Test that ValueError is raised when neither parameter is provided."""
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={},
    )

    with pytest.raises(ValueError) as exc_info:
        transform_rename_columns(msg, config)
    assert "must be provided" in str(exc_info.value)


def test_transform_rename_columns_dict_missing_columns_error():
    """Test that ValueError is raised when dict contains non-existent columns."""
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_names_dict": {
                "col1": "Column 1",
                "nonexistent_col": "Should Fail",
            }
        },
    )

    with pytest.raises(ValueError) as exc_info:
        transform_rename_columns(msg, config)
    assert "not in DataFrame" in str(exc_info.value)
