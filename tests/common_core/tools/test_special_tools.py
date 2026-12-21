"""Tests for special_tools module."""

# standard library
import logging

# third-party
import pandas as pd
import pytest
import numpy as np

# local library
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.special_tools import transform_first_row_to_metadata
from common_core.utils.logger_utils import get_logger


def test_transform_first_row_to_metadata_basic():
    """Test basic extraction of first row to metadata."""
    # Create test dataframe
    test_df = pd.DataFrame(
        {
            "project_id": ["proj_123", "proj_124"],
            "user_name": ["john_doe", "jane_smith"],
            "count": [42, 84],
        }
    )

    # Create input message
    input_msg = ServiceMessage(
        metadata={"existing_key": "existing_value"},
        data={"input": ServiceData(uri="about:blank", dataframe=test_df)},
    )

    # Call the function
    output_msg = transform_first_row_to_metadata(input_msg, ServiceConfig())

    # Verify results
    assert "global" in output_msg.metadata
    assert output_msg.metadata["global"]["project_id"] == "proj_123"
    assert output_msg.metadata["global"]["user_name"] == "john_doe"
    assert output_msg.metadata["global"]["count"] == 42
    assert output_msg.metadata["existing_key"] == "existing_value"

    # Verify dataframe is unchanged
    pd.testing.assert_frame_equal(output_msg.data["output"].dataframe, test_df)


def test_transform_first_row_to_metadata_with_existing_global():
    """Test that existing global metadata is preserved."""
    test_df = pd.DataFrame({"new_key": ["new_value"], "another_key": [123]})

    input_msg = ServiceMessage(
        metadata={
            "global": {"existing_global": "should_remain", "another_existing": 456}
        },
        data={"input": ServiceData(uri="about:blank", dataframe=test_df)},
    )

    output_msg = transform_first_row_to_metadata(input_msg, ServiceConfig())

    # Check existing values are preserved
    assert output_msg.metadata["global"]["existing_global"] == "should_remain"
    assert output_msg.metadata["global"]["another_existing"] == 456

    # Check new values are added
    assert output_msg.metadata["global"]["new_key"] == "new_value"
    assert output_msg.metadata["global"]["another_key"] == 123


def test_transform_first_row_to_metadata_empty_dataframe():
    """Test handling of empty dataframe."""
    empty_df = pd.DataFrame()

    input_msg = ServiceMessage(
        metadata={"global": {"existing": "value"}},
        data={"input": ServiceData(uri="about:blank", dataframe=empty_df)},
    )

    output_msg = transform_first_row_to_metadata(input_msg, ServiceConfig())

    # Global metadata should remain unchanged
    assert output_msg.metadata["global"]["existing"] == "value"
    assert len(output_msg.metadata["global"]) == 1


def test_transform_first_row_to_metadata_numpy_types():
    """Test that numpy types are properly converted."""
    test_df = pd.DataFrame(
        {
            "int_col": [np.int64(42)],
            "float_col": [np.float64(3.14)],
            "bool_col": [np.bool_(True)],
            "str_col": ["regular_string"],
        }
    )

    input_msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=test_df)}
    )

    output_msg = transform_first_row_to_metadata(input_msg, ServiceConfig())

    # Check types are properly converted
    global_meta = output_msg.metadata["global"]
    assert isinstance(global_meta["int_col"], int)
    assert isinstance(global_meta["float_col"], float)
    assert isinstance(global_meta["bool_col"], bool)
    assert isinstance(global_meta["str_col"], str)

    # Check values
    assert global_meta["int_col"] == 42
    assert global_meta["float_col"] == 3.14
    assert global_meta["bool_col"] is True
    assert global_meta["str_col"] == "regular_string"


def test_transform_first_row_to_metadata_special_column_names():
    """Test handling of special characters in column names."""
    test_df = pd.DataFrame(
        {
            "column with spaces": ["value1"],
            "column-with-dashes": ["value2"],
            "column.with.dots": ["value3"],
            "column_with_underscores": ["value4"],
        }
    )

    input_msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=test_df)}
    )

    output_msg = transform_first_row_to_metadata(input_msg, ServiceConfig())

    # All column names should work as keys
    assert output_msg.metadata["global"]["column with spaces"] == "value1"
    assert output_msg.metadata["global"]["column-with-dashes"] == "value2"
    assert output_msg.metadata["global"]["column.with.dots"] == "value3"
    assert output_msg.metadata["global"]["column_with_underscores"] == "value4"


def test_transform_first_row_to_metadata_null_values():
    """Test handling of null values in first row."""
    test_df = pd.DataFrame({"col1": [None], "col2": [pd.NA], "col3": ["actual_value"]})

    input_msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=test_df)}
    )

    output_msg = transform_first_row_to_metadata(input_msg, ServiceConfig())

    # Check how nulls are handled
    global_meta = output_msg.metadata["global"]
    assert global_meta["col1"] is None
    assert global_meta["col2"] is None
    assert global_meta["col3"] == "actual_value"


def test_transform_first_row_to_metadata_complex_types():
    """Test handling of complex types that need string conversion."""
    from datetime import datetime, timedelta

    test_df = pd.DataFrame(
        {
            "datetime": [pd.Timestamp("2024-01-15 10:30:00")],
            "timedelta": [pd.Timedelta(days=2, hours=3)],
            "date": [pd.Timestamp("2024-01-15").date()],
            "complex_obj": [{"nested": "dict"}],  # This should remain as dict
            "bytes_data": [b"hello"],
        }
    )

    input_msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=test_df)}
    )

    output_msg = transform_first_row_to_metadata(input_msg, ServiceConfig())

    # Check conversions
    global_meta = output_msg.metadata["global"]

    # Timestamp should be converted to string
    assert isinstance(global_meta["datetime"], str)
    assert "2024-01-15" in global_meta["datetime"]

    # Timedelta should be converted to string
    assert isinstance(global_meta["timedelta"], str)

    # Date should be converted to string
    assert isinstance(global_meta["date"], str)

    # Dict should remain as dict (JSON serializable)
    assert isinstance(global_meta["complex_obj"], dict)
    assert global_meta["complex_obj"]["nested"] == "dict"

    # Bytes should be converted to string
    assert isinstance(global_meta["bytes_data"], str)
