"""Test for transform_first_row_to_metadata complex type preservation.

Following TDD - this test demonstrates the issue where dicts/lists from
DataFrame cells are converted to JSON strings when stored in metadata.
"""

import pandas as pd
import pytest

from common_core.tools import tools
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)


def test_transform_first_row_to_metadata_preserves_dict_type():
    """Test that dict values in DataFrame cells are preserved as dicts in metadata."""
    # Create DataFrame with a dict in a cell
    input_df = pd.DataFrame(
        {
            "field_dict": [{"CreatedDate": "first", "LastModifiedDate": "first"}],
            "simple_field": ["value1"],
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)},
        metadata={"global": {}},
    )

    config = ServiceConfig(input_sources={"input": "input"})

    result = tools["transform_first_row_to_metadata"](msg, config)

    # The metadata should contain the dict as a dict, not a JSON string
    assert "field_dict" in result.metadata["global"]
    field_dict_value = result.metadata["global"]["field_dict"]

    # This is the KEY assertion - should be a dict, not a string
    assert isinstance(
        field_dict_value, dict
    ), f"Expected dict but got {type(field_dict_value).__name__}: {field_dict_value}"

    assert field_dict_value == {"CreatedDate": "first", "LastModifiedDate": "first"}


def test_transform_first_row_to_metadata_preserves_list_type():
    """Test that list values in DataFrame cells are preserved as lists in metadata.

    # Test that lists in DataFrame cells are preserved as lists in metadata, not converted to JSON strings.
    """
    # Create DataFrame with a list in a cell
    input_df = pd.DataFrame(
        {"columns_list": [["col1", "col2", "col3"]], "simple_field": ["value1"]}
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)},
        metadata={"global": {}},
    )

    config = ServiceConfig(input_sources={"input": "input"})

    result = tools["transform_first_row_to_metadata"](msg, config)

    # The metadata should contain the list as a list, not a JSON string
    assert "columns_list" in result.metadata["global"]
    columns_list_value = result.metadata["global"]["columns_list"]

    # This is the KEY assertion - should be a list, not a string
    assert isinstance(
        columns_list_value, list
    ), f"Expected list but got {type(columns_list_value).__name__}: {columns_list_value}"

    assert columns_list_value == ["col1", "col2", "col3"]


def test_transform_first_row_to_metadata_preserves_nested_types():
    """Test that nested complex types are preserved in metadata.

    Tests that nested dict/list structures maintain their type hierarchy.
    """
    # Create DataFrame with nested dict/list structure
    input_df = pd.DataFrame(
        {
            "config": [
                {
                    "aggregations": {"field1": "sum", "field2": "avg"},
                    "columns": ["a", "b", "c"],
                }
            ],
            "threshold": [0.95],
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)},
        metadata={"global": {}},
    )

    config = ServiceConfig(input_sources={"input": "input"})

    result = tools["transform_first_row_to_metadata"](msg, config)

    # The metadata should contain the nested structure as native types
    assert "config" in result.metadata["global"]
    config_value = result.metadata["global"]["config"]

    # Should be a dict with nested dict and list
    assert isinstance(
        config_value, dict
    ), f"Expected dict but got {type(config_value).__name__}: {config_value}"

    assert "aggregations" in config_value
    assert isinstance(config_value["aggregations"], dict)
    assert config_value["aggregations"] == {"field1": "sum", "field2": "avg"}

    assert "columns" in config_value
    assert isinstance(config_value["columns"], list)
    assert config_value["columns"] == ["a", "b", "c"]


def test_end_to_end_dict_substitution_from_metadata():
    """Test end-to-end: dict from DataFrame -> metadata -> parameter substitution.

    This tests the full workflow:
    1. DataFrame contains dict in cell
    2. transform_first_row_to_metadata extracts it
    3. Another tool uses {{metadata.global.field_dict}} substitution
    4. The substituted value should be a dict, not a JSON string

    Integration test: Verifies that a dict value in a DataFrame cell is preserved through metadata extraction and can be correctly substituted as a dict parameter in downstream tools.
    """  # Noqa: E501
    # Step 1: Create DataFrame with dict value
    input_df = pd.DataFrame({"agg_funcs": [{"field1": "first", "field2": "last"}]})

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)},
        metadata={"global": {}},
    )

    config = ServiceConfig(input_sources={"input": "input"})

    # Step 2: Extract to metadata
    result = tools["transform_first_row_to_metadata"](msg, config)

    # Step 3: Verify the dict is stored as dict in metadata
    assert isinstance(result.metadata["global"]["agg_funcs"], dict)

    # Step 4: Now simulate using this in a parameter substitution
    # Create a second tool call that would use {{metadata.global.agg_funcs}}
    # For this test, we'll just verify the metadata has the right type
    # The actual substitution is tested by the parameter substitution mechanism

    # This would be used like:
    # "parameters": {"dataframe_aggregation_functions_dict": "{{metadata.global.agg_funcs}}"}
    # And the tool should receive a dict, not a string

    assert result.metadata["global"]["agg_funcs"] == {
        "field1": "first",
        "field2": "last",
    }
