"""Tests for the transform_pass_through module.

This module contains comprehensive tests for the transform_pass_through function,
which passes the ServiceMessage through unchanged.

TEMPLATE TESTING PATTERNS: This test file demonstrates common testing patterns
for common_core tools. Each test category below shows how to verify different
aspects of tool behavior. Use this as a reference when creating tests for new tools.
"""

# third-party
import pandas as pd

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.transform_pass_through import transform_pass_through

# =============================================================================
# TESTING PATTERN: Basic Functionality Tests
# =============================================================================
# These tests verify the core happy path behavior with typical inputs.
# Every tool should have at least one basic functionality test.


def test_transform_pass_through_basic():
    """Test that transform_pass_through returns the input message unchanged."""
    servicemessage = ServiceMessage(
        data={"simple": ServiceData.from_uri("./tests/data/simple.parquet")}
    )
    result = transform_pass_through(servicemessage)
    assert result == servicemessage
    assert result.data.keys() == {"simple"}


# =============================================================================
# TESTING PATTERN: Object Identity and Behavior Tests
# =============================================================================
# Test whether the tool returns the same object, a copy, or a new object.
# This is important for understanding tool behavior and side effects.


def test_transform_pass_through_returns_same_object():
    """Test that transform_pass_through returns the exact same object reference."""
    msg = ServiceMessage(
        data={"test": ServiceData.from_uri("./tests/data/simple.parquet")}
    )
    result = transform_pass_through(msg)

    # Should be the exact same object, not a copy
    assert result is msg


# =============================================================================
# TESTING PATTERN: Edge Cases - Empty and Null Values
# =============================================================================
# Test behavior with empty inputs, null values, and boundary conditions.
# These tests ensure robust error handling and prevent runtime failures.
#
# IMPORTANT: Note how the @define_tool decorator adds metadata automatically.
# Even with an empty ServiceMessage input, the output will have:
#   - metadata.global (empty dict if not present in input)
#   - metadata.execution (timing information added by decorator)


def test_transform_pass_through_with_empty_message():
    """Test transform_pass_through with empty ServiceMessage."""
    msg = ServiceMessage()
    result = transform_pass_through(msg)

    assert result is msg
    assert result.data == {}
    # Decorator adds execution and global metadata
    assert "execution" in result.metadata
    assert "global" in result.metadata


# =============================================================================
# TESTING PATTERN: Multiple Data Sources
# =============================================================================
# Test tools that work with multiple input sources (e.g., join operations).
# Verify that all input sources are preserved and accessible.


def test_transform_pass_through_with_multiple_data_sources():
    """Test transform_pass_through preserves multiple data sources."""
    msg = ServiceMessage(
        data={
            "source1": ServiceData.from_uri("./tests/data/simple.parquet"),
            "source2": ServiceData.from_uri("./tests/data/simple-bar.csv"),
            "source3": ServiceData(
                uri="test://memory",
                dataframe=pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]}),
            ),
        }
    )

    result = transform_pass_through(msg)

    assert result is msg
    assert len(result.data) == 3
    assert "source1" in result.data
    assert "source2" in result.data
    assert "source3" in result.data
    assert result.data["source3"].dataframe["col1"].tolist() == [1, 2, 3]


# =============================================================================
# TESTING PATTERN: Metadata Preservation
# =============================================================================
# Verify that metadata is correctly preserved through tool execution.
# The @define_tool decorator automatically:
#   - Preserves metadata.global from input to output
#   - Adds/overwrites metadata.execution with timing information
# This is critical for workflow execution and audit trails.


def test_transform_pass_through_preserves_metadata():
    """Test that transform_pass_through preserves all metadata unchanged."""
    global_metadata = {"user_id": "test_user", "project_id": "test_project"}
    custom_metadata = {"key1": "value1", "key2": [1, 2, 3]}

    msg = ServiceMessage(
        data={"test": ServiceData.from_uri("./tests/data/simple.parquet")},
        metadata={"global": global_metadata, "custom": custom_metadata},
    )

    result = transform_pass_through(msg)

    assert result is msg
    assert result.metadata["global"] == global_metadata
    assert result.metadata["custom"] == custom_metadata


# =============================================================================
# TESTING PATTERN: Custom Configuration
# =============================================================================
# Test tools with custom ServiceConfig parameters.
# Verify that parameters, input_sources, and execution_config are handled correctly.


def test_transform_pass_through_with_config():
    """Test that transform_pass_through works with custom config."""
    msg = ServiceMessage(
        data={"test": ServiceData.from_uri("./tests/data/simple.parquet")}
    )
    config = ServiceConfig(
        input_sources={"input": "test"},
        parameters={"some_param": "value"},
        execution_config={"timeout": 30},
    )

    result = transform_pass_through(msg, config)

    # Config doesn't affect the pass-through behavior
    assert result is msg


# =============================================================================
# TESTING PATTERN: Data Integrity
# =============================================================================
# Verify that DataFrame data is preserved exactly without modification.
# Test different data types (int, float, str, bool) and verify type preservation.


def test_transform_pass_through_preserves_dataframe_integrity():
    """Test that DataFrame data is preserved exactly."""
    original_df = pd.DataFrame(
        {
            "int_col": [1, 2, 3, 4, 5],
            "float_col": [1.1, 2.2, 3.3, 4.4, 5.5],
            "str_col": ["a", "b", "c", "d", "e"],
            "bool_col": [True, False, True, False, True],
        }
    )

    msg = ServiceMessage(
        data={"test": ServiceData(uri="test://data", dataframe=original_df.copy())}
    )

    result = transform_pass_through(msg)

    # Verify DataFrame is exactly the same
    pd.testing.assert_frame_equal(result.data["test"].dataframe, original_df)


# =============================================================================
# TESTING PATTERN: Complex Nested Structures
# =============================================================================
# Test handling of complex nested metadata and data structures.
# Verify that deep nesting is preserved correctly.
#
# NOTE: The @define_tool decorator preserves metadata.global but OVERWRITES
# metadata.execution with fresh timing data. This is expected behavior.


def test_transform_pass_through_preserves_complex_metadata():
    """Test that complex nested metadata structures are preserved."""
    complex_metadata = {
        "global": {
            "user": {"id": "123", "name": "Test User", "roles": ["admin", "user"]},
            "project": {
                "id": "proj-456",
                "settings": {"timeout": 30, "retry_count": 3},
            },
        },
        "execution": {"timestamp": "2024-01-01T00:00:00Z", "version": "1.0.0"},
    }

    msg = ServiceMessage(
        data={"test": ServiceData.from_uri("./tests/data/simple.parquet")},
        metadata=complex_metadata.copy(),
    )

    result = transform_pass_through(msg)

    assert result is msg
    # Decorator preserves global metadata but overwrites execution metadata
    assert result.metadata["global"] == complex_metadata["global"]
    assert result.metadata["global"]["user"]["roles"] == ["admin", "user"]
    assert result.metadata["global"]["project"]["settings"]["retry_count"] == 3
    # Execution metadata is set by the decorator
    assert "execution" in result.metadata
    assert "config_check_time" in result.metadata["execution"]
    assert "execution_time" in result.metadata["execution"]


# =============================================================================
# TESTING PATTERN: Null Value Handling
# =============================================================================
# Test behavior with null/None/NaN values in DataFrames.
# Verify that pandas null handling is preserved correctly.
# Use pd.testing.assert_frame_equal for exact comparison including nulls.


def test_transform_pass_through_with_null_values():
    """Test that DataFrames with null values are preserved correctly."""
    df_with_nulls = pd.DataFrame(
        {"col1": [1, None, 3], "col2": ["a", "b", None], "col3": [None, 2.5, 3.5]}
    )

    msg = ServiceMessage(
        data={"nulls": ServiceData(uri="test://nulls", dataframe=df_with_nulls.copy())}
    )

    result = transform_pass_through(msg)

    pd.testing.assert_frame_equal(result.data["nulls"].dataframe, df_with_nulls)
    assert result.data["nulls"].dataframe["col1"].isna()[1]  # Second value is null
    assert result.data["nulls"].dataframe["col2"].isna()[2]  # Third value is null
