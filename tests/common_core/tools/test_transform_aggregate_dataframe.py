"""Tests for transform_aggregate_dataframe function."""

# third-party
import pandas as pd

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.transform_aggregate_dataframe import (
    transform_aggregate_dataframe,
)


def test_transform_aggregate_dataframe_sum():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-aggregation.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["col2"],
            "dataframe_aggregation_functions_dict": {"col1": "sum"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert results.data["output"].dataframe["col1"].tolist() == [3, 2, 6]


def test_transform_aggregate_dataframe_sum_string():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-aggregation.csv"),
        }
    )
    # cast col1 to string
    msg.data["input"].dataframe["col1"] = (
        msg.data["input"].dataframe["col1"].astype(str)
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["col2"],
            "dataframe_aggregation_functions_dict": {"col1": "sum"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert results.data["output"].dataframe["col1"].tolist() == [3, 2, 6]


def test_transform_aggregate_dataframe_concat():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-aggregation.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": [],
            "dataframe_aggregation_functions_dict": {"col2": "concat"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)
    assert results.data["output"].dataframe["col2"].tolist() == ["a b c a c"]


def test_transform_aggregate_dataframe_concat_numeric():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-aggregation.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": [],
            "dataframe_aggregation_functions_dict": {"col1": "concat"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)
    assert results.data["output"].dataframe["col1"].tolist() == ["1 2 3 2 3"]


def test_transform_aggregate_dataframe_min():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-aggregation.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["col2"],
            "dataframe_aggregation_functions_dict": {"col1": "min"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert results.data["output"].dataframe["col1"].tolist() == [1, 2, 3]


def test_transform_aggregate_dataframe_max():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-aggregation.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["col2"],
            "dataframe_aggregation_functions_dict": {"col1": "max"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    assert results.data["output"].dataframe["col1"].tolist() == [2, 2, 3]


def test_transform_aggregate_dataframe_sum_total():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-aggregation.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": [],
            "dataframe_aggregation_functions_dict": {"col1": "sum"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)
    assert results.data["output"].dataframe["col1"].tolist() == [11]


def test_transform_aggregate_dataframe_multi_function():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-aggregation-city.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["city"],
            "dataframe_aggregation_functions_dict": {"income": ["sum", "min", "max"]},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (2, 4)
    assert results.data["output"].dataframe["income_sum"].tolist() == [180000, 80000]
    assert results.data["output"].dataframe["income_min"].tolist() == [50000, 80000]
    assert results.data["output"].dataframe["income_max"].tolist() == [70000, 80000]


def test_transform_aggregate_dataframe_empty_groupby_noncontiguous_index():
    """Test aggregation with no groupby and non-contiguous index.

    This test reproduces the bug where aggregate produces multiple rows
    when the input DataFrame has a non-contiguous index (e.g., [0, 2, 5])
    which commonly occurs in batch execution mode after union/concat operations.
    """
    # Create a DataFrame with non-contiguous index
    df = pd.DataFrame({"metric_column": ["Id", "Name", "Status"]}, index=[0, 2, 5])

    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": [],
            "dataframe_aggregation_functions_dict": {"metric_column": "concat"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    # Should produce exactly 1 row
    assert result_df is not None
    assert len(result_df) == 1, f"Expected 1 row, got {len(result_df)} rows"
    assert result_df.shape == (1, 1), f"Expected shape (1, 1), got {result_df.shape}"

    # Should have standard index [0]
    assert list(result_df.index) == [
        0
    ], f"Expected index [0], got {list(result_df.index)}"

    # Should concatenate all values
    assert result_df.iloc[0]["metric_column"] == "Id Name Status"


def test_transform_aggregate_dataframe_empty_groupby_multiple_columns():
    """Test aggregation with no groupby and multiple aggregation columns.

    This test ensures that when multiple columns are being aggregated
    without groupby, we still get exactly one row.
    """
    df = pd.DataFrame(
        {"col1": ["Id", "Name", "Status"], "col2": ["table1", "table2", "table3"]},
        index=[0, 2, 5],
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": [],
            "dataframe_aggregation_functions_dict": {
                "col1": "concat",
                "col2": "concat",
            },
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    # Should produce exactly 1 row with 2 columns
    assert result_df is not None
    assert len(result_df) == 1, f"Expected 1 row, got {len(result_df)} rows"
    assert result_df.shape == (1, 2), f"Expected shape (1, 2), got {result_df.shape}"

    # Should have standard index [0]
    assert list(result_df.index) == [
        0
    ], f"Expected index [0], got {list(result_df.index)}"

    # Should concatenate all values in both columns
    assert result_df.iloc[0]["col1"] == "Id Name Status"
    assert result_df.iloc[0]["col2"] == "table1 table2 table3"


def test_transform_aggregate_dataframe_first_with_noncontiguous_index():
    """Test 'first' aggregation with non-contiguous index.

    This test verifies that when applying 'first' aggregation to a DataFrame
    with a non-contiguous index and no groupby, the result is a single row
    with the first values for each column and a standard index [0].
    """
    # Create a DataFrame with non-contiguous index
    df = pd.DataFrame(
        {"col1": [10, 20, 30], "col2": ["a", "b", "c"]},
        index=[0, 2, 5],
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": [],
            "dataframe_aggregation_functions_dict": {"col1": "first", "col2": "first"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    # Should produce exactly 1 row with 2 columns
    assert result_df is not None
    assert len(result_df) == 1, f"Expected 1 row, got {len(result_df)} rows"
    assert result_df.shape == (1, 2), f"Expected shape (1, 2), got {result_df.shape}"

    # Should have standard index [0]
    assert list(result_df.index) == [
        0
    ], f"Expected index [0], got {list(result_df.index)}"

    # Should return first values
    assert result_df.iloc[0]["col1"] == 10.0
    assert result_df.iloc[0]["col2"] == "a"


def test_transform_aggregate_dataframe_list_basic():
    """Test list aggregation - collect values into a list."""
    df = pd.DataFrame(
        {
            "email": ["alice@ex.com", "alice@ex.com", "bob@ex.com", "alice@ex.com"],
            "skill": ["Python", "R", "Java", "SQL"],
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
            "dataframe_groupby_column_names_list": ["email"],
            "dataframe_aggregation_functions_dict": {"skill": "list"},
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    # Should produce 2 rows (one per email)
    assert result_df is not None
    assert result_df.shape == (2, 2)

    # Check Alice's skills
    alice_skills = result_df[result_df["email"] == "alice@ex.com"]["skill"].iloc[0]
    assert isinstance(alice_skills, list)
    assert alice_skills == ["Python", "R", "SQL"]

    # Check Bob's skills
    bob_skills = result_df[result_df["email"] == "bob@ex.com"]["skill"].iloc[0]
    assert isinstance(bob_skills, list)
    assert bob_skills == ["Java"]


def test_transform_aggregate_dataframe_list_unique():
    """Test list aggregation with unique=True to remove duplicates."""
    df = pd.DataFrame(
        {
            "email": ["alice@ex.com", "alice@ex.com", "alice@ex.com", "bob@ex.com"],
            "skill": ["Python", "R", "Python", "Java"],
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
            "dataframe_groupby_column_names_list": ["email"],
            "dataframe_aggregation_functions_dict": {"skill": "list"},
            "dataframe_list_unique_bool": True,
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    # Check Alice's skills - should have no duplicates
    alice_skills = result_df[result_df["email"] == "alice@ex.com"]["skill"].iloc[0]
    assert isinstance(alice_skills, list)
    assert alice_skills == ["Python", "R"]  # "Python" appears only once


def test_transform_aggregate_dataframe_list_with_nan():
    """Test list aggregation with NaN values."""
    df = pd.DataFrame(
        {
            "email": ["alice@ex.com", "alice@ex.com", "alice@ex.com", "bob@ex.com"],
            "skill": ["Python", None, "R", "Java"],
        }
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )

    # Test with dropna=True (default)
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["email"],
            "dataframe_aggregation_functions_dict": {"skill": "list"},
            "dataframe_list_dropna_bool": True,
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    # Alice's skills should not include None
    alice_skills = result_df[result_df["email"] == "alice@ex.com"]["skill"].iloc[0]
    assert alice_skills == ["Python", "R"]

    # Test with dropna=False
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["email"],
            "dataframe_aggregation_functions_dict": {"skill": "list"},
            "dataframe_list_dropna_bool": False,
        },
    )
    results2 = transform_aggregate_dataframe(msg, config2)
    result_df2 = results2.data["output"].dataframe

    # Alice's skills should include None
    alice_skills2 = result_df2[result_df2["email"] == "alice@ex.com"]["skill"].iloc[0]
    assert len(alice_skills2) == 3
    assert alice_skills2[0] == "Python"
    assert pd.isna(alice_skills2[1])
    assert alice_skills2[2] == "R"


def test_transform_aggregate_dataframe_dict():
    """Test dict aggregation - create dict from key/value column pairs."""
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2],
            "property_name": ["name", "age", "city", "name", "age"],
            "property_value": ["Alice", "30", "NYC", "Bob", "25"],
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
            "dataframe_groupby_column_names_list": ["user_id"],
            "dataframe_aggregation_functions_dict": {"properties": "dict"},
            "dataframe_dict_key_column_name": "property_name",
            "dataframe_dict_value_column_name": "property_value",
        },
    )
    results = transform_aggregate_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    # Should produce 2 rows (one per user_id)
    assert result_df is not None
    assert result_df.shape == (2, 2)

    # Check user 1's properties
    user1_props = result_df[result_df["user_id"] == 1]["properties"].iloc[0]
    assert isinstance(user1_props, dict)
    assert user1_props == {"name": "Alice", "age": "30", "city": "NYC"}

    # Check user 2's properties
    user2_props = result_df[result_df["user_id"] == 2]["properties"].iloc[0]
    assert isinstance(user2_props, dict)
    assert user2_props == {"name": "Bob", "age": "25"}


def test_transform_aggregate_dataframe_dict_missing_params():
    """Test dict aggregation raises error when key/value columns are missing."""
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2],
            "property_name": ["name", "age", "city", "name", "age"],
            "property_value": ["Alice", "30", "NYC", "Bob", "25"],
        }
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )

    # Missing both key and value columns
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["user_id"],
            "dataframe_aggregation_functions_dict": {"properties": "dict"},
        },
    )

    try:
        transform_aggregate_dataframe(msg, config)
        assert False, "Expected ValueError to be raised"
    except ValueError as e:
        assert "requires both" in str(e)
        assert "dataframe_dict_key_column_name" in str(e)
        assert "dataframe_dict_value_column_name" in str(e)

    # Missing only value column
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["user_id"],
            "dataframe_aggregation_functions_dict": {"properties": "dict"},
            "dataframe_dict_key_column_name": "property_name",
        },
    )

    try:
        transform_aggregate_dataframe(msg, config2)
        assert False, "Expected ValueError to be raised"
    except ValueError as e:
        assert "requires both" in str(e)


def test_explode_then_aggregate_roundtrip():
    """Test that explode -> aggregate with list is inverse operation."""
    from common_core.tools.transform_explode_dataframe import (
        transform_explode_dataframe,
    )

    # Start with aggregated data
    df = pd.DataFrame(
        {
            "email": ["alice@ex.com", "bob@ex.com"],
            "skills": [["Python", "R", "SQL"], ["Java", "C++"]],
        }
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=df),
        }
    )

    # Step 1: Explode
    config_explode = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "skills",
        },
    )
    exploded_results = transform_explode_dataframe(msg, config_explode)
    exploded_df = exploded_results.data["output"].dataframe

    # Verify exploded shape
    assert exploded_df.shape == (5, 2)

    # Step 2: Aggregate back to list
    msg2 = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=exploded_df),
        }
    )
    config_aggregate = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_groupby_column_names_list": ["email"],
            "dataframe_aggregation_functions_dict": {"skills": "list"},
        },
    )
    aggregated_results = transform_aggregate_dataframe(msg2, config_aggregate)
    aggregated_df = aggregated_results.data["output"].dataframe

    # Should get back to original shape
    assert aggregated_df.shape == (2, 2)

    # Check that the lists match the original
    alice_skills = aggregated_df[aggregated_df["email"] == "alice@ex.com"][
        "skills"
    ].iloc[0]
    assert alice_skills == ["Python", "R", "SQL"]

    bob_skills = aggregated_df[aggregated_df["email"] == "bob@ex.com"]["skills"].iloc[0]
    assert bob_skills == ["Java", "C++"]
