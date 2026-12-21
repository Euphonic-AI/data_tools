# standard library
import logging
import pytest
from pathlib import Path
import json

# third-party
import pandas as pd

# local library
import common_core
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.tool_docstring_utilities import (
    generate_docstrings_file,
    get_docstrings,
)
from common_core.tools.documentation_tools import retrieve_eai_tool_docstrings
from common_core.tools.transform_pass_through import transform_pass_through
from common_core.tools.function_tools import (
    join_zip_dataframes,
    join_union_dataframes,
    join_union_all_dataframes,
    intersect_dataframes,
    except_dataframes,
    join_inner_dataframes,
    join_outer_dataframes,
    join_left_dataframes,
    join_right_dataframes,
    join_cross_dataframes,
    transform_sort_dataframe,
)
from common_core.tools.transform_apply_formula import transform_apply_formula
from common_core.tools.input_tools import (
    retrieve_uris,
    transform_generate_dataframe,
)
from common_core.tools import tools
from common_core.utils.logger_utils import get_logger

# Global variables
# Note: I really hate globals and they should be avoided, but python...
# quote: "Global variables are evil" - Linus Torvalds


def test_tools_contract():
    # For each function, check that it has the contract we expect
    tools_list = tools.keys()
    from logging import Logger  # Need for type verification

    for tool in tools_list:
        try:
            assert tools[tool].__annotations__ == {
                "msg": ServiceMessage,
                "config": ServiceConfig,
                "logger": Logger,
                "return": ServiceMessage,
            }
        except AssertionError as e:
            print(f"Tool: {tool} does not have the expected contract")
            raise AssertionError(e)


def test_tools_docstrings():
    """Ensure all tools have meaningful docstrings."""
    MIN_DOCSTRING_LENGTH = 20  # Minimum characters for a meaningful docstring

    for tool_name, tool_func in tools.items():
        # Check docstring exists
        assert tool_func.__doc__ is not None, f"Tool '{tool_name}' has no docstring"

        # Check docstring is not empty
        docstring = tool_func.__doc__.strip()
        assert len(docstring) > 0, f"Tool '{tool_name}' has empty docstring"

        # Check docstring is meaningful (not just a placeholder)
        assert (
            len(docstring) >= MIN_DOCSTRING_LENGTH
        ), f"Tool '{tool_name}' has too short docstring ({len(docstring)} chars): {docstring!r}"


def test_get_docstrings():
    # For each function, check that it has a docstring
    tools_list = tools.keys()

    docstrings = get_docstrings(list(tools.values()))
    for tool in tools_list:
        assert docstrings[tool] == tools[tool].__doc__


def test_generate_docstrings(tmp_path):
    # Ensure the docstrings are generated correctly in a temporary directory
    output_file = tmp_path / "tools_docstrings.md"
    generate_docstrings_file(str(output_file))
    content = output_file.read_text()
    assert "# Common Core Tools Documentation" in content
    assert common_core.__version__ in content
    for tool_name, tool_func in tools.items():
        assert f"# {tool_name}" in content
        assert tool_func.__doc__ in content


def test_retrieve_uris():
    servicemessage = retrieve_uris(
        ServiceMessage(),
        ServiceConfig(parameters={"uri": "./tests/data/simple.parquet"}),
    )

    assert servicemessage.data.keys() == {"output"}
    assert servicemessage.data["output"].uri == "./tests/data/simple.parquet"
    assert servicemessage.data["output"].dataframe is not None
    assert servicemessage.data["output"].dataframe.equals(
        ServiceData.from_uri("./tests/data/simple.parquet").dataframe
    )


def test_join_zip_dataframes():
    msg = ServiceMessage(
        data={
            "input1": ServiceData.from_uri("./tests/data/simple.parquet"),
            "input2": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input1": "input1", "input2": "input2"},
    )
    results = join_zip_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 4)
    # Check column names - duplicate columns should be prefixed
    columns = results.data["output"].dataframe.columns.tolist()
    assert "input1.col1" in columns
    assert "input1.col2" in columns
    assert "input2.col1" in columns
    assert "input2.col2" in columns


def test_join_zip_dataframes_with_different_columns():
    msg = ServiceMessage(
        data={
            "input1": ServiceData.from_uri("./tests/data/simple.parquet"),
            "input2": ServiceData.from_uri("./tests/data/simple-bar.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input1": "input1", "input2": "input2"},
    )
    results = join_zip_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 4)

    # Check column names - no duplicates, so all keep original names
    columns = results.data["output"].dataframe.columns.tolist()
    assert columns == ["col1", "col2", "category", "value"]


def test_join_zip_dataframes_with_input_source_names():
    msg = ServiceMessage(
        data={
            "input1": ServiceData.from_uri("./tests/data/simple.parquet"),
            "input2": ServiceData.from_uri("./tests/data/simple-bar.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"simple": "input1", "simple-bar": "input2"},
    )
    results = join_zip_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 4)

    # Check column names - no duplicates, so all keep original names
    # Source names (simple, simple-bar) are used for prefixing only when there are duplicates
    columns = results.data["output"].dataframe.columns.tolist()
    assert columns == ["col1", "col2", "category", "value"]


def test_join_zip_dataframes_auto_detect_single():
    """Test automatic detection when only one dataframe provided"""
    msg = ServiceMessage(
        data={
            "df1": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig()  # No input_sources specified
    results = join_zip_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)
    columns = results.data["output"].dataframe.columns.tolist()
    assert "col1" in columns
    assert "col2" in columns


def test_join_zip_dataframes_auto_detect_multiple():
    """Test automatic detection of all dataframes when no input_sources specified"""
    msg = ServiceMessage(
        data={
            "df1": ServiceData.from_uri("./tests/data/simple.parquet"),
            "df2": ServiceData.from_uri("./tests/data/simple-bar.csv"),
        }
    )
    config = ServiceConfig()  # No input_sources specified - decorator will auto-map
    results = join_zip_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 4)
    # Check that column names are preserved (no prefixes for unique columns)
    columns = results.data["output"].dataframe.columns.tolist()
    assert "col1" in columns
    assert "col2" in columns
    assert "category" in columns
    assert "value" in columns


def test_join_zip_dataframes_duplicate_columns():
    """Test that duplicate columns get proper suffixes"""
    # Create test data with duplicate column names
    df1 = pd.DataFrame({"col1": [1, 2, 3], "common": ["a", "b", "c"]})
    df2 = pd.DataFrame({"col1": [4, 5, 6], "common": ["d", "e", "f"]})
    df3 = pd.DataFrame({"col1": [7, 8, 9], "unique": ["x", "y", "z"]})

    msg = ServiceMessage(
        data={
            "df1": ServiceData(uri="about:blank", dataframe=df1),
            "df2": ServiceData(uri="about:blank", dataframe=df2),
            "df3": ServiceData(uri="about:blank", dataframe=df3),
        }
    )
    # Must provide input_sources when multiple DataFrames due to decorator constraints
    config = ServiceConfig(input_sources={"df1": "df1", "df2": "df2", "df3": "df3"})
    results = join_zip_dataframes(msg, config)

    result_df = results.data["output"].dataframe
    assert result_df is not None
    assert result_df.shape == (3, 6)  # 3 rows, 6 columns total (5 prefixed + 1 unique)

    # Check column naming - duplicates should be prefixed
    columns = result_df.columns.tolist()
    assert "df1.col1" in columns  # Prefixed due to duplicate
    assert "df2.col1" in columns  # Prefixed due to duplicate
    assert "df3.col1" in columns  # Prefixed due to duplicate
    assert "df1.common" in columns  # Prefixed due to duplicate
    assert "df2.common" in columns  # Prefixed due to duplicate
    assert "unique" in columns  # Only one occurrence - no prefix

    # Verify data integrity
    assert result_df["df1.col1"].tolist() == [1, 2, 3]
    assert result_df["df2.col1"].tolist() == [4, 5, 6]
    assert result_df["df3.col1"].tolist() == [7, 8, 9]


def test_join_zip_dataframes_empty_data():
    """Test handling of empty message data"""
    msg = ServiceMessage(data={})
    config = ServiceConfig(input_sources={})  # Empty input sources
    with pytest.raises(ValueError, match="No dataframes to concatenate"):
        join_zip_dataframes(msg, config)


def test_join_zip_dataframes_missing_source():
    """Test error when specified input source doesn't exist"""
    msg = ServiceMessage(
        data={
            "df1": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"source1": "df1", "source2": "df2"}  # df2 doesn't exist
    )
    with pytest.raises(ValueError, match="Input source 'df2' not found"):
        join_zip_dataframes(msg, config)


def test_join_zip_dataframes_misaligned_indexes():
    """Test that indexes are ignored when zipping dataframes with misaligned indexes"""
    # Create two dataframes with different indexes
    df1 = pd.DataFrame({"col1": ["A", "B"], "col2": [1, 2]}, index=[0, 1])
    df2 = pd.DataFrame({"col3": ["X", "Y"], "col4": [10, 20]}, index=[5, 6])

    msg = ServiceMessage(
        data={
            "input1": ServiceData(uri="about:blank", dataframe=df1),
            "input2": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"input1": "input1", "input2": "input2"},
    )
    results = join_zip_dataframes(msg, config)

    # Should produce a single dataframe with 2 rows, not 4 rows
    assert results.data["output"].dataframe.shape == (2, 4)

    # Check that the data is correctly aligned by position, not index
    result_df = results.data["output"].dataframe
    assert result_df.iloc[0]["col1"] == "A"
    assert result_df.iloc[0]["col3"] == "X"
    assert result_df.iloc[1]["col1"] == "B"
    assert result_df.iloc[1]["col3"] == "Y"


def test_join_union_dataframes():
    msg = ServiceMessage(
        data={
            "dark": ServiceData.from_uri("./tests/data/simple.csv"),
            "night": ServiceData.from_uri("./tests/data/simple.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input1": "dark", "input2": "night"},
    )
    results = join_union_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (6, 2)


def test_join_union_dataframes_from_json():
    json_data = json.load(open("./tests/data/union.json"))
    tmp_df1 = pd.DataFrame(
        json_data["message"]["data"]["load-chart-data.output"]["dataframe"]
    )
    tmp_df2 = pd.DataFrame(
        json_data["message"]["data"]["load-domain.output"]["dataframe"]
    )
    msg = ServiceMessage(
        data={
            "chart": ServiceData(uri="about:blank", dataframe=tmp_df1),
            "domain": ServiceData(uri="about:blank", dataframe=tmp_df2),
        }
    )
    config = ServiceConfig(
        input_sources={"input1": "chart", "input2": "domain"},
    )
    results = join_union_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (103, 4)


def test_join_inner_dataframes_basic():
    msg = ServiceMessage(
        data={
            "left_df": ServiceData.from_uri("./tests/data/join-test-left.csv"),
            "right_df": ServiceData.from_uri("./tests/data/join-test-right.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left_df", "right": "right_df"},
        parameters={
            "dataframe_left_on_list": "first_name",
            "dataframe_right_on_list": "first_name",
        },
    )
    results = join_inner_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (2, 5)


def test_join_inner_dataframes_multi_key():
    msg = ServiceMessage(
        data={
            "left_df": ServiceData.from_uri("./tests/data/join-test-left.csv"),
            "right_df": ServiceData.from_uri("./tests/data/join-test-right.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left_df", "right": "right_df"},
        parameters={
            "dataframe_left_on_list": ["first_name", "last_name"],
            "dataframe_right_on_list": ["first_name", "last_name"],
        },
    )
    results = join_inner_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 4)


def test_join_outer_dataframes_basic():
    msg = ServiceMessage(
        data={
            "left_df": ServiceData.from_uri("./tests/data/simple.csv"),
            "right_df": ServiceData.from_uri("./tests/data/simple-bar.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left_df", "right": "right_df"},
        parameters={
            "dataframe_left_on_list": "col2",
            "dataframe_right_on_list": "category",
        },
    )
    results = join_outer_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 4)


def test_join_outer_dataframes_missing_records():
    msg = ServiceMessage(
        data={
            "left": ServiceData.from_uri(
                "./tests/data/full-outer-join-dataframes/left.csv"
            ),
            "right": ServiceData.from_uri(
                "./tests/data/full-outer-join-dataframes/right.csv"
            ),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={"dataframe_left_on_list": "key", "dataframe_right_on_list": "key"},
    )
    results = join_outer_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (6, 5)


def test_join_outer_dataframes_multikey_join():
    msg = ServiceMessage(
        data={
            "left": ServiceData.from_uri(
                "./tests/data/full-outer-join-dataframes/leftm.csv"
            ),
            "right": ServiceData.from_uri(
                "./tests/data/full-outer-join-dataframes/rightm.csv"
            ),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": ["first_name", "last_name"],
            "dataframe_right_on_list": ["first", "last"],
        },
    )
    results = join_outer_dataframes(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (7, 7)


def test_transform_generate_dataframe():
    msg = ServiceMessage(data={})
    config = ServiceConfig(
        parameters={
            "dataframe_data_list": [
                {"col1": 1, "col2": "a"},
                {"col1": 2, "col2": "b"},
                {"col1": 3, "col2": "c"},
            ]
        }
    )
    results = transform_generate_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (3, 2)


def test_retrieve_eai_tool_docstrings():
    msg = ServiceMessage(data={})
    config = ServiceConfig()
    result = retrieve_eai_tool_docstrings(msg, config)
    assert result.data["output"].dataframe is not None
    assert result.data["output"].dataframe.shape[0] > 1


def test_retrieve_eai_tool_docstrings_merge_docstrings():
    msg = ServiceMessage(data={})
    config = ServiceConfig(parameters={"merge_docstrings": True})
    result = retrieve_eai_tool_docstrings(msg, config)
    assert result.data["output"].dataframe is not None
    assert result.data["output"].dataframe.shape[0] == 1


# --- Test Setup ---
# Sample data for testing multiple scenarios
test_data = {"col_a": ["X", "Y", "Z"], "col_b": [100, 200, 300]}
input_df_for_tests = pd.DataFrame(test_data)
# --- End Test Setup ---


def test_transform_add_row_number_default_start():
    """Tests adding a row number column with the default starting index (0)."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=input_df_for_tests.copy())
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_new_column_name": "row_index",
            # Note: dataframe_start_index is intentionally omitted to test default
        },
    )

    # Execute the function (assuming it's directly available)
    results = tools["transform_add_row_number"](msg, config)

    # Basic check for output structure
    assert "output" in results.data
    assert isinstance(results.data["output"], ServiceData)
    assert results.data["output"].dataframe is not None

    result_df = results.data["output"].dataframe
    new_col_name = "row_index"
    expected_values = [0, 1, 2]  # Default start is 0

    # --- Assertions ---
    # 1. Check new column exists
    assert (
        new_col_name in result_df.columns
    ), f"Column '{new_col_name}' not found in output."

    # 2. Check number of columns increased by 1
    assert (
        len(result_df.columns) == len(input_df_for_tests.columns) + 1
    ), "Incorrect number of columns in output."

    # 3. Check the values in the new column
    assert (
        result_df[new_col_name].tolist() == expected_values
    ), f"Values in '{new_col_name}' are incorrect."
    assert (
        result_df[new_col_name].dtype == "int64"
    ), f"'{new_col_name}' column data type is not integer."

    # 4. Check that original columns and data are preserved
    for col in input_df_for_tests.columns:
        assert col in result_df.columns, f"Original column '{col}' missing from output."
        # Use pandas testing utility for robust comparison
        pd.testing.assert_series_equal(
            input_df_for_tests[col],
            result_df[col],
            check_names=False,  # Service function might not preserve original Series name
            check_dtype=True,  # Ensure data types didn't change
        )


def test_transform_add_row_number_custom_start():
    """Tests adding a row number column with a custom starting index (1)."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(uri="about:blank", dataframe=input_df_for_tests.copy())
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_new_column_name": "record_id",
            "dataframe_start_index": 1,  # Custom start index
        },
    )

    # Execute the function
    results = tools["transform_add_row_number"](msg, config)

    # Basic check for output structure
    assert "output" in results.data
    assert isinstance(results.data["output"], ServiceData)
    assert results.data["output"].dataframe is not None

    result_df = results.data["output"].dataframe
    new_col_name = "record_id"
    expected_values = [1, 2, 3]  # Custom start is 1

    # --- Assertions ---
    # 1. Check new column exists
    assert (
        new_col_name in result_df.columns
    ), f"Column '{new_col_name}' not found in output."

    # 2. Check number of columns increased by 1
    assert (
        len(result_df.columns) == len(input_df_for_tests.columns) + 1
    ), "Incorrect number of columns in output."

    # 3. Check the values in the new column
    assert (
        result_df[new_col_name].tolist() == expected_values
    ), f"Values in '{new_col_name}' are incorrect."
    assert (
        result_df[new_col_name].dtype == "int64"
    ), f"'{new_col_name}' column data type is not integer."

    # 4. Check that original columns and data are preserved
    for col in input_df_for_tests.columns:
        assert col in result_df.columns, f"Original column '{col}' missing from output."
        pd.testing.assert_series_equal(
            input_df_for_tests[col], result_df[col], check_names=False, check_dtype=True
        )


# --- Test Setup ---
# Sample data for testing transpose scenarios
test_data_T = {"col_X": [1, 10], "col_Y": [2.5, 25.0], "col_Z": ["A", "B"]}
# Use a named index for more thorough testing
index_T = pd.Index(["row_1", "row_2"], name="Original_Index")
input_df_for_T_tests = pd.DataFrame(test_data_T, index=index_T)
# --- End Test Setup ---


def test_transform_transpose_dataframe_simple():
    """Tests simple transpose (.T) with no optional parameters."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_T_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={},  # No optional parameters specified
    )

    # Execute the function
    # results = tools["transform_transpose_dataframe"](msg, config)
    results = tools["transform_transpose_dataframe"](msg, config)

    # Basic check for output structure
    assert "output" in results.data
    assert isinstance(results.data["output"], ServiceData)
    assert results.data["output"].dataframe is not None

    result_df = results.data["output"].dataframe

    # --- Assertions ---
    # 1. Check shape (rows and columns swapped)
    assert result_df.shape == (3, 2), "Shape of transposed DataFrame is incorrect."

    # 2. Check new index (should be original columns)
    expected_index = pd.Index(["col_X", "col_Y", "col_Z"])
    pd.testing.assert_index_equal(result_df.index, expected_index, check_names=False)
    assert result_df.index.name is None, "Transposed index name should be None."

    # 3. Check new columns (should be original index values)
    expected_columns = pd.Index(
        ["row_1", "row_2"], name="Original_Index"
    )  # Name comes from original index
    pd.testing.assert_index_equal(result_df.columns, expected_columns)

    # 4. Check values using expected DataFrame
    # Note: Dtypes will likely become 'object' because original rows mixed types
    expected_data = {"row_1": [1, 2.5, "A"], "row_2": [10, 25.0, "B"]}
    expected_df = pd.DataFrame(expected_data, index=expected_index).astype(object)
    # Adjust expected columns to match the name from original index
    expected_df.columns = expected_columns

    pd.testing.assert_frame_equal(
        result_df, expected_df, check_dtype=False
    )  # Dtypes change, so check_dtype=False


def test_transform_transpose_dataframe_reset():
    """Tests transpose with dataframe_reset_index_bool set to True."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_T_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_reset_index_bool": True
            # dataframe_index_name_str omitted - should use default 'index'
        },
    )

    # Execute the function
    results = tools["transform_transpose_dataframe"](msg, config)

    # Basic check
    assert "output" in results.data and results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # --- Assertions ---
    # 1. Check shape (index becomes column, adds 1 col compared to simple T)
    assert result_df.shape == (3, 3), "Shape after transpose and reset is incorrect."

    # 2. Check new index (should be default RangeIndex)
    expected_index = pd.RangeIndex(start=0, stop=3, step=1)
    pd.testing.assert_index_equal(result_df.index, expected_index)

    # 3. Check columns (original columns + new 'index' column)
    expected_columns = [
        "index",
        "row_1",
        "row_2",
    ]  # Default name for reset index column
    assert result_df.columns.tolist() == expected_columns

    # 4. Check values in the new 'index' column (original column names)
    assert result_df["index"].tolist() == ["col_X", "col_Y", "col_Z"]

    # 5. Check remaining data values
    # Select original data columns and compare (use .loc to be safe with labels)
    # Original data cols: 'row_1', 'row_2'
    # Original index (now in 'index' col): 'col_X', 'col_Y', 'col_Z'
    assert (
        result_df.loc[0, "row_1"] == 1
    )  # Corresponds to input_df_for_T_tests.loc['row_1', 'col_X']
    assert (
        result_df.loc[1, "row_1"] == 2.5
    )  # Corresponds to input_df_for_T_tests.loc['row_1', 'col_Y']
    assert (
        result_df.loc[2, "row_1"] == "A"
    )  # Corresponds to input_df_for_T_tests.loc['row_1', 'col_Z']
    assert (
        result_df.loc[0, "row_2"] == 10
    )  # Corresponds to input_df_for_T_tests.loc['row_2', 'col_X']
    assert (
        result_df.loc[1, "row_2"] == 25.0
    )  # Corresponds to input_df_for_T_tests.loc['row_2', 'col_Y']
    assert (
        result_df.loc[2, "row_2"] == "B"
    )  # Corresponds to input_df_for_T_tests.loc['row_2', 'col_Z']


def test_transform_transpose_dataframe_reset_named():
    """Tests transpose with reset_index=True and a custom index name."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_T_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_reset_index_bool": True,
            "dataframe_index_name_str": "Original_Columns",  # Custom name
        },
    )

    # Execute the function
    results = tools["transform_transpose_dataframe"](msg, config)

    # Basic check
    assert "output" in results.data and results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # --- Assertions ---
    # 1. Check shape
    assert result_df.shape == (
        3,
        3,
    ), "Shape after transpose and reset/rename is incorrect."

    # 2. Check new index (should be default RangeIndex)
    expected_index = pd.RangeIndex(start=0, stop=3, step=1)
    pd.testing.assert_index_equal(result_df.index, expected_index)

    # 3. Check columns (includes the custom named column)
    expected_columns = ["Original_Columns", "row_1", "row_2"]
    assert result_df.columns.tolist() == expected_columns

    # 4. Check values in the new 'Original_Columns' column
    assert result_df["Original_Columns"].tolist() == ["col_X", "col_Y", "col_Z"]

    # 5. Check remaining data values (same as previous test)
    assert result_df.loc[0, "row_1"] == 1
    assert result_df.loc[1, "row_1"] == 2.5
    assert result_df.loc[2, "row_1"] == "A"
    assert result_df.loc[0, "row_2"] == 10
    assert result_df.loc[1, "row_2"] == 25.0
    assert result_df.loc[2, "row_2"] == "B"


# --- Test Setup ---
# Sample data for sorting tests
sales_data = {
    "city": ["New York", "London", "New York", "London", "New York", "Tokyo"],
    "product": ["Laptop", "Tablet", "Tablet", "Laptop", "Phone", "Phone"],
    "sales": [1500, 800, 900, 1200, 1100, 1300],
    "quantity": [5, 3, 4, 4, 6, 7],
}
input_df_for_sort_tests = pd.DataFrame(sales_data)
# --- End Test Setup ---


def test_transform_sort_dataframe_single_asc():
    """Tests sorting by a single column in ascending order."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_sort_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sort_list": [{"sort_column_name": "sales", "sort_order": "ASC"}]
        },
    )

    results = transform_sort_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    expected_sales_order = [800, 900, 1100, 1200, 1300, 1500]
    assert result_df["sales"].tolist() == expected_sales_order


def test_transform_sort_dataframe_single_desc():
    """Tests sorting by a single column in descending order."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_sort_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sort_list": [{"sort_column_name": "sales", "sort_order": "DESC"}]
        },
    )

    results = transform_sort_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    expected_sales_order = [1500, 1300, 1200, 1100, 900, 800]
    assert result_df["sales"].tolist() == expected_sales_order


def test_transform_sort_dataframe_multi_column_mixed_order():
    """Tests sorting by multiple columns with mixed ascending and descending orders."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_sort_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sort_list": [
                {"sort_column_name": "city", "sort_order": "ASC"},
                {"sort_column_name": "sales", "sort_order": "DESC"},
            ]
        },
    )

    results = transform_sort_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    # Expected order: London (sorted by sales DESC), New York (sorted by sales DESC), Tokyo
    expected_df = pd.DataFrame(
        {
            "city": ["London", "London", "New York", "New York", "New York", "Tokyo"],
            "product": ["Laptop", "Tablet", "Laptop", "Phone", "Tablet", "Phone"],
            "sales": [1200, 800, 1500, 1100, 900, 1300],
            "quantity": [4, 3, 5, 6, 4, 7],
        }
    )

    pd.testing.assert_frame_equal(result_df, expected_df)


def test_transform_sort_dataframe_invalid_column_name():
    """Tests that the function raises a ValueError for a non-existent sort column."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_sort_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sort_list": [
                {"sort_column_name": "non_existent_col", "sort_order": "ASC"}
            ]
        },
    )

    with pytest.raises(ValueError) as excinfo:
        transform_sort_dataframe(msg, config)
    assert "Sort keys not found in DataFrame columns" in str(excinfo.value)


def test_transform_sort_dataframe_invalid_sort_order():
    """Tests that the function raises a ValueError for an invalid sort_order string."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_sort_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sort_list": [
                {"sort_column_name": "city", "sort_order": "INVALID_ORDER"}
            ]
        },
    )

    with pytest.raises(ValueError) as excinfo:
        transform_sort_dataframe(msg, config)
    assert "Invalid sort_order 'INVALID_ORDER'" in str(excinfo.value)


def test_transform_sort_dataframe_empty_dataframe():
    """Tests sorting an empty DataFrame, which should result in an empty DataFrame."""
    empty_df = pd.DataFrame(columns=["city", "product", "sales", "quantity"])
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=empty_df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sort_list": [{"sort_column_name": "city", "sort_order": "ASC"}]
        },
    )

    results = transform_sort_dataframe(msg, config)
    result_df = results.data["output"].dataframe

    assert result_df.empty
    assert list(result_df.columns) == ["city", "product", "sales", "quantity"]


def test_transform_sort_dataframe_malformed_sort_list():
    """Tests that a ValueError is raised if the sort list is not a list of dicts."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_sort_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_sort_list": ["city", "sales"]},  # Incorrect format
    )

    with pytest.raises(ValueError) as excinfo:
        transform_sort_dataframe(msg, config)
    assert "must be a dictionary" in str(excinfo.value)


def test_transform_sort_dataframe_missing_keys_in_dict():
    """Tests that a ValueError is raised if a dict in the sort list is missing required keys."""
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank", dataframe=input_df_for_sort_tests.copy()
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_sort_list": [
                {"sort_column_name": "city"},  # Missing 'sort_order'
            ]
        },
    )

    with pytest.raises(ValueError) as excinfo:
        transform_sort_dataframe(msg, config)
    assert "must be a dictionary with 'sort_column_name' and 'sort_order' keys" in str(
        excinfo.value
    )


# ==================== Tests for Missing DataFrame Operations ====================


def test_join_union_all_dataframes_basic():
    """Test basic join_union_all_dataframes with duplicates preserved."""
    # Create test DataFrames with some duplicate rows
    df1 = pd.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]}
    )
    df2 = pd.DataFrame(
        {"id": [2, 3, 4], "name": ["Bob", "Charlie", "David"], "age": [30, 35, 40]}
    )

    msg = ServiceMessage(
        data={
            "input1": ServiceData(uri="about:blank", dataframe=df1),
            "input2": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"input1": "input1", "input2": "input2"},
    )

    result = join_union_all_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 6  # Should have all 6 rows (3 + 3) with duplicates
    assert list(output_df["name"]) == [
        "Alice",
        "Bob",
        "Charlie",
        "Bob",
        "Charlie",
        "David",
    ]


def test_join_union_all_dataframes_multiple():
    """Test join_union_all_dataframes with more than 2 DataFrames."""
    df1 = pd.DataFrame({"col": ["a", "b"]})
    df2 = pd.DataFrame({"col": ["c", "d"]})
    df3 = pd.DataFrame({"col": ["e", "f"]})

    msg = ServiceMessage(
        data={
            "df1": ServiceData(uri="about:blank", dataframe=df1),
            "df2": ServiceData(uri="about:blank", dataframe=df2),
            "df3": ServiceData(uri="about:blank", dataframe=df3),
        }
    )
    config = ServiceConfig(
        input_sources={"input1": "df1", "input2": "df2", "input3": "df3"},
    )

    result = join_union_all_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 6
    assert list(output_df["col"]) == ["a", "b", "c", "d", "e", "f"]


def test_join_union_all_dataframes_empty():
    """Test join_union_all_dataframes with empty DataFrame."""
    df1 = pd.DataFrame({"col": [1, 2, 3]})
    df2 = pd.DataFrame({"col": []})  # Empty DataFrame with same column

    msg = ServiceMessage(
        data={
            "df1": ServiceData(uri="about:blank", dataframe=df1),
            "df2": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"input1": "df1", "input2": "df2"},
    )

    result = join_union_all_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 3  # Should only have rows from df1


def test_intersect_dataframes_basic():
    """Test basic intersect_dataframes functionality."""
    df1 = pd.DataFrame(
        {"id": [1, 2, 3, 4], "name": ["Alice", "Bob", "Charlie", "David"]}
    )
    df2 = pd.DataFrame({"id": [2, 3, 5], "name": ["Bob", "Charlie", "Eve"]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=df1),
            "right": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
    )

    result = intersect_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 2  # Only Bob and Charlie are in both
    assert set(output_df["name"].tolist()) == {"Bob", "Charlie"}


def test_intersect_dataframes_no_common():
    """Test intersect_dataframes with no common rows."""
    df1 = pd.DataFrame({"col": [1, 2, 3]})
    df2 = pd.DataFrame({"col": [4, 5, 6]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=df1),
            "right": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
    )

    result = intersect_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 0  # No common rows


def test_intersect_dataframes_duplicates():
    """Test intersect_dataframes handling of duplicate rows."""
    df1 = pd.DataFrame({"col": [1, 1, 2, 2, 3]})
    df2 = pd.DataFrame({"col": [1, 2, 2, 4]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=df1),
            "right": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
    )

    result = intersect_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    # Intersection should remove duplicates
    assert len(output_df) == 2  # Only unique values 1 and 2
    assert set(output_df["col"].tolist()) == {1, 2}


def test_except_dataframes_basic():
    """Test basic except_dataframes (set difference)."""
    df1 = pd.DataFrame(
        {"id": [1, 2, 3, 4], "name": ["Alice", "Bob", "Charlie", "David"]}
    )
    df2 = pd.DataFrame({"id": [2, 3], "name": ["Bob", "Charlie"]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=df1),
            "right": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
    )

    result = except_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 2  # Alice and David are not in df2
    assert set(output_df["name"].tolist()) == {"Alice", "David"}


def test_except_dataframes_complete_overlap():
    """Test except_dataframes with complete overlap (empty result)."""
    df1 = pd.DataFrame({"col": [1, 2, 3]})
    df2 = pd.DataFrame({"col": [1, 2, 3, 4, 5]})  # df2 contains all of df1

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=df1),
            "right": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
    )

    result = except_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 0  # All df1 rows are in df2


def test_except_dataframes_order_matters():
    """Test that except_dataframes order matters (A-B != B-A)."""
    df1 = pd.DataFrame({"col": [1, 2, 3]})
    df2 = pd.DataFrame({"col": [2, 3, 4]})

    # Test A - B
    msg1 = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=df1),
            "right": ServiceData(uri="about:blank", dataframe=df2),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
    )

    result1 = except_dataframes(msg1, config)
    output_df1 = result1.data["output"].dataframe

    # Test B - A
    msg2 = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=df2),
            "right": ServiceData(uri="about:blank", dataframe=df1),
        }
    )

    result2 = except_dataframes(msg2, config)
    output_df2 = result2.data["output"].dataframe

    assert len(output_df1) == 1  # Only 1 is in df1 but not df2
    assert output_df1["col"].iloc[0] == 1
    assert len(output_df2) == 1  # Only 4 is in df2 but not df1
    assert output_df2["col"].iloc[0] == 4


def test_join_left_dataframes_basic():
    """Test basic left join functionality."""
    left_df = pd.DataFrame({"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"]})
    right_df = pd.DataFrame({"id": [2, 3, 4], "salary": [50000, 60000, 70000]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": "id",
            "dataframe_right_on_list": "id",
        },
    )

    result = join_left_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 3  # All rows from left
    assert "name" in output_df.columns
    assert "salary" in output_df.columns
    # Alice (id=1) should have NaN salary
    assert pd.isna(output_df[output_df["id"] == 1]["salary"].iloc[0])
    # Bob and Charlie should have salaries
    assert output_df[output_df["id"] == 2]["salary"].iloc[0] == 50000


def test_join_left_dataframes_multi_key():
    """Test left join with multiple join keys."""
    left_df = pd.DataFrame(
        {
            "first": ["John", "Jane", "Bob"],
            "last": ["Doe", "Smith", "Brown"],
            "age": [30, 25, 35],
        }
    )
    right_df = pd.DataFrame(
        {
            "first": ["Jane", "Bob", "Alice"],
            "last": ["Smith", "Brown", "Jones"],
            "dept": ["HR", "IT", "Sales"],
        }
    )

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": ["first", "last"],
            "dataframe_right_on_list": ["first", "last"],
        },
    )

    result = join_left_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 3  # All rows from left
    # John Doe should have NaN dept
    john_row = output_df[(output_df["first"] == "John") & (output_df["last"] == "Doe")]
    assert pd.isna(john_row["dept"].iloc[0])


def test_join_left_dataframes_unmatched():
    """Test left join with no matches (all NaN in right columns)."""
    left_df = pd.DataFrame({"id": [1, 2, 3], "name": ["A", "B", "C"]})
    right_df = pd.DataFrame({"id": [4, 5, 6], "value": [100, 200, 300]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": "id",
            "dataframe_right_on_list": "id",
        },
    )

    result = join_left_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 3
    assert output_df["value"].isna().all()  # All values should be NaN


def test_join_left_dataframes_suffixes():
    """Test left join with column name conflicts requiring suffixes."""
    left_df = pd.DataFrame({"id": [1, 2], "name": ["Alice", "Bob"], "value": [10, 20]})
    right_df = pd.DataFrame(
        {"id": [1, 3], "name": ["Alice_2", "Charlie"], "value": [100, 300]}
    )

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": "id",
            "dataframe_right_on_list": "id",
            "dataframe_suffixes_list": ["_left", "_right"],
        },
    )

    result = join_left_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert "name_left" in output_df.columns
    assert "name_right" in output_df.columns
    assert "value_left" in output_df.columns
    assert "value_right" in output_df.columns


def test_join_right_dataframes_basic():
    """Test basic right join functionality."""
    left_df = pd.DataFrame({"id": [1, 2], "name": ["Alice", "Bob"]})
    right_df = pd.DataFrame({"id": [2, 3, 4], "salary": [50000, 60000, 70000]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": "id",
            "dataframe_right_on_list": "id",
        },
    )

    result = join_right_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 3  # All rows from right
    # id=3 and id=4 should have NaN name
    assert pd.isna(output_df[output_df["id"] == 3]["name"].iloc[0])
    assert pd.isna(output_df[output_df["id"] == 4]["name"].iloc[0])
    # id=2 should have Bob
    assert output_df[output_df["id"] == 2]["name"].iloc[0] == "Bob"


def test_join_right_dataframes_multi_key():
    """Test right join with multiple join keys."""
    left_df = pd.DataFrame(
        {"dept": ["HR", "IT"], "year": [2023, 2023], "budget": [100000, 200000]}
    )
    right_df = pd.DataFrame(
        {
            "dept": ["HR", "IT", "Sales"],
            "year": [2023, 2023, 2023],
            "employees": [10, 20, 15],
        }
    )

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": ["dept", "year"],
            "dataframe_right_on_list": ["dept", "year"],
        },
    )

    result = join_right_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 3  # All rows from right
    # Sales should have NaN budget
    sales_row = output_df[output_df["dept"] == "Sales"]
    assert pd.isna(sales_row["budget"].iloc[0])


def test_join_right_dataframes_all_unmatched():
    """Test right join with no matches."""
    left_df = pd.DataFrame({"id": [1, 2], "name": ["A", "B"]})
    right_df = pd.DataFrame({"id": [3, 4], "value": [300, 400]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": "id",
            "dataframe_right_on_list": "id",
        },
    )

    result = join_right_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 2  # All rows from right
    assert output_df["name"].isna().all()  # All names should be NaN


def test_join_right_dataframes_suffixes():
    """Test right join with column name conflicts."""
    left_df = pd.DataFrame({"key": [1], "data": ["left_data"], "value": [100]})
    right_df = pd.DataFrame(
        {"key": [1, 2], "data": ["right_data_1", "right_data_2"], "value": [200, 300]}
    )

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": "key",
            "dataframe_right_on_list": "key",
            "dataframe_suffixes_list": ["_l", "_r"],
        },
    )

    result = join_right_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 2
    assert "data_l" in output_df.columns
    assert "data_r" in output_df.columns
    assert "value_l" in output_df.columns
    assert "value_r" in output_df.columns


def test_join_cross_dataframes_basic():
    """Test basic cross join (Cartesian product)."""
    left_df = pd.DataFrame({"color": ["red", "blue"]})
    right_df = pd.DataFrame({"size": ["S", "M", "L"]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
    )

    result = join_cross_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 6  # 2 colors × 3 sizes = 6 combinations
    assert set(output_df["color"].tolist()) == {"red", "blue"}
    assert set(output_df["size"].tolist()) == {"S", "M", "L"}
    # Check all combinations exist
    assert (
        len(output_df[(output_df["color"] == "red") & (output_df["size"] == "S")]) == 1
    )
    assert (
        len(output_df[(output_df["color"] == "blue") & (output_df["size"] == "L")]) == 1
    )


def test_join_cross_dataframes_empty():
    """Test cross join with empty DataFrame."""
    left_df = pd.DataFrame({"col1": [1, 2]})
    right_df = pd.DataFrame({"col2": []})  # Empty

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
    )

    result = join_cross_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 0  # Cross join with empty should be empty


def test_join_cross_dataframes_suffixes():
    """Test cross join with column name conflicts."""
    left_df = pd.DataFrame({"id": [1, 2], "value": ["a", "b"]})
    right_df = pd.DataFrame({"id": [10, 20], "value": ["x", "y"]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_suffixes_list": ["_1", "_2"],
        },
    )

    result = join_cross_dataframes(msg, config)
    output_df = result.data["output"].dataframe

    assert output_df is not None
    assert len(output_df) == 4  # 2 × 2 = 4
    assert "id_1" in output_df.columns
    assert "id_2" in output_df.columns
    assert "value_1" in output_df.columns
    assert "value_2" in output_df.columns


def test_edge_cases_dataframe_operations():
    """Test edge cases across multiple dataframe operations."""
    # Test with null values in join keys
    left_df = pd.DataFrame({"id": [1, 2, None, 4], "name": ["A", "B", "C", "D"]})
    right_df = pd.DataFrame({"id": [2, None, 4, 5], "value": [200, 300, 400, 500]})

    msg = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=left_df),
            "right": ServiceData(uri="about:blank", dataframe=right_df),
        }
    )
    config = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": "id",
            "dataframe_right_on_list": "id",
        },
    )

    # Test inner join with nulls
    result_inner = join_inner_dataframes(msg, config)
    output_inner = result_inner.data["output"].dataframe
    # Pandas may handle NaN values differently in joins
    # Check that we have valid matches for non-null values
    assert len(output_inner) >= 2  # At least id=2 and id=4 match
    assert 2.0 in output_inner["id"].values
    assert 4.0 in output_inner["id"].values

    # Test with mixed data types
    df_mixed1 = pd.DataFrame({"col": [1, "2", 3.0, True]})
    df_mixed2 = pd.DataFrame({"col": ["1", 2, 3, False]})

    msg_mixed = ServiceMessage(
        data={
            "df1": ServiceData(uri="about:blank", dataframe=df_mixed1),
            "df2": ServiceData(uri="about:blank", dataframe=df_mixed2),
        }
    )
    config_mixed = ServiceConfig(
        input_sources={"input1": "df1", "input2": "df2"},
    )

    # Union should handle mixed types
    result_union = join_union_all_dataframes(msg_mixed, config_mixed)
    output_union = result_union.data["output"].dataframe
    assert len(output_union) == 8  # All rows preserved

    # Test with special characters in column names
    df_special = pd.DataFrame(
        {
            "user-id": [1, 2],
            "first name": ["Alice", "Bob"],
            "email@address": ["a@b.com", "c@d.com"],
        }
    )

    msg_special = ServiceMessage(
        data={
            "left": ServiceData(uri="about:blank", dataframe=df_special),
            "right": ServiceData(uri="about:blank", dataframe=df_special),
        }
    )
    config_special = ServiceConfig(
        input_sources={"left": "left", "right": "right"},
        parameters={
            "dataframe_left_on_list": "user-id",
            "dataframe_right_on_list": "user-id",
        },
    )

    # Join should handle special characters in column names
    result_special = join_inner_dataframes(msg_special, config_special)
    output_special = result_special.data["output"].dataframe
    assert output_special is not None
    assert (
        "first name" in output_special.columns
        or "first name_left" in output_special.columns
    )


if __name__ == "__main__":
    # pytest.main(["-v", "-s", __file__]),
    pass
