# standard library

# third-party
import pandas as pd
import pytest

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.transform_apply_formula import transform_apply_formula


def test_transform_apply_formula():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_name": "col3", "dataframe_formula": "col1 + 2"},
    )
    results = transform_apply_formula(msg, config)
    assert results.data["output"].dataframe is not None
    assert (
        results.data["output"]
        .dataframe["col3"]
        .equals(pd.Series([3, 4, 5], name="col3"))
    )


def test_transform_apply_formula_markdown():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-html.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "html",
            "dataframe_formula": "markdown2.markdown(output)",
        },
    )
    results = transform_apply_formula(msg, config)
    assert results.data["output"].dataframe is not None


def test_transform_apply_formula_with_library():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "col3",
            "dataframe_formula": "random.choice([1, 2, 3])",
        },
    )
    results = transform_apply_formula(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe["col3"].isin([1, 2, 3]).all()


def test_transform_apply_formula_with_base64():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.parquet"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "decoded",
            "dataframe_formula": "base64.b64decode('aGVsbG8=').decode('utf-8')",
        },
    )
    results = transform_apply_formula(msg, config)
    assert results.data["output"].dataframe is not None
    assert (results.data["output"].dataframe["decoded"] == "hello").all()


def test_transform_apply_formula_with_pystache():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "LLM_Request",
            "dataframe_formula": "pystache.render(\"value: {{col2}}\", {'col2': col2})",
        },
    )
    results = transform_apply_formula(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe["LLM_Request"].to_list() == [
        "value: a",
        "value: b",
        "value: c",
    ]


def test_transform_apply_formula_list_sequential():
    """
    Tests that the transform_apply_formula function can handle a list of formulas
    where a later formula depends on a column created by an earlier one.
    """
    # 1. Setup: Create initial data and configuration
    initial_data = [
        {"firstname": "John", "lastname": "Doe"},
        {"firstname": "Jane", "lastname": "Smith"},
    ]
    input_df = pd.DataFrame(initial_data)

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Define a list of formulas. The second formula ('greeting') depends
    # on the column created by the first formula ('full_name').
    formula_list = [
        {"column_name": "full_name", "formula": "firstname + ' ' + lastname"},
        {"column_name": "greeting", "formula": "'Hello, ' + full_name"},
    ]

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_formula_list": formula_list},
    )

    # 2. Execution: Run the function
    results = transform_apply_formula(msg, config)

    # 3. Assertions: Verify the output
    assert "output" in results.data, "Output data not found in results."
    output_df = results.data["output"].dataframe
    assert output_df is not None, "Output DataFrame is None."

    # Check that both new columns were created
    assert "full_name" in output_df.columns, "Column 'full_name' was not created."
    assert "greeting" in output_df.columns, "Column 'greeting' was not created."

    # Check the values to ensure sequential execution was successful
    expected_full_names = ["John Doe", "Jane Smith"]
    expected_greetings = ["Hello, John Doe", "Hello, Jane Smith"]

    pd.testing.assert_series_equal(
        output_df["full_name"],
        pd.Series(expected_full_names, name="full_name"),
        check_dtype=False,
    )
    pd.testing.assert_series_equal(
        output_df["greeting"],
        pd.Series(expected_greetings, name="greeting"),
        check_dtype=False,
    )


def test_transform_apply_formula_with_special_characters():
    """
    Tests that formulas containing special characters like quotes are handled correctly.
    """
    # 1. Setup: Create initial data and configuration
    initial_data = [{"description": "Test with special chars"}]
    input_df = pd.DataFrame(initial_data)

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Define a formula that contains both single and double quotes
    formula = "\"'This string has \\'single\\' and \\\"double\\\" quotes.'\""

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "special_quote_col",
            "dataframe_formula": formula,
        },
    )

    # 2. Execution: Run the function
    results = transform_apply_formula(msg, config)

    # 3. Assertions: Verify the output
    assert "output" in results.data, "Output data not found in results."
    output_df = results.data["output"].dataframe
    assert output_df is not None, "Output DataFrame is None."

    # Check that the new column was created
    assert (
        "special_quote_col" in output_df.columns
    ), "Column 'special_quote_col' was not created."

    # Check the exact value of the new column
    expected_value = ["'This string has 'single' and \"double\" quotes.'"]

    pd.testing.assert_series_equal(
        output_df["special_quote_col"],
        pd.Series(expected_value, name="special_quote_col"),
        check_dtype=False,
    )


def test_transform_apply_formula_with_single_quotes():
    """
    Tests that a formula assigning a static string with single quotes works correctly.
    """
    # 1. Setup
    initial_data = [{"id": 1}]
    input_df = pd.DataFrame(initial_data)
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # The formula is a simple string literal enclosed in single quotes.
    # This is a valid Python expression.
    formula = "'This is a static string value.'"

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "static_string_col",
            "dataframe_formula": formula,
        },
    )

    # 2. Execution
    results = transform_apply_formula(msg, config)

    # 3. Assertions
    assert "output" in results.data
    output_df = results.data["output"].dataframe
    assert output_df is not None

    assert "static_string_col" in output_df.columns
    expected_value = ["This is a static string value."]
    pd.testing.assert_series_equal(
        output_df["static_string_col"],
        pd.Series(expected_value, name="static_string_col"),
        check_dtype=False,
    )


def test_transform_apply_formula_with_special_column_names():
    """
    Tests that transform_apply_formula correctly handles columns with special characters
    by converting them to underscore-separated versions.
    """
    # Create DataFrame with special characters in column names
    initial_data = [
        {
            "user-id": 1,
            "first name": "John",
            "last.name": "Doe",
            "email@address": "john.doe@example.com",
            "age(years)": 30,
            "salary$amount": 50000,
        },
        {
            "user-id": 2,
            "first name": "Jane",
            "last.name": "Smith",
            "email@address": "jane.smith@example.com",
            "age(years)": 25,
            "salary$amount": 60000,
        },
    ]
    input_df = pd.DataFrame(initial_data)

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Test 1: Access columns with special characters using underscore versions
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "full_name",
            "dataframe_formula": "first_name + ' ' + last_name",  # Using underscore versions
        },
    )

    results = transform_apply_formula(msg, config)
    output_df = results.data["output"].dataframe

    assert output_df is not None
    assert "full_name" in output_df.columns
    assert output_df["full_name"].iloc[0] == "John Doe"
    assert output_df["full_name"].iloc[1] == "Jane Smith"

    # Test 2: Use multiple columns with special characters in a formula
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "user_info",
            "dataframe_formula": "f'User {user_id}: {email_address} (Age: {age_years_})'",
        },
    )

    results2 = transform_apply_formula(msg, config2)
    output_df2 = results2.data["output"].dataframe

    assert output_df2 is not None
    assert "user_info" in output_df2.columns
    assert output_df2["user_info"].iloc[0] == "User 1: john.doe@example.com (Age: 30)"
    assert output_df2["user_info"].iloc[1] == "User 2: jane.smith@example.com (Age: 25)"

    # Test 3: Mathematical operations with special character columns
    config3 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "annual_bonus",
            "dataframe_formula": "salary_amount * 0.1",  # 10% bonus
        },
    )

    results3 = transform_apply_formula(msg, config3)
    output_df3 = results3.data["output"].dataframe

    assert output_df3 is not None
    assert "annual_bonus" in output_df3.columns
    assert output_df3["annual_bonus"].iloc[0] == 5000.0
    assert output_df3["annual_bonus"].iloc[1] == 6000.0

    # Test 4: List formula mode with special characters
    config4 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "display_name",
                    "formula": "first_name + ' ' + last_name",
                },
                {
                    "column_name": "contact_info",
                    "formula": "f'{display_name} - {email_address}'",
                },
                {
                    "column_name": "age_category",
                    "formula": "'Senior' if age_years_ >= 30 else 'Junior'",
                },
            ]
        },
    )

    results4 = transform_apply_formula(msg, config4)
    output_df4 = results4.data["output"].dataframe

    assert output_df4 is not None
    assert "display_name" in output_df4.columns
    assert "contact_info" in output_df4.columns
    assert "age_category" in output_df4.columns
    assert output_df4["display_name"].iloc[0] == "John Doe"
    assert output_df4["contact_info"].iloc[1] == "Jane Smith - jane.smith@example.com"
    assert output_df4["age_category"].iloc[0] == "Senior"
    assert output_df4["age_category"].iloc[1] == "Junior"


def test_transform_apply_formula_with_dtype_specification():
    """
    Tests that transform_apply_formula correctly converts column dtypes when specified.
    """
    # Create test DataFrame
    input_df = pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
            "points": [85.5, 92.3, 78.9],
            "score_str": ["100", "200", "300"],
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Test 1: Basic dtype conversions (int, float, str)
    config1 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {"column_name": "age_double", "formula": "age * 2", "dtype": "int"},
                {"column_name": "score", "formula": "points / 10", "dtype": "float"},
                {"column_name": "age_str", "formula": "age", "dtype": "str"},
            ]
        },
    )

    result1 = transform_apply_formula(msg, config1)
    output_df1 = result1.data["output"].dataframe

    # Verify types
    assert (
        output_df1["age_double"].dtype == int
        or output_df1["age_double"].dtype == "int64"
    )
    assert output_df1["score"].dtype == float or output_df1["score"].dtype == "float64"
    # In pandas 3.0+, str dtype returns StringDtype; in older versions it's object
    assert output_df1["age_str"].dtype == object or pd.api.types.is_string_dtype(
        output_df1["age_str"]
    )

    # Verify values
    assert output_df1["age_double"].tolist() == [50, 60, 70]
    assert abs(output_df1["score"].iloc[0] - 8.55) < 0.01
    assert output_df1["age_str"].tolist() == ["25", "30", "35"]

    # Test 2: Pandas nullable types (Int64, Float64)
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {"column_name": "age_nullable", "formula": "age * 3", "dtype": "Int64"},
                {
                    "column_name": "score_nullable",
                    "formula": "points * 2",
                    "dtype": "Float64",
                },
            ]
        },
    )

    result2 = transform_apply_formula(msg, config2)
    output_df2 = result2.data["output"].dataframe

    # Verify pandas nullable types
    assert output_df2["age_nullable"].dtype == "Int64"
    assert output_df2["score_nullable"].dtype == "Float64"
    assert output_df2["age_nullable"].tolist() == [75, 90, 105]

    # Test 3: Error handling with ignore_errors=False (should raise exception)
    config3 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {"column_name": "invalid_int", "formula": "name", "dtype": "int"},
            ],
            "dataframe_ignore_errors_bool": False,
        },
    )

    try:
        transform_apply_formula(msg, config3)
        assert False, "Expected TypeError to be raised"
    except TypeError as e:
        assert "Failed to convert to dtype 'int'" in str(e)

    # Test 4: Error handling with ignore_errors=True (should keep original values)
    config4 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {"column_name": "invalid_int", "formula": "name", "dtype": "int"},
            ],
            "dataframe_ignore_errors_bool": True,
        },
    )

    result4 = transform_apply_formula(msg, config4)
    output_df4 = result4.data["output"].dataframe

    # Should keep original string values since conversion to int failed
    # In pandas 3.0+, str dtype returns StringDtype; in older versions it's object
    assert output_df4["invalid_int"].dtype == object or pd.api.types.is_string_dtype(
        output_df4["invalid_int"]
    )
    assert output_df4["invalid_int"].tolist() == ["Alice", "Bob", "Charlie"]

    # Test 5: Mixed formulas with and without dtype
    config5 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {"column_name": "no_type", "formula": "age + 1"},  # No dtype specified
                {"column_name": "with_type", "formula": "age + 2", "dtype": "int"},
            ]
        },
    )

    result5 = transform_apply_formula(msg, config5)
    output_df5 = result5.data["output"].dataframe

    # Both should work, one infers type, other explicitly converts
    assert "no_type" in output_df5.columns
    assert "with_type" in output_df5.columns
    assert (
        output_df5["with_type"].dtype == int or output_df5["with_type"].dtype == "int64"
    )

    # Test 6: String conversion of numeric column
    config6 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {"column_name": "points_str", "formula": "points", "dtype": "str"},
            ]
        },
    )

    result6 = transform_apply_formula(msg, config6)
    output_df6 = result6.data["output"].dataframe

    # In pandas 3.0+, str dtype returns StringDtype; in older versions it's object
    assert output_df6["points_str"].dtype == object or pd.api.types.is_string_dtype(
        output_df6["points_str"]
    )
    assert all(isinstance(val, str) for val in output_df6["points_str"])

    # Test 7: Integer conversion of string numbers
    config7 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {"column_name": "score_int", "formula": "score_str", "dtype": "int"},
            ]
        },
    )

    result7 = transform_apply_formula(msg, config7)
    output_df7 = result7.data["output"].dataframe

    assert (
        output_df7["score_int"].dtype == int or output_df7["score_int"].dtype == "int64"
    )
    assert output_df7["score_int"].tolist() == [100, 200, 300]


def test_transform_apply_formula_with_dtype_and_null_values():
    """
    Tests that transform_apply_formula correctly handles null values (None, NA, 'None' strings)
    when converting to nullable dtypes like Int64, Float64, string, boolean.

    This tests the fix for string 'None' values that come from APIs/databases.
    """
    # Create test DataFrame with various null representations
    input_df = pd.DataFrame(
        {
            "int_str_with_nulls": ["1", "2", "None", "4", "null", ""],
            "float_str_with_nulls": ["1.5", "2.3", "None", "4.7", "nan", "NaN"],
            "string_with_nulls": ["hello", "None", "world", "null", "", "test"],
            "actual_none": [1, 2, None, 4, 5, 6],
            "mixed_str": ["100", "200", "None", "400", "NULL", "600"],
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Test 1: Convert string column with 'None' to Int64
    config1 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "int_result",
                    "formula": "int_str_with_nulls",
                    "dtype": "Int64",
                },
            ]
        },
    )

    result1 = transform_apply_formula(msg, config1)
    output_df1 = result1.data["output"].dataframe

    # Verify dtype and that null strings were converted to pd.NA
    assert output_df1["int_result"].dtype == "Int64"
    assert output_df1["int_result"].iloc[0] == 1
    assert output_df1["int_result"].iloc[1] == 2
    assert pd.isna(output_df1["int_result"].iloc[2])  # 'None' -> NA
    assert output_df1["int_result"].iloc[3] == 4
    assert pd.isna(output_df1["int_result"].iloc[4])  # 'null' -> NA
    assert pd.isna(output_df1["int_result"].iloc[5])  # '' -> NA

    # Test 2: Convert string column with 'None' to Float64
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "float_result",
                    "formula": "float_str_with_nulls",
                    "dtype": "Float64",
                },
            ]
        },
    )

    result2 = transform_apply_formula(msg, config2)
    output_df2 = result2.data["output"].dataframe

    # Verify dtype and null handling
    assert output_df2["float_result"].dtype == "Float64"
    assert abs(output_df2["float_result"].iloc[0] - 1.5) < 0.01
    assert abs(output_df2["float_result"].iloc[1] - 2.3) < 0.01
    assert pd.isna(output_df2["float_result"].iloc[2])  # 'None' -> NA
    assert abs(output_df2["float_result"].iloc[3] - 4.7) < 0.01
    assert pd.isna(output_df2["float_result"].iloc[4])  # 'nan' -> NA
    assert pd.isna(output_df2["float_result"].iloc[5])  # 'NaN' -> NA

    # Test 3: Convert to string dtype (should convert 'None' to pd.NA, not keep as string)
    config3 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "string_result",
                    "formula": "string_with_nulls",
                    "dtype": "string",
                },
            ]
        },
    )

    result3 = transform_apply_formula(msg, config3)
    output_df3 = result3.data["output"].dataframe

    # Verify dtype and that null representations are converted to pd.NA
    assert output_df3["string_result"].dtype == "string"
    assert output_df3["string_result"].iloc[0] == "hello"
    assert pd.isna(output_df3["string_result"].iloc[1])  # 'None' -> NA
    assert output_df3["string_result"].iloc[2] == "world"
    assert pd.isna(output_df3["string_result"].iloc[3])  # 'null' -> NA
    assert pd.isna(output_df3["string_result"].iloc[4])  # '' -> NA
    assert output_df3["string_result"].iloc[5] == "test"

    # Test 4: Multiple columns with mixed null handling
    config4 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "col1",
                    "formula": "int_str_with_nulls",
                    "dtype": "Int64",
                },
                {"column_name": "col2", "formula": "mixed_str", "dtype": "Int64"},
                {"column_name": "col3", "formula": "actual_none * 2", "dtype": "Int64"},
            ]
        },
    )

    result4 = transform_apply_formula(msg, config4)
    output_df4 = result4.data["output"].dataframe

    # All should be Int64
    assert output_df4["col1"].dtype == "Int64"
    assert output_df4["col2"].dtype == "Int64"
    assert output_df4["col3"].dtype == "Int64"

    # Check null handling in col2
    assert output_df4["col2"].iloc[0] == 100
    assert output_df4["col2"].iloc[1] == 200
    assert pd.isna(output_df4["col2"].iloc[2])  # 'None' -> NA
    assert output_df4["col2"].iloc[3] == 400
    assert pd.isna(output_df4["col2"].iloc[4])  # 'NULL' -> NA
    assert output_df4["col2"].iloc[5] == 600

    # Check actual None handling in col3 (actual_none * 2)
    assert output_df4["col3"].iloc[0] == 2
    assert output_df4["col3"].iloc[1] == 4
    assert pd.isna(output_df4["col3"].iloc[2])  # None * 2 = NA
    assert output_df4["col3"].iloc[3] == 8


def test_transform_apply_formula_with_dict_dtype():
    """
    Tests that transform_apply_formula correctly handles dict dtype conversions.
    This uses ast.literal_eval for parsing string representations to dicts.
    """
    # Create test DataFrame with various dict representations
    input_df = pd.DataFrame(
        {
            "json_string": [
                '{"name": "Alice", "age": 25}',
                '{"name": "Bob", "age": 30}',
                '{"name": "Charlie", "age": 35}',
            ],
            "python_string": [
                "{'city': 'NYC', 'count': 100}",
                "{'city': 'LA', 'count': 200}",
                "{'city': 'Chicago', 'count': 300}",
            ],
            "dict_object": [
                {"city": "NYC", "country": "USA"},
                {"city": "LA", "country": "USA"},
                {"city": "Chicago", "country": "USA"},
            ],
            "invalid_json": ["not a json", "{invalid}", "{'single': 'quotes'}"],
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Test 1: Convert JSON string to dict
    config1 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "parsed_dict",
                    "formula": "json_string",
                    "dtype": "dict",
                },
            ]
        },
    )

    result1 = transform_apply_formula(msg, config1)
    output_df1 = result1.data["output"].dataframe

    # Verify that JSON strings were parsed to dicts
    assert output_df1["parsed_dict"].iloc[0] == {"name": "Alice", "age": 25}
    assert output_df1["parsed_dict"].iloc[1] == {"name": "Bob", "age": 30}
    assert output_df1["parsed_dict"].iloc[2] == {"name": "Charlie", "age": 35}
    assert all(isinstance(val, dict) for val in output_df1["parsed_dict"])

    # Test 2: Convert Python dict syntax (single quotes) to dict
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "parsed_python_dict",
                    "formula": "python_string",
                    "dtype": "dict",
                },
            ]
        },
    )

    result2 = transform_apply_formula(msg, config2)
    output_df2 = result2.data["output"].dataframe

    # Verify that Python dict strings were parsed to dicts
    assert output_df2["parsed_python_dict"].iloc[0] == {"city": "NYC", "count": 100}
    assert output_df2["parsed_python_dict"].iloc[1] == {"city": "LA", "count": 200}
    assert output_df2["parsed_python_dict"].iloc[2] == {"city": "Chicago", "count": 300}
    assert all(isinstance(val, dict) for val in output_df2["parsed_python_dict"])

    # Test 3: Preserve dict objects (already dicts)
    config3 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "preserved_dict",
                    "formula": "dict_object",
                    "dtype": "dict",
                },
            ]
        },
    )

    result3 = transform_apply_formula(msg, config3)
    output_df3 = result3.data["output"].dataframe

    # Verify that dict objects are preserved
    assert output_df3["preserved_dict"].iloc[0] == {"city": "NYC", "country": "USA"}
    assert output_df3["preserved_dict"].iloc[1] == {"city": "LA", "country": "USA"}
    assert all(isinstance(val, dict) for val in output_df3["preserved_dict"])

    # Test 4: Invalid strings with ignore_errors=True
    config4 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "invalid_dict",
                    "formula": "invalid_json",
                    "dtype": "dict",
                },
            ],
            "dataframe_ignore_errors_bool": True,
        },
    )

    result4 = transform_apply_formula(msg, config4)
    output_df4 = result4.data["output"].dataframe

    # Should keep original string values since conversion failed
    assert output_df4["invalid_dict"].iloc[0] == "not a json"
    assert output_df4["invalid_dict"].iloc[1] == "{invalid}"

    # Test 5: Invalid strings with ignore_errors=False (should raise exception)
    config5 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "invalid_dict",
                    "formula": "invalid_json",
                    "dtype": "dict",
                },
            ],
            "dataframe_ignore_errors_bool": False,
        },
    )

    try:
        transform_apply_formula(msg, config5)
        assert False, "Expected TypeError to be raised"
    except TypeError as e:
        assert "Failed to convert to dtype 'dict'" in str(e)

    # Test 6: Handle null values in strings
    input_df_with_nulls = pd.DataFrame(
        {
            "json_with_nulls": [
                '{"key": "value"}',
                "None",
                '{"another": "dict"}',
                "null",
                "",
            ],
        }
    )

    msg_nulls = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df_with_nulls)}
    )

    config6 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "dict_result",
                    "formula": "json_with_nulls",
                    "dtype": "dict",
                },
            ]
        },
    )

    result6 = transform_apply_formula(msg_nulls, config6)
    output_df6 = result6.data["output"].dataframe

    # Verify dict parsing and null handling
    assert output_df6["dict_result"].iloc[0] == {"key": "value"}
    assert pd.isna(output_df6["dict_result"].iloc[1])  # 'None' -> NA
    assert output_df6["dict_result"].iloc[2] == {"another": "dict"}
    assert pd.isna(output_df6["dict_result"].iloc[3])  # 'null' -> NA
    assert pd.isna(output_df6["dict_result"].iloc[4])  # '' -> NA


def test_transform_apply_formula_with_list_dtype():
    """
    Tests that transform_apply_formula correctly handles list dtype conversions.
    This uses ast.literal_eval for parsing string representations to lists.
    """
    # Create test DataFrame with various list representations
    input_df = pd.DataFrame(
        {
            "json_array": [
                "[1, 2, 3]",
                '["a", "b", "c"]',
                '[{"id": 1}, {"id": 2}]',
            ],
            "python_list": [
                "[10, 20, 30]",
                "['x', 'y', 'z']",
                "[True, False, True]",
            ],
            "list_object": [
                [10, 20, 30],
                ["x", "y", "z"],
                [True, False, True],
            ],
            "invalid_json": ["not a list", "[invalid", "['single': 'quotes']"],
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Test 1: Convert JSON string to list
    config1 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "parsed_list",
                    "formula": "json_array",
                    "dtype": "list",
                },
            ]
        },
    )

    result1 = transform_apply_formula(msg, config1)
    output_df1 = result1.data["output"].dataframe

    # Verify that JSON strings were parsed to lists
    assert output_df1["parsed_list"].iloc[0] == [1, 2, 3]
    assert output_df1["parsed_list"].iloc[1] == ["a", "b", "c"]
    assert output_df1["parsed_list"].iloc[2] == [{"id": 1}, {"id": 2}]
    assert all(isinstance(val, list) for val in output_df1["parsed_list"])

    # Test 2: Convert Python list syntax (single quotes) to list
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "parsed_python_list",
                    "formula": "python_list",
                    "dtype": "list",
                },
            ]
        },
    )

    result2 = transform_apply_formula(msg, config2)
    output_df2 = result2.data["output"].dataframe

    # Verify that Python list strings were parsed to lists
    assert output_df2["parsed_python_list"].iloc[0] == [10, 20, 30]
    assert output_df2["parsed_python_list"].iloc[1] == ["x", "y", "z"]
    assert output_df2["parsed_python_list"].iloc[2] == [True, False, True]
    assert all(isinstance(val, list) for val in output_df2["parsed_python_list"])

    # Test 3: Preserve list objects (already lists)
    config3 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "preserved_list",
                    "formula": "list_object",
                    "dtype": "list",
                },
            ]
        },
    )

    result3 = transform_apply_formula(msg, config3)
    output_df3 = result3.data["output"].dataframe

    # Verify that list objects are preserved
    assert output_df3["preserved_list"].iloc[0] == [10, 20, 30]
    assert output_df3["preserved_list"].iloc[1] == ["x", "y", "z"]
    assert output_df3["preserved_list"].iloc[2] == [True, False, True]
    assert all(isinstance(val, list) for val in output_df3["preserved_list"])

    # Test 4: Invalid strings with ignore_errors=True
    config4 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "invalid_list",
                    "formula": "invalid_json",
                    "dtype": "list",
                },
            ],
            "dataframe_ignore_errors_bool": True,
        },
    )

    result4 = transform_apply_formula(msg, config4)
    output_df4 = result4.data["output"].dataframe

    # Should keep original string values since conversion failed
    assert output_df4["invalid_list"].iloc[0] == "not a list"
    assert output_df4["invalid_list"].iloc[1] == "[invalid"

    # Test 5: Invalid strings with ignore_errors=False (should raise exception)
    config5 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "invalid_list",
                    "formula": "invalid_json",
                    "dtype": "list",
                },
            ],
            "dataframe_ignore_errors_bool": False,
        },
    )

    try:
        transform_apply_formula(msg, config5)
        assert False, "Expected TypeError to be raised"
    except TypeError as e:
        assert "Failed to convert to dtype 'list'" in str(e)

    # Test 6: Handle null values in strings
    input_df_with_nulls = pd.DataFrame(
        {
            "json_with_nulls": [
                "[1, 2, 3]",
                "None",
                '["a", "b"]',
                "null",
                "",
            ],
        }
    )

    msg_nulls = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df_with_nulls)}
    )

    config6 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "list_result",
                    "formula": "json_with_nulls",
                    "dtype": "list",
                },
            ]
        },
    )

    result6 = transform_apply_formula(msg_nulls, config6)
    output_df6 = result6.data["output"].dataframe

    # Verify list parsing and null handling
    assert output_df6["list_result"].iloc[0] == [1, 2, 3]
    assert pd.isna(output_df6["list_result"].iloc[1])  # 'None' -> NA
    assert output_df6["list_result"].iloc[2] == ["a", "b"]
    assert pd.isna(output_df6["list_result"].iloc[3])  # 'null' -> NA
    assert pd.isna(output_df6["list_result"].iloc[4])  # '' -> NA

    # Test 7: Create list from formula
    input_df_formula = pd.DataFrame(
        {
            "num1": [1, 2, 3],
            "num2": [4, 5, 6],
            "num3": [7, 8, 9],
        }
    )

    msg_formula = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df_formula)}
    )

    config7 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "combined_list",
                    "formula": "[num1, num2, num3]",
                    "dtype": "list",
                },
            ]
        },
    )

    result7 = transform_apply_formula(msg_formula, config7)
    output_df7 = result7.data["output"].dataframe

    # Verify list creation from formula
    assert output_df7["combined_list"].iloc[0] == [1, 4, 7]
    assert output_df7["combined_list"].iloc[1] == [2, 5, 8]
    assert output_df7["combined_list"].iloc[2] == [3, 6, 9]
    assert all(isinstance(val, list) for val in output_df7["combined_list"])


def test_transform_apply_formula_with_ast_module():
    """
    Tests that the ast module is available for use in formulas.
    """
    # Create test DataFrame with string representations that can be parsed
    input_df = pd.DataFrame(
        {
            "dict_str": ["{'a': 1, 'b': 2}", "{'x': 10, 'y': 20}"],
            "list_str": ["[1, 2, 3]", "[4, 5, 6]"],
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Test using ast.literal_eval directly in formulas
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula_list": [
                {
                    "column_name": "parsed_dict",
                    "formula": "ast.literal_eval(dict_str)",
                },
                {
                    "column_name": "parsed_list",
                    "formula": "ast.literal_eval(list_str)",
                },
            ]
        },
    )

    result = transform_apply_formula(msg, config)
    output_df = result.data["output"].dataframe

    # Verify ast.literal_eval worked
    assert output_df["parsed_dict"].iloc[0] == {"a": 1, "b": 2}
    assert output_df["parsed_dict"].iloc[1] == {"x": 10, "y": 20}
    assert output_df["parsed_list"].iloc[0] == [1, 2, 3]
    assert output_df["parsed_list"].iloc[1] == [4, 5, 6]


_DANGEROUS_FORMULAS = [
    "open('/etc/passwd').read()",
    "exec('x=1')",
    "eval('1+1')",
    "getattr({}, 'update')",
    "globals()",
    "compile('1', '<s>', 'eval')",
]
# Note: ``__import__`` is intentionally NOT blocked. Python's eval machinery
# resolves it on ``__builtins__`` for legitimate stdlib ops (e.g. datetime
# strftime triggers a lazy ``_strptime`` import), so blocking it broke any
# formula that formats a date. The threat model treats formulas as code in
# git-reviewed JSON files, not arbitrary user input.


@pytest.mark.parametrize("formula", _DANGEROUS_FORMULAS)
def test_apply_formula_blocks_dangerous_builtins(formula):
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/simple.parquet")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_name": "col3", "dataframe_formula": formula},
    )
    with pytest.raises(NameError):
        transform_apply_formula(msg, config)


@pytest.mark.parametrize(
    "formula,expected",
    [
        ("abs(-col1)", [1, 2, 3]),
        ("len(col2)", [1, 1, 1]),
        ("min(col1, 2)", [1, 2, 2]),
        ("max(col1, 2)", [2, 2, 3]),
        ("sum([col1, 1])", [2, 3, 4]),
        ("round(float(col1) + 0.4)", [1, 2, 3]),
        ("int(col1)", [1, 2, 3]),
        ("float(col1)", [1.0, 2.0, 3.0]),
        ("str(col1)", ["1", "2", "3"]),
        ("bool(col1)", [True, True, True]),
        ("sorted([col1, 0])", [[0, 1], [0, 2], [0, 3]]),
        ("list(range(col1))", [[0], [0, 1], [0, 1, 2]]),
        ("any([col1 == 1])", [True, False, False]),
        ("all([col1 > 0])", [True, True, True]),
        ("isinstance(col2, str)", [True, True, True]),
    ],
)
def test_apply_formula_safe_builtins_available(formula, expected):
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/simple.parquet")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_name": "col3", "dataframe_formula": formula},
    )
    results = transform_apply_formula(msg, config)
    assert results.data["output"].dataframe["col3"].tolist() == expected


def test_apply_formula_builtins_mutation_does_not_persist():
    """Per-call copy of _SAFE_BUILTINS prevents cross-invocation DoS.

    A formula that does ``__builtins__.clear()`` mutates only that
    invocation's copy. Subsequent ``transform_apply_formula`` calls get
    a fresh dict, so previously-allowed builtins like ``abs`` still
    work.
    """
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/simple.parquet")}
    )
    # First call: clear our copy of __builtins__. The clear() returns
    # None, so the column gets None values — but the call must succeed
    # without raising.
    nuke_config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "col3",
            "dataframe_formula": "__builtins__.clear() or 'cleared'",
        },
    )
    transform_apply_formula(msg, nuke_config)

    # Second call: must still see a populated allowlist.
    ok_config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "col3",
            "dataframe_formula": "abs(col1)",
        },
    )
    results = transform_apply_formula(msg, ok_config)
    assert results.data["output"].dataframe["col3"].tolist() == [1, 2, 3]


def test_apply_formula_strftime_works():
    """Regression test for the ``__import__`` AttributeError on strftime.

    Before fix: ``_SAFE_BUILTINS`` was wrapped in ``MappingProxyType`` and
    excluded ``__import__``. Python's eval looks up ``__import__`` via
    attribute access for several stdlib operations — ``strftime`` is the
    most common one (it triggers a lazy ``_strptime`` import). With the
    proxy + exclusion, the formula failed with
    ``'mappingproxy' object has no attribute '__import__'``. After fix:
    ``_SAFE_BUILTINS`` is a plain dict with ``__import__`` present, so
    strftime resolves correctly.
    """
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/simple.parquet")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "col3",
            "dataframe_formula": (
                "(datetime.datetime(2026, 1, 1) - "
                "datetime.timedelta(days=7)).strftime('%Y-%m-%d')"
            ),
        },
    )
    results = transform_apply_formula(msg, config)
    assert (results.data["output"].dataframe["col3"] == "2025-12-25").all()


def test_transform_apply_formula_scenario_build_repro_timestamp_dt_on_scalar():
    """Repro: Gemini-generated 'calculate-opportunity-age' formula uses `.dt` on a scalar.

    Observed in production: the ``calculate-opportunity-age``
    node raised ``'Timestamp' object has no attribute 'dt'``. The formula was
    essentially ``CreatedDate.dt.date()`` (or similar ``.dt`` accessor),
    written as if ``CreatedDate`` were a pandas Series. But because
    ``transform_apply_formula`` ``eval``'s formulas per row, ``CreatedDate`` is
    a scalar ``pd.Timestamp`` rather than a Series, and ``.dt`` only exists on
    Series. The fix is to push Gemini's prompt/picker toward scalar-friendly
    attribute access (``Timestamp.year``, ``Timestamp.date()``).
    """
    input_df = pd.DataFrame(
        {"CreatedDate": pd.to_datetime(["2026-03-01", "2026-02-15", "2026-01-01"])}
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "created_year",
            "dataframe_formula": "CreatedDate.dt.year",
        },
    )
    with pytest.raises(
        AttributeError, match=r"'Timestamp' object has no attribute 'dt'"
    ):
        transform_apply_formula(msg, config)

    scalar_safe_config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_column_name": "created_year",
            "dataframe_formula": "CreatedDate.year",
        },
    )
    results = transform_apply_formula(msg, scalar_safe_config)
    assert results.data["output"].dataframe["created_year"].tolist() == [
        2026,
        2026,
        2026,
    ]
