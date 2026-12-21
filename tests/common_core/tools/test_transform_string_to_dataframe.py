# standard library
import pytest
import pandas as pd
import numpy as np

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools import tools


def test_transform_csv_string_with_mime_type():
    """Test parsing CSV string data with MIME type specified."""
    # Create a DataFrame with CSV string data
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "string_data": [
                "name,age,city\nAlice,30,NYC\nBob,25,LA",
                "name,age,city\nCharlie,35,Chicago\nDiana,28,Miami",
            ],
            "mime_type": ["text/csv", "text/csv"],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
            "dataframe_include_source_fields_bool": False,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert len(result) == 4  # 2 rows from each CSV string
    assert "name" in result.columns
    assert "age" in result.columns
    assert "city" in result.columns
    assert result["name"].tolist() == ["Alice", "Bob", "Charlie", "Diana"]
    assert result["age"].tolist() == [30, 25, 35, 28]
    assert result["city"].tolist() == ["NYC", "LA", "Chicago", "Miami"]


def test_transform_json_string_with_mime_type():
    """Test parsing JSON string data with MIME type specified."""
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "string_data": [
                '[{"product":"laptop","price":999},{"product":"mouse","price":29}]',
                '[{"product":"keyboard","price":89},{"product":"monitor","price":299}]',
            ],
            "mime_type": ["application/json", "application/json"],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
            "dataframe_include_source_fields_bool": False,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert len(result) == 4  # 2 products from each JSON string
    assert "product" in result.columns
    assert "price" in result.columns
    assert result["product"].tolist() == ["laptop", "mouse", "keyboard", "monitor"]
    assert result["price"].tolist() == [999, 29, 89, 299]


def test_transform_html_string_with_mime_type():
    """Test parsing HTML table string data with MIME type specified."""
    html_table = """
    <table>
        <thead>
            <tr><th>Name</th><th>Score</th></tr>
        </thead>
        <tbody>
            <tr><td>Alice</td><td>95</td></tr>
            <tr><td>Bob</td><td>87</td></tr>
        </tbody>
    </table>
    """

    df = pd.DataFrame(
        {"id": [1], "string_data": [html_table], "mime_type": ["text/html"]}
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
            "dataframe_include_source_fields_bool": False,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert len(result) == 2
    assert "Name" in result.columns
    assert "Score" in result.columns
    assert result["Name"].tolist() == ["Alice", "Bob"]
    assert result["Score"].tolist() == [95, 87]


def test_transform_string_auto_detect_json():
    """Test automatic format detection for JSON strings."""
    df = pd.DataFrame({"data": ['[{"x":1,"y":2},{"x":3,"y":4}]', '[{"x":5,"y":6}]']})

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "data",
            "dataframe_ignore_errors_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert len(result) == 3
    assert "x" in result.columns
    assert "y" in result.columns
    assert result["x"].tolist() == [1, 3, 5]
    assert result["y"].tolist() == [2, 4, 6]


def test_transform_string_auto_detect_csv():
    """Test automatic format detection for CSV strings."""
    df = pd.DataFrame({"data": ["a,b,c\n1,2,3\n4,5,6", "a,b,c\n7,8,9"]})

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "data",
            "dataframe_ignore_errors_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert len(result) == 3
    assert "a" in result.columns
    assert "b" in result.columns
    assert "c" in result.columns
    assert result["a"].tolist() == [1, 4, 7]
    assert result["b"].tolist() == [2, 5, 8]
    assert result["c"].tolist() == [3, 6, 9]


def test_transform_string_with_source_fields():
    """Test including source fields in the output."""
    df = pd.DataFrame(
        {
            "source": ["api_1", "api_2"],
            "timestamp": ["2024-01-01", "2024-01-02"],
            "string_data": ['[{"value":100}]', '[{"value":200},{"value":300}]'],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_include_source_fields_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert len(result) == 3
    assert "value" in result.columns
    assert "source" in result.columns
    assert "timestamp" in result.columns
    assert result["value"].tolist() == [100, 200, 300]
    assert result["source"].tolist() == ["api_1", "api_2", "api_2"]
    assert result["timestamp"].tolist() == ["2024-01-01", "2024-01-02", "2024-01-02"]


def test_transform_string_ignore_errors():
    """Test error handling with ignore_errors_bool=True."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "string_data": [
                "valid,csv\n1,2",
                "invalid json {[}",
                '[{"key":"value"}]',
                None,  # Non-string value
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_ignore_errors_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # Should have data from row 1 (CSV) and row 3 (JSON)
    assert len(result) == 2

    # Check CSV data
    assert "valid" in result.columns or "key" in result.columns


def test_transform_string_fail_on_errors():
    """Test error handling with ignore_errors_bool=False."""
    df = pd.DataFrame(
        {"id": [1, 2], "string_data": ["valid,csv\n1,2", 123]}  # Non-string value
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_ignore_errors_bool": False,
        },
    )

    # Should raise an error when encountering non-string data
    with pytest.raises(TypeError, match="is not a string"):
        tools["transform_string_to_dataframe"](msg, config)


def test_transform_string_column_conflict():
    """Test handling of column name conflicts when including source fields."""
    df = pd.DataFrame(
        {"value": ["original"], "string_data": ['[{"value":"parsed","other":"data"}]']}
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_include_source_fields_bool": True,
            "dataframe_ignore_errors_bool": False,
        },
    )

    # Should raise an error due to column name conflict
    with pytest.raises(ValueError, match="Column 'value' skipped."):
        tools["transform_string_to_dataframe"](msg, config)


def test_transform_string_empty_dataframe():
    """Test handling of empty input DataFrame."""
    df = pd.DataFrame(
        {
            "string_data": pd.Series(dtype="object"),
            "mime_type": pd.Series(dtype="object"),
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert result.empty
    assert isinstance(result, pd.DataFrame)


def test_transform_string_mixed_formats():
    """Test parsing different format strings in the same DataFrame."""
    df = pd.DataFrame(
        {
            "string_data": [
                "col1,col2\na,b\nc,d",  # CSV
                '[{"x":1,"y":2}]',  # JSON
                "<table><tr><td>cell1</td></tr></table>",  # HTML
            ],
            "mime_type": ["text/csv", "application/json", "text/html"],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # Should have parsed all three different formats
    assert len(result) >= 3  # At least one row from each format


def test_transform_string_unsupported_mime_type():
    """Test handling of unsupported MIME type."""
    df = pd.DataFrame(
        {
            "string_data": ["some data"],
            "mime_type": ["text/plain"],  # Unsupported MIME type
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
            "dataframe_ignore_errors_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # Should return empty DataFrame since unsupported MIME type
    assert result.empty


def test_transform_string_malformed_data():
    """Test handling of malformed data for specified MIME type."""
    df = pd.DataFrame(
        {
            "string_data": ["not valid json", "also not json"],
            "mime_type": ["application/json", "application/json"],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
            "dataframe_ignore_errors_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # Should return empty DataFrame since all data is malformed
    assert result.empty


def test_transform_string_html_no_tables():
    """Test HTML parsing when no tables are found."""
    df = pd.DataFrame(
        {"string_data": ["<div>No table here</div>"], "mime_type": ["text/html"]}
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
            "dataframe_ignore_errors_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # Should return empty DataFrame since no tables found
    assert result.empty


def test_transform_string_html_multiple_tables():
    """Test HTML parsing with multiple tables (should return first table)."""
    html_with_multiple_tables = """
    <table>
        <tr><th>Table1Col</th></tr>
        <tr><td>Value1</td></tr>
    </table>
    <table>
        <tr><th>Table2Col</th></tr>
        <tr><td>Value2</td></tr>
    </table>
    """

    df = pd.DataFrame(
        {"string_data": [html_with_multiple_tables], "mime_type": ["text/html"]}
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # Should return first table only
    assert len(result) == 1
    assert "Table1Col" in result.columns
    assert result["Table1Col"].iloc[0] == "Value1"


def test_transform_string_large_dataset():
    """Test with a larger dataset to ensure performance and correctness."""
    # Create 100 rows of CSV string data
    csv_strings = []
    for i in range(100):
        csv_string = f"id,value,status\n{i * 2},{i * 10},active\n{i * 2 + 1},{i * 10 + 5},inactive"
        csv_strings.append(csv_string)

    df = pd.DataFrame(
        {
            "batch_id": list(range(100)),
            "string_data": csv_strings,
            "mime_type": ["text/csv"] * 100,
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
            "dataframe_include_source_fields_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # Should have 200 rows (2 from each of 100 CSV strings)
    assert len(result) == 200
    assert "id" in result.columns
    assert "value" in result.columns
    assert "status" in result.columns
    assert "batch_id" in result.columns

    # Verify some data
    assert result["status"].value_counts()["active"] == 100
    assert result["status"].value_counts()["inactive"] == 100


def test_transform_string_default_parameters():
    """Test with default parameter values."""
    df = pd.DataFrame(
        {"string_data": ['[{"a":1},{"a":2}]'], "mime_type": ["application/json"]}
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    # Only required parameter
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_string_column_name": "string_data"},
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    assert len(result) == 2
    assert "a" in result.columns
    assert result["a"].tolist() == [1, 2]


def test_original_string_column_excluded_with_source_fields():
    """Test including source fields in the output."""
    df = pd.DataFrame(
        {
            "source": ["api_1", "api_2"],
            "timestamp": ["2024-01-01", "2024-01-02"],
            "string_data": ['[{"value":100}]', '[{"value":200},{"value":300}]'],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_include_source_fields_bool": True,
        },
    )

    results = tools["transform_string_to_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe

    # Verify the parsed columns are present
    assert "value" in result.columns

    # Verify the original string column is NOT present (should be excluded)
    assert "string_data" not in result.columns

    # Verify other source fields ARE present when include_source_fields is True
    assert "source" in result.columns
    assert "timestamp" in result.columns


def test_html_fallback_never_uses_lxml(monkeypatch):
    """Every read_html invocation must specify a non-lxml flavor.

    Guards against regression of the semgrep lxml-in-pandas finding: if a
    future edit reintroduces a fallback that omits `flavor=`, pandas would
    default to lxml.
    """
    seen_flavors: list = []

    def _spy(*args, **kwargs):
        seen_flavors.append(kwargs.get("flavor"))
        raise ValueError("forced failure for every attempt")

    monkeypatch.setattr(pd, "read_html", _spy)

    df = pd.DataFrame(
        {
            "string_data": ["<table><tr><td>x</td></tr></table>"],
            "mime_type": ["text/html"],
        }
    )
    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
            "dataframe_ignore_errors_bool": True,
        },
    )

    tools["transform_string_to_dataframe"](msg, config)

    assert seen_flavors, "read_html was never called"
    assert all(
        f in {"bs4", "html5lib"} for f in seen_flavors
    ), f"read_html invoked without a safe flavor: {seen_flavors}"


def test_html_third_fallback_tries_bs4_before_html5lib(monkeypatch):
    """When the two BytesIO attempts fail, the raw-string fallback must try bs4 first."""
    call_log: list = []

    def _spy(data, *args, **kwargs):
        call_log.append((type(data).__name__, kwargs.get("flavor")))
        # Fail the two BytesIO attempts; let the bs4 raw-string attempt succeed.
        if call_log[-1][0] != "str":
            raise ValueError("force BytesIO attempts to fail")
        if kwargs.get("flavor") == "bs4":
            return [pd.DataFrame({"col": ["value"]})]
        raise ValueError("should not reach html5lib")

    monkeypatch.setattr(pd, "read_html", _spy)

    df = pd.DataFrame(
        {
            "string_data": ["<table><tr><td>value</td></tr></table>"],
            "mime_type": ["text/html"],
        }
    )
    msg = ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_string_column_name": "string_data",
            "dataframe_mime_type_column_name": "mime_type",
        },
    )

    tools["transform_string_to_dataframe"](msg, config)

    flavors_for_str = [flavor for datatype, flavor in call_log if datatype == "str"]
    assert (
        flavors_for_str[0] == "bs4"
    ), f"raw-string fallback order wrong: {flavors_for_str}"
