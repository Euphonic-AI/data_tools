import pytest
import uuid
import json
from unittest.mock import patch

import pandas as pd

from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)

# Global variables
# Note: I really hate globals and they should be avoided, but python...
# quote: "Global variables are evil" - Linus Torvalds


def test_data_element_manual_constructor():
    """Test the Data Element class."""

    # Test the default constructor
    data = ServiceData(uri="test_uri")
    assert data.uri == "test_uri"
    assert data.dataframe is None


def test_data_element_from_uri_csv():
    # Test the from_uri constructor
    data = ServiceData.from_uri("./tests/data/simple.csv")
    assert data.dataframe.equals(
        pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
    )

    # Test the from_uri constructor with an unknown file type
    with pytest.raises(ValueError):
        ServiceData.from_uri("./tests/data/simple.unknown")


def test_data_element_from_uri_parquet():
    # Test the from_uri constructor
    data = ServiceData.from_uri("./tests/data/simple.parquet")
    assert data.dataframe.equals(
        pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
    )


def test_data_element_from_uri_empty():
    # Test the from_uri constructor
    data = ServiceData.from_uri("./tests/data/empty.csv")
    assert data.dataframe.equals(pd.DataFrame())


def test_data_element_from_parameter():
    # Test the from_parameter constructor
    data = ServiceData.from_parameter('{"a": [1, 2, 3]}')
    assert data.dataframe.equals(pd.DataFrame({"a": [1, 2, 3]}))


def test_service_message_manual_constructor():
    """Test the Service Message class."""

    # Test the default constructor
    message = ServiceMessage()
    assert message.metadata == {}


def test_service_message_defaults():
    # Test the default constructor
    message = ServiceMessage()
    assert message.metadata == {}
    assert message.data == {}


def test_service_message_named_data():
    # Test the named data constructor
    data = ServiceData(uri="test_uri")
    message = ServiceMessage(data={"test": data})
    assert message.metadata == {}
    assert message.data["test"].uri == "test_uri"
    assert message.data["test"].dataframe is None


def test_service_config_defaults():
    # Test the default constructor
    config = ServiceConfig()
    assert config.input_sources == {}
    assert config.parameters == {}


def test_service_config_named_parameters():
    # Test the named parameters constructor
    config = ServiceConfig(parameters={"test": "value"})
    assert config.input_sources == {}
    assert config.parameters["test"] == "value"
    assert config.parameters != {}


def test_service_config_named_input_sources():
    # Test the named input_sources constructor
    config = ServiceConfig(input_sources={"test": "value"})
    assert config.input_sources["test"] == "value"
    assert config.parameters == {}
    assert config.input_sources != {}


def test_service_message_to_json():
    # Test the to_json method
    data = ServiceData(uri="test_uri", dataframe=pd.DataFrame({"a": [1, 2, 3]}))
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    assert isinstance(json_str, str)
    assert '"test":' in json_str
    assert test_data["data"]["test"]["uri"] == "test_uri"
    assert test_data["data"]["test"]["dataframe"]["a"]["0"] == 1


def test_service_message_to_json_nan():
    # Test the to_json method with NaN values
    data = ServiceData(
        uri="test_uri", dataframe=pd.DataFrame({"a": [1, 2, float("nan")]})
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    assert isinstance(json_str, str)
    assert '"test":' in json_str
    assert test_data["data"]["test"]["dataframe"]["a"]["2"] is None


def test_service_message_to_json_types_list():
    # Test the to_json method with NaN values
    data = ServiceData(
        uri="test_uri",
        dataframe=pd.DataFrame(
            {"a": [1, 2, 3], "b": [[0, 1, 2], [3, 4, 5], [6, 7, 8]]}
        ),
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    assert isinstance(json_str, str)
    assert '"test":' in json_str
    assert test_data["data"]["test"]["dataframe"]["b"]["2"] == [6, 7, 8]


def test_service_message_to_json_types_dict():
    # Test the to_json method with NaN values
    data = ServiceData(
        uri="test_uri",
        dataframe=pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": [{"color": "blue"}, {"color": "red"}, {"color": "green"}],
            }
        ),
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    assert isinstance(json_str, str)
    assert '"test":' in json_str
    assert test_data["data"]["test"]["dataframe"]["b"]["2"] == {"color": "green"}


def test_service_message_to_json_types_set():
    # Test the to_json method with NaN values
    data = ServiceData(
        uri="test_uri",
        dataframe=pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": [{1, 2}, {3, 4}, {5, 6}],
            }
        ),
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    assert isinstance(json_str, str)
    assert '"test":' in json_str
    assert test_data["data"]["test"]["dataframe"]["b"]["2"] == [5, 6]


def test_service_message_to_json_types_uuid():
    # Test the to_json method with UUID values
    test_uuid = uuid.uuid4()
    data = ServiceData(
        uri="test_uri",
        dataframe=pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": [uuid.uuid4(), uuid.uuid4(), test_uuid],
            }
        ),
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    assert isinstance(json_str, str)
    assert '"test":' in json_str
    assert test_data["data"]["test"]["dataframe"]["b"]["2"] == str(test_uuid)


def test_service_message_to_json_types_pandas_timestamp():
    # Test the to_json method with pandas Timestamp values
    ts1 = pd.Timestamp("2023-01-01 12:00:00")
    ts2 = pd.Timestamp("2023-06-15 18:30:00")
    ts3 = pd.Timestamp("2023-12-31 23:59:59")

    data = ServiceData(
        uri="test_uri",
        dataframe=pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": [ts1, ts2, ts3],
            }
        ),
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    assert isinstance(json_str, str)
    assert '"test":' in json_str
    assert test_data["data"]["test"]["dataframe"]["b"]["0"] == ts1.isoformat()
    assert test_data["data"]["test"]["dataframe"]["b"]["1"] == ts2.isoformat()
    assert test_data["data"]["test"]["dataframe"]["b"]["2"] == ts3.isoformat()


def test_service_message_to_json_mixed_types_with_uuid_timestamp():
    # Test with mixed types including UUID and Timestamp
    test_uuid1 = uuid.uuid4()
    test_uuid2 = uuid.uuid4()
    ts1 = pd.Timestamp("2023-01-01 10:00:00")
    ts2 = pd.Timestamp("2023-12-25 14:30:00")

    data = ServiceData(
        uri="test_uri",
        dataframe=pd.DataFrame(
            {
                "id": [test_uuid1, test_uuid2],
                "timestamp": [ts1, ts2],
                "name": ["Alice", "Bob"],
                "age": [25, 30],
                "active": [True, False],
                "scores": [[85, 90], [78, 82]],
                "metadata": [{"city": "NYC"}, {"city": "LA"}],
            }
        ),
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    assert isinstance(json_str, str)
    assert test_data["data"]["test"]["dataframe"]["id"]["0"] == str(test_uuid1)
    assert test_data["data"]["test"]["dataframe"]["id"]["1"] == str(test_uuid2)
    assert test_data["data"]["test"]["dataframe"]["timestamp"]["0"] == ts1.isoformat()
    assert test_data["data"]["test"]["dataframe"]["timestamp"]["1"] == ts2.isoformat()
    assert test_data["data"]["test"]["dataframe"]["name"]["0"] == "Alice"
    assert test_data["data"]["test"]["dataframe"]["age"]["1"] == 30
    assert test_data["data"]["test"]["dataframe"]["active"]["0"] is True
    assert test_data["data"]["test"]["dataframe"]["scores"]["1"] == [78, 82]
    assert test_data["data"]["test"]["dataframe"]["metadata"]["0"] == {"city": "NYC"}


def test_service_message_no_warnings_for_supported_types():
    # Test that no warnings are logged for UUID and Timestamp types
    with patch("common_core.data_classes.base_classes.logger") as mock_logger:
        test_uuid = uuid.uuid4()
        ts = pd.Timestamp("2023-06-15 12:00:00")

        data = ServiceData(
            uri="test_uri",
            dataframe=pd.DataFrame(
                {
                    "uuid_col": [test_uuid],
                    "timestamp_col": [ts],
                    "string_col": ["test"],
                    "int_col": [42],
                    "float_col": [3.14],
                    "bool_col": [True],
                    "list_col": [[1, 2, 3]],
                    "dict_col": [{"key": "value"}],
                    "none_col": [None],
                }
            ),
        )
        message = ServiceMessage(data={"test": data})
        json_str = message.to_json()

        # Verify no warnings were logged
        mock_logger.warning.assert_not_called()

        # Verify the conversion worked correctly
        test_data = json.loads(json_str)
        assert test_data["data"]["test"]["dataframe"]["uuid_col"]["0"] == str(test_uuid)
        assert (
            test_data["data"]["test"]["dataframe"]["timestamp_col"]["0"]
            == ts.isoformat()
        )


def test_service_message_to_json_nan_with_timestamps():
    # Test NaN handling with timestamps present
    ts = pd.Timestamp("2023-06-15 12:00:00")

    data = ServiceData(
        uri="test_uri",
        dataframe=pd.DataFrame(
            {
                "timestamp": [ts, pd.NaT, ts],  # pd.NaT is pandas' NaN for timestamps
                "values": [1.0, float("nan"), 3.0],
                "mixed": [{"a": float("nan")}, [float("nan"), 2], "test"],
            }
        ),
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    # Check timestamp handling
    assert test_data["data"]["test"]["dataframe"]["timestamp"]["0"] == ts.isoformat()
    assert (
        test_data["data"]["test"]["dataframe"]["timestamp"]["1"] is None
    )  # pd.NaT becomes None
    assert test_data["data"]["test"]["dataframe"]["timestamp"]["2"] == ts.isoformat()

    # Check NaN handling in other columns
    assert test_data["data"]["test"]["dataframe"]["values"]["1"] is None
    assert test_data["data"]["test"]["dataframe"]["mixed"]["0"]["a"] is None
    assert test_data["data"]["test"]["dataframe"]["mixed"]["1"][0] is None


def test_service_message_to_json_timestamp_formats():
    # Test various timestamp formats and timezones
    ts_naive = pd.Timestamp("2023-06-15 12:00:00")
    ts_utc = pd.Timestamp("2023-06-15 12:00:00", tz="UTC")
    ts_et = pd.Timestamp("2023-06-15 12:00:00", tz="US/Eastern")
    ts_microseconds = pd.Timestamp("2023-06-15 12:00:00.123456")

    data = ServiceData(
        uri="test_uri",
        dataframe=pd.DataFrame(
            {
                "naive": [ts_naive],
                "utc": [ts_utc],
                "eastern": [ts_et],
                "microseconds": [ts_microseconds],
            }
        ),
    )
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    # All timestamps should be converted to ISO format strings
    assert test_data["data"]["test"]["dataframe"]["naive"]["0"] == ts_naive.isoformat()
    assert test_data["data"]["test"]["dataframe"]["utc"]["0"] == ts_utc.isoformat()
    assert test_data["data"]["test"]["dataframe"]["eastern"]["0"] == ts_et.isoformat()
    assert (
        test_data["data"]["test"]["dataframe"]["microseconds"]["0"]
        == ts_microseconds.isoformat()
    )


def test_service_data_dtypes_auto_inferred():
    """Test that dtypes are automatically inferred from DataFrame."""
    df = pd.DataFrame(
        {
            "int_col": pd.Series([1, 2, 3], dtype="int64"),
            "float_col": pd.Series([1.5, 2.5, 3.5], dtype="float64"),
            "str_col": pd.Series(["a", "b", "c"], dtype="object"),
            "nullable_int": pd.Series([1, 2, None], dtype="Int64"),
        }
    )

    data = ServiceData(uri="test_uri", dataframe=df)

    # Dtypes should be automatically inferred
    assert data.dtypes == {
        "int_col": "int64",
        "float_col": "float64",
        "str_col": "object",
        "nullable_int": "Int64",
    }


def test_service_data_dtypes_from_dict_with_dtypes():
    """Test that dtypes are applied when creating DataFrame from dict."""
    dataframe_dict = {
        "int_col": {0: "1", 1: "2", 2: "None"},
        "float_col": {0: "1.5", 1: "2.5", 2: "None"},
        "str_col": {0: "a", 1: "b", 2: "c"},
    }

    dtypes_dict = {
        "int_col": "Int64",
        "float_col": "Float64",
        "str_col": "string",
    }

    data = ServiceData(uri="test_uri", dataframe=dataframe_dict, dtypes=dtypes_dict)

    # Check dtypes were applied
    assert data.dataframe["int_col"].dtype == "Int64"
    assert data.dataframe["float_col"].dtype == "Float64"
    assert data.dataframe["str_col"].dtype == "string"

    # Check values - 'None' string should be converted to pd.NA
    assert data.dataframe["int_col"].iloc[0] == 1
    assert data.dataframe["int_col"].iloc[1] == 2
    assert pd.isna(data.dataframe["int_col"].iloc[2])  # 'None' -> NA


def test_service_message_to_json_preserves_dtypes():
    """Test that to_json() includes dtype information."""
    df = pd.DataFrame(
        {
            "nullable_int": pd.Series([1, 2, None], dtype="Int64"),
            "nullable_float": pd.Series([1.5, None, 3.5], dtype="Float64"),
            "string_col": pd.Series(["a", "b", "c"], dtype="string"),
            "bool_col": pd.Series([True, False, None], dtype="boolean"),
        }
    )

    data = ServiceData(uri="test_uri", dataframe=df)
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    # Check that dtypes are included in JSON
    assert "dtypes" in test_data["data"]["test"]
    dtypes = test_data["data"]["test"]["dtypes"]

    assert dtypes["nullable_int"] == "Int64"
    assert dtypes["nullable_float"] == "Float64"
    assert dtypes["string_col"] == "string"
    assert dtypes["bool_col"] == "boolean"


def test_service_message_to_json_roundtrip_preserves_dtypes():
    """Test that dtypes are preserved through a complete JSON roundtrip."""
    # Create DataFrame with various nullable types
    # Note: Use nullable Int64 instead of regular int64 to handle JSON roundtrip properly
    original_df = pd.DataFrame(
        {
            "nullable_int": pd.Series([1, 2, None, 4], dtype="Int64"),
            "nullable_float": pd.Series([1.5, None, 3.5, 4.5], dtype="Float64"),
            "string_col": pd.Series(["a", "None", "c", ""], dtype="string"),
            "regular_int": pd.Series(
                [10, 20, 30, 40], dtype="Int64"
            ),  # Use Int64 for JSON compatibility
        }
    )

    # Serialize to JSON
    data = ServiceData(uri="test_uri", dataframe=original_df)
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    # Reconstruct ServiceData from JSON
    reconstructed_data = ServiceData(
        uri=test_data["data"]["test"]["uri"],
        dataframe=test_data["data"]["test"]["dataframe"],
        dtypes=test_data["data"]["test"]["dtypes"],
    )

    # Check dtypes were preserved
    assert reconstructed_data.dataframe["nullable_int"].dtype == "Int64"
    assert reconstructed_data.dataframe["nullable_float"].dtype == "Float64"
    assert reconstructed_data.dataframe["string_col"].dtype == "string"
    assert reconstructed_data.dataframe["regular_int"].dtype == "Int64"

    # Check values were preserved
    assert reconstructed_data.dataframe["nullable_int"].iloc[0] == 1
    assert pd.isna(reconstructed_data.dataframe["nullable_int"].iloc[2])
    assert reconstructed_data.dataframe["nullable_float"].iloc[0] == 1.5
    assert pd.isna(reconstructed_data.dataframe["nullable_float"].iloc[1])
    assert reconstructed_data.dataframe["regular_int"].iloc[0] == 10
    assert reconstructed_data.dataframe["regular_int"].iloc[3] == 40


def test_service_data_dtypes_invalid_dtype_warning():
    """Test that invalid dtypes log a warning but don't crash."""
    dataframe_dict = {"col1": {0: "1", 1: "2", 2: "3"}}
    dtypes_dict = {"col1": "InvalidDtype"}

    with patch("common_core.data_classes.base_classes.logger") as mock_logger:
        data = ServiceData(uri="test_uri", dataframe=dataframe_dict, dtypes=dtypes_dict)

        # Should have logged a warning
        mock_logger.warning.assert_called_once()
        warning_msg = mock_logger.warning.call_args[0][0]
        assert "Could not apply dtype" in warning_msg
        assert "InvalidDtype" in warning_msg

        # DataFrame should still be created with default dtype
        assert data.dataframe is not None


def test_service_data_dtypes_empty_dataframe():
    """Test dtype handling with empty DataFrame."""
    df = pd.DataFrame()
    data = ServiceData(uri="test_uri", dataframe=df)

    # Empty DataFrame should have empty dtypes dict
    assert data.dtypes == {}


def test_service_message_to_json_all_nullable_types():
    """Test all nullable pandas dtypes through JSON serialization."""
    df = pd.DataFrame(
        {
            "Int8": pd.Series([1, None], dtype="Int8"),
            "Int16": pd.Series([100, None], dtype="Int16"),
            "Int32": pd.Series([1000, None], dtype="Int32"),
            "Int64": pd.Series([10000, None], dtype="Int64"),
            "UInt8": pd.Series([1, None], dtype="UInt8"),
            "UInt16": pd.Series([100, None], dtype="UInt16"),
            "UInt32": pd.Series([1000, None], dtype="UInt32"),
            "UInt64": pd.Series([10000, None], dtype="UInt64"),
            "Float32": pd.Series([1.5, None], dtype="Float32"),
            "Float64": pd.Series([2.5, None], dtype="Float64"),
            "boolean": pd.Series([True, None], dtype="boolean"),
            "string": pd.Series(["test", None], dtype="string"),
        }
    )

    data = ServiceData(uri="test_uri", dataframe=df)
    message = ServiceMessage(data={"test": data})
    json_str = message.to_json()
    test_data = json.loads(json_str)

    # Verify all dtypes are captured
    dtypes = test_data["data"]["test"]["dtypes"]
    assert dtypes["Int8"] == "Int8"
    assert dtypes["Int16"] == "Int16"
    assert dtypes["Int32"] == "Int32"
    assert dtypes["Int64"] == "Int64"
    assert dtypes["UInt8"] == "UInt8"
    assert dtypes["UInt16"] == "UInt16"
    assert dtypes["UInt32"] == "UInt32"
    assert dtypes["UInt64"] == "UInt64"
    assert dtypes["Float32"] == "Float32"
    assert dtypes["Float64"] == "Float64"
    assert dtypes["boolean"] == "boolean"
    assert dtypes["string"] == "string"


def test_service_message_to_json_nested_list_in_dict():
    """
    Test that dict columns containing nested lists serialize correctly.

    This tests a bug where parquet files with type metadata like
    {'insights': 'dict', 'risks': 'dict'} are deserialized and the
    dict values contain lists, causing ValueError in to_json().

    The error was:
    ValueError: The truth value of an array with more than one element is ambiguous.
    """
    df = pd.DataFrame(
        {
            "id": ["row1", "row2"],
            "insights": [
                {
                    "title": "Test Insight",
                    "recommended_steps": [
                        {"step": 1, "description": "First step"},
                        {"step": 2, "description": "Second step"},
                    ],
                },
                {
                    "title": "Another Insight",
                    "recommended_steps": [{"step": 1, "description": "Do something"}],
                },
            ],
        }
    )

    data = ServiceData(uri="test", dataframe=df)
    msg = ServiceMessage(data={"output": data})

    # This should succeed without raising ValueError
    json_str = msg.to_json()
    test_data = json.loads(json_str)

    # Verify the nested structure is preserved
    assert (
        test_data["data"]["output"]["dataframe"]["insights"]["0"]["title"]
        == "Test Insight"
    )
    assert (
        len(
            test_data["data"]["output"]["dataframe"]["insights"]["0"][
                "recommended_steps"
            ]
        )
        == 2
    )
    assert (
        test_data["data"]["output"]["dataframe"]["insights"]["0"]["recommended_steps"][
            0
        ]["step"]
        == 1
    )


if __name__ == "__main__":
    pass
    # test_service_message_to_json_nan()
    # pytest.main(["-v", __file__])
    # test_data_element_from_uri_empty()
