"""Tests for parquet_serialization utilities."""

import io
import uuid
import pandas as pd
import pytest

from common_core.utils.parquet_serialization import (
    serialize_complex_types,
    deserialize_complex_types,
    save_dataframe_to_parquet,
    load_dataframe_from_parquet,
)


def test_uuid_roundtrip():
    """Test that UUID values survive serialization and deserialization."""
    # Create a DataFrame with UUID values
    test_uuids = [uuid.uuid4() for _ in range(3)]
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "uuid_col": test_uuids,
            "name": ["Alice", "Bob", "Charlie"],
        }
    )

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Verify UUIDs are preserved
    assert len(df_loaded) == 3
    assert "uuid_col" in df_loaded.columns

    # Check that UUID values match
    for orig, loaded in zip(test_uuids, df_loaded["uuid_col"]):
        assert str(orig) == str(loaded), f"UUID mismatch: {orig} != {loaded}"
        # Check type is preserved (may be string after parquet roundtrip)
        assert isinstance(loaded, (uuid.UUID, str))


def test_uuid_with_null_values():
    """Test UUID column with null values."""
    test_uuids = [uuid.uuid4(), None, uuid.uuid4()]
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "uuid_col": test_uuids,
        }
    )

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Verify structure
    assert len(df_loaded) == 3
    assert "uuid_col" in df_loaded.columns

    # Check first UUID
    assert str(test_uuids[0]) == str(df_loaded["uuid_col"].iloc[0])

    # Check null is preserved
    assert pd.isna(df_loaded["uuid_col"].iloc[1])

    # Check third UUID
    assert str(test_uuids[2]) == str(df_loaded["uuid_col"].iloc[2])


def test_mixed_types_with_uuid():
    """Test DataFrame with UUID alongside other complex types."""
    test_data = {
        "id": [1, 2, 3],
        "uuid_col": [uuid.uuid4(), uuid.uuid4(), uuid.uuid4()],
        "list_col": [[1, 2], [3, 4], [5, 6]],
        "dict_col": [{"a": 1}, {"b": 2}, {"c": 3}],
        "str_col": ["foo", "bar", "baz"],
    }
    df = pd.DataFrame(test_data)

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Verify all columns present
    assert set(df_loaded.columns) == set(test_data.keys())

    # Verify UUID column
    for orig, loaded in zip(test_data["uuid_col"], df_loaded["uuid_col"]):
        assert str(orig) == str(loaded)

    # Verify list column
    assert df_loaded["list_col"].iloc[0] == [1, 2]

    # Verify dict column
    assert df_loaded["dict_col"].iloc[0] == {"a": 1}

    # Verify string column
    assert df_loaded["str_col"].iloc[0] == "foo"


def test_uuid_in_type_map():
    """Verify that UUID IS in the type map since it needs string conversion."""
    test_uuids = [uuid.uuid4() for _ in range(2)]
    df = pd.DataFrame(
        {
            "uuid_col": test_uuids,
            "list_col": [[1, 2], [3, 4]],  # This WILL be in type map
        }
    )

    # Check serialization
    df_serialized, type_map = serialize_complex_types(df)

    # UUID SHOULD be in type map (needs conversion to string)
    assert "uuid_col" in type_map
    assert type_map["uuid_col"] == "UUID"

    # UUID column should be converted to strings
    assert isinstance(df_serialized["uuid_col"].iloc[0], str)

    # List should be in type map (complex type)
    assert "list_col" in type_map
    assert type_map["list_col"] == "list"


def test_uuid_join_with_polars():
    """Test that UUID columns work correctly in joins via Polars."""
    from common_core.tools.function_tools import _perform_dataframe_join

    # Create test data with UUID columns
    shared_uuids = [uuid.uuid4(), uuid.uuid4(), uuid.uuid4()]

    left_df = pd.DataFrame(
        {
            "id": shared_uuids,
            "left_value": ["A", "B", "C"],
            "overlap_col": [1, 2, 3],
        }
    )

    right_df = pd.DataFrame(
        {
            "id": shared_uuids,
            "right_value": ["X", "Y", "Z"],
            "overlap_col": [10, 20, 30],
        }
    )

    # Perform inner join
    result = _perform_dataframe_join(
        left_df, right_df, how="inner", left_on="id", right_on="id"
    )

    # Verify join worked correctly
    assert len(result) == 3
    assert "id" in result.columns
    assert "left_value" in result.columns
    assert "right_value" in result.columns

    # Verify UUID column preserved
    assert "id" in result.columns
    for orig_uuid, result_uuid in zip(shared_uuids, result["id"]):
        # UUID should be reconstructed as UUID object
        assert isinstance(result_uuid, uuid.UUID)
        assert str(orig_uuid) == str(result_uuid)

    # Verify overlapping columns got suffixes
    assert "overlap_col_left" in result.columns
    assert "overlap_col_right" in result.columns
    assert result["overlap_col_left"].tolist() == [1, 2, 3]
    assert result["overlap_col_right"].tolist() == [10, 20, 30]


def test_mixed_type_column_handling():
    """Test that mixed-type columns are detected and converted to strings."""
    df = pd.DataFrame(
        {"id": [1, 2, 3], "mixed_col": [0.0, " ", 1.5], "normal_col": ["a", "b", "c"]}
    )

    # Serialize
    df_serialized, type_map = serialize_complex_types(df)

    # Mixed column should be in type map
    assert "mixed_col" in type_map
    assert type_map["mixed_col"] == "mixed_object"

    # All values should be strings now
    # In pandas 3.0+, str dtype returns StringDtype; in older versions it's object
    assert df_serialized["mixed_col"].dtype == "object" or pd.api.types.is_string_dtype(
        df_serialized["mixed_col"]
    )
    assert all(isinstance(v, str) for v in df_serialized["mixed_col"])
    assert df_serialized["mixed_col"].tolist() == ["0.0", " ", "1.5"]


def test_mixed_type_join_with_polars():
    """Test that DataFrames with mixed-type columns work in joins via Polars."""
    from common_core.tools.function_tools import _perform_dataframe_join

    # Create test data with mixed-type column (simulates the actual error case)
    left_df = pd.DataFrame(
        {
            "Field": [
                "AVA_BLNG__Log_Message__c_TotalRecords",
                "AVA_BLNG__Log_Message__c_Populated",
                "AVA_BLNG__Log_Message__c_Distinct",
            ],
            "Value": [0.0, " ", 1.5],  # Mixed float and string
            "euphonic_join": ["xjoin", "xjoin", "xjoin"],
        }
    )

    right_df = pd.DataFrame(
        {
            "Connection": ["SALESFORCE"],
            "SchemaName": ["Salesforce"],
            "TableName": ["AVA_BLNG__AvaTax_ExceptionLog__c"],
            "euphonic_join": ["xjoin"],
        }
    )

    # This should not raise an error anymore
    result = _perform_dataframe_join(
        left_df,
        right_df,
        how="inner",
        left_on="euphonic_join",
        right_on="euphonic_join",
    )

    # Verify join worked
    assert len(result) == 3
    assert "Field" in result.columns
    assert "Value" in result.columns
    assert "Connection" in result.columns

    # Verify all values are preserved as strings
    assert result["Value"].tolist() == ["0.0", " ", "1.5"]


def test_date_deserialization_bug():
    """Test that date columns in type_map are deserialized correctly.

    This reproduces the bug from an earlier bug report where
    date strings like '1990-01-01' were being passed to json.loads() which
    fails with JSONDecodeError: Extra data: line 1 column 5 (char 4).

    The bug occurs when an upstream service stores parquet files with type_map containing
    {'column_name': 'date'} and the column contains date strings.
    """
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Create a DataFrame with date strings (simulating Salesforce MIN/MAX on DATE columns)
    df = pd.DataFrame(
        {
            "StartDate_Min": ["1990-01-01", "2000-05-15", "2010-12-31"],
            "StartDate_Max": ["2029-12-01", "2025-06-30", "2020-01-01"],
            "EndDate_Min": ["1990-01-31", "2000-06-15", "2010-12-31"],
            "EndDate_Max": ["2029-12-31", "2025-07-31", "2020-02-01"],
        }
    )

    # Manually create type_map as it would be created by other code
    type_map = {
        "StartDate_Min": "date",
        "StartDate_Max": "date",
        "EndDate_Min": "date",
        "EndDate_Max": "date",
    }

    # Create parquet file with type_map in metadata (simulating an upstream writer)
    buffer = io.BytesIO()
    table = pa.Table.from_pandas(df)

    # Add type_map to metadata
    metadata = {b"euphonic_json_columns": json.dumps(type_map).encode("utf-8")}
    new_schema = table.schema.with_metadata(metadata)
    table = table.cast(new_schema)
    pq.write_table(table, buffer)

    # Now try to load it - this should fail with the current implementation
    buffer.seek(0)

    # This will raise JSONDecodeError: Extra data: line 1 column 5 (char 4)
    # because deserialize_complex_types tries to do json.loads('1990-01-01')
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # After fix, verify dates are properly converted to datetime
    assert len(df_loaded) == 3
    assert "StartDate_Min" in df_loaded.columns

    # Verify dates are converted to datetime objects
    assert pd.api.types.is_datetime64_any_dtype(df_loaded["StartDate_Min"])
    assert pd.api.types.is_datetime64_any_dtype(df_loaded["StartDate_Max"])

    # Verify the actual date values
    assert df_loaded["StartDate_Min"].iloc[0] == pd.Timestamp("1990-01-01")
    assert df_loaded["StartDate_Max"].iloc[0] == pd.Timestamp("2029-12-01")


def test_date_with_null_values():
    """Test that date columns with null values are handled correctly."""
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Create DataFrame with date strings including nulls
    df = pd.DataFrame(
        {
            "date_col": ["1990-01-01", None, "2025-12-31"],
            "id": [1, 2, 3],
        }
    )

    # Create type_map
    type_map = {"date_col": "date"}

    # Create parquet with metadata
    buffer = io.BytesIO()
    table = pa.Table.from_pandas(df)
    metadata = {b"euphonic_json_columns": json.dumps(type_map).encode("utf-8")}
    new_schema = table.schema.with_metadata(metadata)
    table = table.cast(new_schema)
    pq.write_table(table, buffer)

    # Load and verify
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    assert len(df_loaded) == 3
    assert pd.api.types.is_datetime64_any_dtype(df_loaded["date_col"])

    # Check first date
    assert df_loaded["date_col"].iloc[0] == pd.Timestamp("1990-01-01")

    # Check null is preserved (should be NaT for datetime)
    assert pd.isna(df_loaded["date_col"].iloc[1])

    # Check third date
    assert df_loaded["date_col"].iloc[2] == pd.Timestamp("2025-12-31")


def test_mixed_types_with_dates():
    """Test DataFrame with date columns alongside other complex types."""
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Create DataFrame with dates, lists, dicts, and strings
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "date_col": ["1990-01-01", "2000-05-15", "2010-12-31"],
            "list_col": [[1, 2], [3, 4], [5, 6]],
            "dict_col": [{"a": 1}, {"b": 2}, {"c": 3}],
            "str_col": ["foo", "bar", "baz"],
        }
    )

    # Serialize complex types (lists and dicts)
    df_serialized, auto_type_map = serialize_complex_types(df)

    # Manually add date to type_map (simulating external code adding date type)
    auto_type_map["date_col"] = "date"

    # Create parquet with combined type_map
    buffer = io.BytesIO()
    table = pa.Table.from_pandas(df_serialized)
    metadata = {b"euphonic_json_columns": json.dumps(auto_type_map).encode("utf-8")}
    new_schema = table.schema.with_metadata(metadata)
    table = table.cast(new_schema)
    pq.write_table(table, buffer)

    # Load and verify
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Verify all columns present
    assert set(df_loaded.columns) == {
        "id",
        "date_col",
        "list_col",
        "dict_col",
        "str_col",
    }

    # Verify date column
    assert pd.api.types.is_datetime64_any_dtype(df_loaded["date_col"])
    assert df_loaded["date_col"].iloc[0] == pd.Timestamp("1990-01-01")

    # Verify list column
    assert df_loaded["list_col"].iloc[0] == [1, 2]

    # Verify dict column
    assert df_loaded["dict_col"].iloc[0] == {"a": 1}

    # Verify string column
    assert df_loaded["str_col"].iloc[0] == "foo"


def test_tuple_roundtrip():
    """Test that tuple values are serialized and deserialized correctly.

    Tuples are JSON-serializable (become arrays) but json.loads() returns lists.
    This test verifies the current behavior.
    """
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "tuple_col": [(1, 2, 3), (4, 5, 6), (7, 8, 9)],
            "nested_tuple": [("a", "b"), ("c", "d"), ("e", "f")],
        }
    )

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Check if tuples are preserved or converted to lists
    assert len(df_loaded) == 3
    assert "tuple_col" in df_loaded.columns

    # Check first value - may be list or tuple depending on implementation
    first_value = df_loaded["tuple_col"].iloc[0]
    # Either tuple is preserved or converted to list
    assert first_value == (1, 2, 3) or first_value == [1, 2, 3]


def test_set_roundtrip():
    """Test that set values are handled during serialization.

    Sets are not directly JSON-serializable, so they need special handling.
    This test documents the current behavior.
    """
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "set_col": [{1, 2, 3}, {4, 5, 6}, {7, 8, 9}],
        }
    )

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Check that data is preserved (may be as list or set)
    assert len(df_loaded) == 3
    assert "set_col" in df_loaded.columns

    # Sets may be converted to lists and order not preserved
    first_value = df_loaded["set_col"].iloc[0]
    assert set(first_value) == {1, 2, 3}


def test_timedelta_roundtrip():
    """Test that pd.Timedelta values are handled correctly.

    Note: pd.Timedelta is intentionally excluded from PARQUET_CLEAN_TYPES
    to avoid precision errors. This test verifies the serialization behavior.
    """
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "timedelta_col": [
                pd.Timedelta(days=1),
                pd.Timedelta(hours=2),
                pd.Timedelta(seconds=30),
            ],
        }
    )

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Check that timedeltas are preserved
    assert len(df_loaded) == 3
    assert "timedelta_col" in df_loaded.columns

    # Verify values are preserved (may be as Timedelta or converted)
    assert df_loaded["timedelta_col"].iloc[0] == pd.Timedelta(days=1)


def test_datetime_roundtrip():
    """Test that Python datetime objects are handled correctly.

    Python datetime.datetime is different from pd.Timestamp.
    This test verifies serialization behavior.
    """
    from datetime import datetime

    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "datetime_col": [
                datetime(2024, 1, 1, 12, 0, 0),
                datetime(2024, 6, 15, 15, 30, 0),
                datetime(2024, 12, 31, 23, 59, 59),
            ],
        }
    )

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Check that datetimes are preserved
    assert len(df_loaded) == 3
    assert "datetime_col" in df_loaded.columns

    # Verify values - may be converted to pd.Timestamp
    first_value = df_loaded["datetime_col"].iloc[0]
    assert first_value == datetime(2024, 1, 1, 12, 0, 0) or first_value == pd.Timestamp(
        "2024-01-01 12:00:00"
    )


def test_decimal_roundtrip():
    """Test that Decimal values are handled correctly.

    Decimal is commonly used for financial data requiring exact precision.
    This test verifies serialization behavior.
    """
    from decimal import Decimal

    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "decimal_col": [
                Decimal("123.45"),
                Decimal("678.90"),
                Decimal("999.99"),
            ],
        }
    )

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Check that decimals are preserved
    assert len(df_loaded) == 3
    assert "decimal_col" in df_loaded.columns

    # Verify values - may be converted to float or string
    first_value = df_loaded["decimal_col"].iloc[0]
    # Check if preserved as Decimal or converted to float
    if isinstance(first_value, Decimal):
        assert first_value == Decimal("123.45")
    else:
        # May be float or string representation
        assert float(first_value) == 123.45


def test_frozenset_roundtrip():
    """Test that frozenset values are handled during serialization.

    Frozensets are immutable sets and not directly JSON-serializable.
    This test documents the current behavior.
    """
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "frozenset_col": [
                frozenset([1, 2, 3]),
                frozenset([4, 5, 6]),
                frozenset([7, 8, 9]),
            ],
        }
    )

    # Serialize and deserialize
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Check that data is preserved (may be as list, set, or frozenset)
    assert len(df_loaded) == 3
    assert "frozenset_col" in df_loaded.columns

    # Frozensets may be converted to lists and order not preserved
    first_value = df_loaded["frozenset_col"].iloc[0]
    assert set(first_value) == {1, 2, 3}


def test_global_metadata_roundtrip():
    """Test that global metadata is preserved during save/load roundtrip."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
        }
    )

    global_metadata = {
        "test_key": "test_value",
        "nested": {"foo": "bar", "num": 42},
    }

    # Save with global metadata
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer, global_metadata)
    buffer.seek(0)

    # Load and verify global metadata
    df_loaded, loaded_metadata = load_dataframe_from_parquet(buffer)

    # Verify DataFrame is preserved
    pd.testing.assert_frame_equal(df, df_loaded)

    # Verify global metadata is preserved
    assert loaded_metadata == global_metadata


def test_global_metadata_backward_compatibility():
    """Test that Parquet files without global metadata load correctly."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "value": ["a", "b", "c"],
        }
    )

    # Save WITHOUT global metadata (old behavior)
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer)
    buffer.seek(0)

    # Load should return empty dict for global metadata
    df_loaded, loaded_metadata = load_dataframe_from_parquet(buffer)

    # Verify DataFrame is preserved
    pd.testing.assert_frame_equal(df, df_loaded)

    # Verify global metadata is empty dict
    assert loaded_metadata == {}


def test_global_metadata_with_complex_types():
    """Test that global metadata works alongside complex type preservation."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "list_col": [[1, 2], [3, 4], [5, 6]],
            "dict_col": [{"a": 1}, {"b": 2}, {"c": 3}],
        }
    )

    global_metadata = {"workflow_id": "test-123", "parameters": {"mode": "production"}}

    # Save with both complex types and global metadata
    buffer = io.BytesIO()
    save_dataframe_to_parquet(df, buffer, global_metadata)
    buffer.seek(0)

    # Load and verify both
    df_loaded, loaded_metadata = load_dataframe_from_parquet(buffer)

    # Verify DataFrame with complex types is preserved
    assert df_loaded["list_col"].iloc[0] == [1, 2]
    assert df_loaded["dict_col"].iloc[0] == {"a": 1}

    # Verify global metadata is preserved
    assert loaded_metadata == global_metadata


def test_datetime_type_hint_deserialization():
    """Test that 'datetime' type hint is handled correctly.

    This reproduces the bug where external systems (like Salesforce) store
    parquet files with type_map containing {'column_name': 'datetime'} and the
    column contains datetime strings like '3000-01-01 00:00:00'.

    The bug: json.loads('3000-01-01 00:00:00') parses '3000' as a valid JSON
    number, then fails on '-01-01 00:00:00' with JSONDecodeError.
    """
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Create DataFrame with datetime strings including far-future dates
    df = pd.DataFrame(
        {
            "ValidToDate_Max": [
                "3000-01-01 00:00:00",  # Far-future (out of pandas range)
                "2024-11-26 07:51:36",  # Normal date
                None,  # Null value
            ],
            "ValidToDate_Min": [
                "9999-12-31 23:59:59",  # Another far-future date
                "2025-06-30 12:30:00",  # Normal date
                "2020-01-01 00:00:00",  # Normal date
            ],
        }
    )

    # Type map as stored by external systems (the key issue: "datetime" not "date")
    type_map = {
        "ValidToDate_Max": "datetime",
        "ValidToDate_Min": "datetime",
    }

    # Create parquet file with type_map in metadata
    buffer = io.BytesIO()
    table = pa.Table.from_pandas(df)
    metadata = {b"euphonic_json_columns": json.dumps(type_map).encode("utf-8")}
    new_schema = table.schema.with_metadata(metadata)
    table = table.cast(new_schema)
    pq.write_table(table, buffer)

    # Load - should NOT raise JSONDecodeError
    buffer.seek(0)
    df_loaded, _ = load_dataframe_from_parquet(buffer)

    # Verify structure
    assert len(df_loaded) == 3
    assert "ValidToDate_Max" in df_loaded.columns
    assert "ValidToDate_Min" in df_loaded.columns

    # Verify datetime columns are datetime type
    assert pd.api.types.is_datetime64_any_dtype(df_loaded["ValidToDate_Max"])
    assert pd.api.types.is_datetime64_any_dtype(df_loaded["ValidToDate_Min"])

    # Verify normal dates are properly parsed
    assert df_loaded["ValidToDate_Max"].iloc[1] == pd.Timestamp("2024-11-26 07:51:36")
    assert df_loaded["ValidToDate_Min"].iloc[1] == pd.Timestamp("2025-06-30 12:30:00")
    assert df_loaded["ValidToDate_Min"].iloc[2] == pd.Timestamp("2020-01-01 00:00:00")

    # Pandas 3.0+ uses datetime64[us] which supports a much wider range (years 1-9999)
    # Pandas <3.0 uses datetime64[ns] with limited range (~1677-2262), far-future dates become NaT
    pandas_version = tuple(int(x) for x in pd.__version__.split(".")[:2])
    if pandas_version >= (3, 0):
        # Pandas 3.0+: far-future dates are supported
        assert df_loaded["ValidToDate_Max"].iloc[0] == pd.Timestamp(
            "3000-01-01 00:00:00"
        )
        assert df_loaded["ValidToDate_Min"].iloc[0] == pd.Timestamp(
            "9999-12-31 23:59:59"
        )
    else:
        # Pandas <3.0: far-future dates become NaT with errors="coerce"
        assert pd.isna(df_loaded["ValidToDate_Max"].iloc[0])  # 3000-01-01 -> NaT
        assert pd.isna(df_loaded["ValidToDate_Min"].iloc[0])  # 9999-12-31 -> NaT

    # Null value preserved as NaT
    assert pd.isna(df_loaded["ValidToDate_Max"].iloc[2])
