"""Utilities for Parquet serialization with Python type preservation.

This module provides utilities to serialize DataFrames to Parquet format while
preserving exact Python data types (lists, dicts, nested structures) that
Parquet doesn't natively support.

The approach uses JSON serialization for complex types and stores metadata
in the Parquet schema to enable perfect type restoration on load.

See ADR-0001 for design rationale.
"""

import json
import io
import logging
import uuid
from typing import Tuple, Dict, Union, Optional, Any

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common_core.utils.logger_utils import get_logger

logger: logging.Logger = get_logger(__name__)

# Types that Parquet handles natively without serialization
PARQUET_CLEAN_TYPES = (
    # Python primitives
    int,
    float,
    bool,
    str,
    type(None),
    # NumPy types
    np.integer,
    np.floating,
    np.bool_,
    np.str_,
    np.bytes_,
    # Pandas types that Parquet handles well
    pd.Timestamp,
    # Note: pd.Timedelta is intentionally excluded to avoid precision errors
    # Note: UUID is handled specially via string conversion, see serialize_complex_types()
)


def convert_ndarrays_to_lists(obj):
    """Recursively convert numpy arrays to lists for JSON serialization.

    This handles nested structures (dicts containing arrays, lists of dicts, etc.)
    """
    if isinstance(obj, np.ndarray):
        return convert_ndarrays_to_lists(obj.tolist())
    elif isinstance(obj, dict):
        return {k: convert_ndarrays_to_lists(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_ndarrays_to_lists(item) for item in obj]
    else:
        return obj


def serialize_complex_types(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Auto-detect and serialize non-Parquet-native types to JSON strings.

    Examines each column and serializes any values that are not in the
    PARQUET_CLEAN_TYPES whitelist. This includes lists, dicts, tuples,
    custom objects, and other complex Python types.

    Args:
        df: DataFrame to serialize

    Returns:
        Tuple of (serialized_dataframe, type_map)
        - serialized_dataframe: Copy of df with complex types converted to JSON strings
        - type_map: Dict mapping column names to their original type names

    Raises:
        Warning logged if a value is not JSON serializable (falls back to str())
    """
    df_copy = df.copy()
    type_map: Dict[str, str] = {}

    for col in df.columns:
        # Find first non-null value to check type
        non_null_values = df[col].dropna()
        if len(non_null_values) == 0:
            continue

        sample_value = non_null_values.iloc[0]

        # Check for object dtype - may contain mixed types
        # PyArrow infers types from values, not pandas dtypes, so we must handle this
        if df[col].dtype == "object":
            # Get unique types in the column (excluding NaN)
            unique_types = set(type(val).__name__ for val in non_null_values)

            # If mixed types detected, convert entire column to string
            if len(unique_types) > 1:
                logger.warning(
                    f"Column '{col}' contains mixed types: {unique_types}. "
                    f"Converting entire column to string for PyArrow compatibility."
                )
                type_map[col] = "mixed_object"
                df_copy[col] = df[col].astype(str)
                continue

        # Special handling for UUID - convert to string for PyArrow compatibility
        if isinstance(sample_value, uuid.UUID):
            type_map[col] = "UUID"
            df_copy[col] = df[col].apply(lambda x: str(x) if pd.notna(x) else x)
            logger.info(f"Converting column '{col}' (type: UUID) to string for Parquet")
            continue

        # If NOT a clean type, serialize to JSON
        if not isinstance(sample_value, PARQUET_CLEAN_TYPES):
            type_name = type(sample_value).__name__
            type_map[col] = type_name

            # Serialize entire column with error handling
            def safe_json_dumps(x):
                # Check for null/NaN - use try/except for robustness with complex types
                try:
                    if pd.isna(x):
                        return x
                except (ValueError, TypeError):
                    # pd.isna() can fail with complex types like lists
                    # If it fails, the value is not NaN, proceed with serialization
                    pass

                # Convert any numpy arrays to lists (including nested ones)
                x = convert_ndarrays_to_lists(x)

                # Convert sets and frozensets to lists for JSON serialization
                if isinstance(x, (set, frozenset)):
                    x = list(x)

                try:
                    return json.dumps(x)
                except (TypeError, ValueError) as e:
                    logger.warning(
                        f"Column '{col}' value not JSON serializable: {e}. "
                        f"Falling back to string representation."
                    )
                    return str(x)

            df_copy[col] = df[col].apply(safe_json_dumps)
            logger.info(f"Serializing column '{col}' (type: {type_name}) to JSON")

    return df_copy, type_map


def deserialize_complex_types(
    df: pd.DataFrame, type_map: Dict[str, str]
) -> pd.DataFrame:
    """Restore original Python types from JSON strings using type map.

    Args:
        df: DataFrame with JSON string columns
        type_map: Mapping of column names to original type names

    Returns:
        DataFrame with restored Python types
    """
    for col, original_type in type_map.items():
        if col not in df.columns:
            logger.warning(
                f"Column '{col}' in type map not found in DataFrame, skipping deserialization"
            )
            continue

        # Special handling for UUID - reconstruct from string
        if original_type == "UUID":
            df[col] = df[col].apply(lambda x: uuid.UUID(x) if pd.notna(x) else x)
            logger.debug(f"Deserialized column '{col}' back to UUID")
            continue

        # Special handling for mixed_object - already strings, no deserialization needed
        if original_type == "mixed_object":
            logger.debug(
                f"Column '{col}' was auto-converted from mixed types, keeping as strings"
            )
            continue

        # Special handling for date/datetime - convert string to datetime
        if original_type in ("date", "datetime"):
            df[col] = pd.to_datetime(df[col], errors="coerce")
            logger.debug(
                f"Deserialized column '{col}' back to datetime from {original_type}"
            )
            continue

        # Special handling for Timedelta - convert string to timedelta
        if original_type == "Timedelta":
            df[col] = pd.to_timedelta(df[col], errors="coerce")
            logger.debug(f"Deserialized column '{col}' back to Timedelta")
            continue

        # Special handling for set - convert from JSON array back to set
        if original_type == "set":
            df[col] = df[col].apply(lambda x: set(json.loads(x)) if pd.notna(x) else x)
            logger.debug(f"Deserialized column '{col}' back to set")
            continue

        # Special handling for frozenset - convert from JSON array back to frozenset
        if original_type == "frozenset":
            df[col] = df[col].apply(
                lambda x: frozenset(json.loads(x)) if pd.notna(x) else x
            )
            logger.debug(f"Deserialized column '{col}' back to frozenset")
            continue

        # Deserialize JSON strings back to Python objects
        df[col] = df[col].apply(lambda x: json.loads(x) if pd.notna(x) else x)
        logger.debug(f"Deserialized column '{col}' back to type: {original_type}")

    return df


def save_dataframe_to_parquet(
    df: pd.DataFrame,
    buffer: io.BytesIO,
    global_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save DataFrame to Parquet with perfect type preservation.

    Uses JSON serialization for complex types (lists, dicts, nested structures)
    and stores metadata in Parquet schema for deserialization.

    Args:
        df: DataFrame to save
        buffer: BytesIO buffer to write Parquet data to
        global_metadata: Optional global metadata dict to embed in Parquet file
    """
    # Serialize complex types
    df_serialized, type_map = serialize_complex_types(df)

    # Convert to PyArrow Table
    table = pa.Table.from_pandas(df_serialized)

    # Add custom metadata to schema
    existing_metadata = table.schema.metadata or {}
    if type_map:
        existing_metadata[b"euphonic_json_columns"] = json.dumps(type_map).encode(
            "utf-8"
        )
        logger.debug(f"Storing type map in Parquet metadata: {type_map}")

    if global_metadata:
        existing_metadata[b"euphonic_global_metadata"] = json.dumps(
            global_metadata
        ).encode("utf-8")
        logger.debug(f"Storing global metadata in Parquet metadata: {global_metadata}")

    new_schema = table.schema.with_metadata(existing_metadata)
    table = table.cast(new_schema)

    # Write to Parquet
    pq.write_table(table, buffer)


def load_dataframe_from_parquet(
    source: Union[io.BytesIO, str], row_limit: Optional[int] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load DataFrame from Parquet and restore original types from metadata.

    Automatically detects and deserializes JSON columns based on schema metadata.
    Backward compatible - works with Parquet files without type preservation metadata.

    Args:
        source: Either a BytesIO buffer or file path string containing Parquet data
        row_limit: Maximum number of rows to return. When None, returns all rows.
                   When 0, returns empty DataFrame. When > 0, returns first row_limit rows.
                   Default: None.

    Returns:
        Tuple of (DataFrame with restored Python types, global metadata dict)
    """
    # Handle file path vs buffer
    if isinstance(source, str):
        # File path - read into buffer
        with open(source, "rb") as f:
            buffer = io.BytesIO(f.read())
    elif isinstance(source, io.BytesIO):
        buffer = source
    else:
        raise TypeError(f"Expected BytesIO or str, got {type(source)}")

    # Read Parquet file
    parquet_file = pq.ParquetFile(buffer)

    # Check for custom metadata
    metadata = parquet_file.schema_arrow.metadata
    type_map = {}
    global_metadata = {}

    if metadata and b"euphonic_json_columns" in metadata:
        type_map = json.loads(metadata[b"euphonic_json_columns"].decode("utf-8"))
        logger.debug(f"Found type map in Parquet metadata: {type_map}")

    if metadata and b"euphonic_global_metadata" in metadata:
        global_metadata = json.loads(
            metadata[b"euphonic_global_metadata"].decode("utf-8")
        )
        logger.debug(f"Found global metadata in Parquet metadata: {global_metadata}")

    # Load DataFrame
    buffer.seek(0)  # Reset buffer position
    should_limit_rows = row_limit is not None

    batches = []
    rows_read = 0
    for batch in parquet_file.iter_batches():
        if should_limit_rows:
            assert row_limit is not None  # Type guard for mypy
            if rows_read + len(batch) > row_limit:
                batches.append(batch.slice(0, row_limit - rows_read))
                rows_read += row_limit - rows_read
                break
            else:
                batches.append(batch)
                rows_read += len(batch)
        else:
            batches.append(batch)
            rows_read += len(batch)

    if batches:
        table = pa.Table.from_batches(batches)
        df = table.to_pandas()
    else:
        # If no batches were read (e.g., empty file), create an empty DataFrame
        # from the schema to maintain column structure.
        df = parquet_file.schema_arrow.empty_table().to_pandas()

    # Deserialize JSON columns if metadata exists
    if type_map:
        df = deserialize_complex_types(df, type_map)

    return df, global_metadata
