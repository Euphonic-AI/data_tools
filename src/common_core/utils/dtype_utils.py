"""Utilities for data type conversion and handling.

This module provides utilities for converting data types in pandas DataFrames,
with special handling for nullable types and null string representations.
"""

import ast
from logging import Logger
from typing import Union

import pandas as pd

# String representations that should be treated as null/NA values
NULL_REPRESENTATIONS = {"None", "null", "NULL", "nan", "NaN", "NAN", ""}


def convert_column_dtype(
    column_values: list,
    dtype_spec: str,
    column_name: str,
    ignore_errors: bool = False,
    logger: Union[Logger, None] = None,
) -> pd.Series:
    """
    Convert a list of values to specified dtype.

    This function handles conversion of column values to various pandas dtypes,
    with special handling for:
    - Nullable types (Int64, Float64, string, boolean)
    - String representations of null values ('None', 'null', 'nan', etc.)
    - Complex types (list, dict) converted using ast.literal_eval

    Supports:
    - Python types: int, float, str, bool, list, dict
    - Pandas nullable types: Int64, Float64, string, boolean
    - Pandas standard types: int64, float64

    Args:
        column_values: List of values to convert
        dtype_spec: String specifying the target dtype
        column_name: Name of the column (for error messages)
        ignore_errors: If True, log warning and return original on error
        logger: Logger instance for warnings/errors

    Returns:
        pandas Series with converted values

    Raises:
        TypeError: If conversion fails and ignore_errors is False

    Example:
        >>> values = ['1', '2', 'None', '4']
        >>> result = convert_column_dtype(values, 'Int64', 'my_column')
        >>> print(result.to_list())
        [1, 2, <NA>, 4]
    """
    type_mapping = {
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "Int64": "Int64",
        "Float64": "Float64",
        "string": "string",
        "boolean": "boolean",
        "int64": "int64",
        "float64": "float64",
    }

    if dtype_spec in ("list", "dict"):
        return _convert_to_collection_type(
            column_values, dtype_spec, column_name, ignore_errors, logger
        )

    # Get the target dtype
    if dtype_spec not in type_mapping:
        error_msg = (
            f"Column '{column_name}': Unsupported dtype '{dtype_spec}'. "
            f"Supported types: {', '.join(type_mapping.keys())}, list, dict"
        )
        if ignore_errors:
            if logger:
                logger.warning(error_msg + ". Using original values.")
            return pd.Series(column_values)
        else:
            raise TypeError(error_msg)

    target_dtype = type_mapping[dtype_spec]

    try:
        # Create series and clean null-like string values
        series = pd.Series(column_values)

        # For nullable types (Int64, Float64, boolean, string), replace common null representations
        # This handles cases where data sources (APIs, databases) return string 'None' instead of actual nulls
        nullable_types = {
            "Int8",
            "Int16",
            "Int32",
            "Int64",
            "UInt8",
            "UInt16",
            "UInt32",
            "UInt64",
            "Float32",
            "Float64",
            "boolean",
            "string",
        }
        if dtype_spec in nullable_types:
            # TODO: Fix this more elegantly in the future
            # This will likely cause us problems sooner or later
            # Replace string representations of null with pd.NA
            series = series.replace(NULL_REPRESENTATIONS, pd.NA)

        converted_series = series.astype(target_dtype)
        if logger:
            logger.debug(
                f"Column '{column_name}': Successfully converted to dtype '{dtype_spec}'"
            )
        return converted_series
    except (ValueError, TypeError) as e:
        error_msg = (
            f"Column '{column_name}': Failed to convert to dtype '{dtype_spec}': {e}"
        )
        if ignore_errors:
            if logger:
                logger.warning(error_msg + ". Using original values.")
            return pd.Series(column_values)
        else:
            if logger:
                logger.error(error_msg)
            raise TypeError(error_msg) from e


def _convert_to_collection_type(
    column_values: list,
    dtype_spec: str,
    column_name: str,
    ignore_errors: bool,
    logger: Union[Logger, None],
) -> pd.Series:
    """Convert string representations to list or dict using ast.literal_eval."""
    if logger:
        logger.info(
            f"Column '{column_name}': dtype '{dtype_spec}' specified. "
            "Converting string representations using ast.literal_eval."
        )

    converted_values = []
    for idx, value in enumerate(column_values):
        converted_value = _convert_single_value(
            value, idx, dtype_spec, column_name, ignore_errors, logger
        )
        converted_values.append(converted_value)

    return pd.Series(converted_values)


def _convert_single_value(
    value,
    idx: int,
    dtype_spec: str,
    column_name: str,
    ignore_errors: bool,
    logger: Union[Logger, None],
):
    """Convert a single value to the target collection type."""
    if _is_null_representation(value):
        return pd.NA

    if _already_correct_type(value, dtype_spec):
        return value

    if isinstance(value, str):
        return _parse_string_literal(
            value, idx, dtype_spec, column_name, ignore_errors, logger
        )

    return _handle_non_convertible_value(
        value, idx, dtype_spec, column_name, ignore_errors, logger
    )


def _is_null_representation(value):
    """Check if value is a string representation of null."""
    return isinstance(value, str) and value in NULL_REPRESENTATIONS


def _already_correct_type(value, dtype_spec: str) -> bool:
    """Check if value is already the correct type."""
    if dtype_spec == "dict" and isinstance(value, dict):
        return True
    if dtype_spec == "list" and isinstance(value, list):
        return True
    return False


def _parse_string_literal(
    value: str,
    idx: int,
    dtype_spec: str,
    column_name: str,
    ignore_errors: bool,
    logger: Union[Logger, None],
):
    """Parse a string literal to dict or list using ast.literal_eval."""
    try:
        parsed_value = ast.literal_eval(value)
        return _validate_parsed_type(
            parsed_value, value, idx, dtype_spec, column_name, ignore_errors, logger
        )
    except (ValueError, SyntaxError) as e:
        return _handle_parse_error(
            e, value, idx, dtype_spec, column_name, ignore_errors, logger
        )


def _validate_parsed_type(
    parsed_value,
    original_value: str,
    idx: int,
    dtype_spec: str,
    column_name: str,
    ignore_errors: bool,
    logger: Union[Logger, None],
):
    """Validate that parsed value matches expected type."""
    if dtype_spec == "dict" and isinstance(parsed_value, dict):
        return parsed_value
    if dtype_spec == "list" and isinstance(parsed_value, list):
        return parsed_value

    error_msg = f"Parsed value is {type(parsed_value).__name__}, expected {dtype_spec}"
    return _handle_conversion_error(
        error_msg, original_value, idx, column_name, ignore_errors, logger
    )


def _handle_parse_error(
    error: Exception,
    value: str,
    idx: int,
    dtype_spec: str,
    column_name: str,
    ignore_errors: bool,
    logger: Union[Logger, None],
):
    """Handle parsing errors from ast.literal_eval."""
    error_msg = f"Failed to parse string to {dtype_spec}: {error}"
    if ignore_errors:
        if logger:
            logger.warning(
                f"Column '{column_name}' row {idx}: {error_msg}. Using original value."
            )
        return value

    full_error_msg = f"Column '{column_name}' row {idx}: Failed to convert to dtype '{dtype_spec}': {error}"
    if logger:
        logger.error(full_error_msg)
    raise TypeError(full_error_msg) from error


def _handle_non_convertible_value(
    value,
    idx: int,
    dtype_spec: str,
    column_name: str,
    ignore_errors: bool,
    logger: Union[Logger, None],
):
    """Handle values that cannot be converted to target type."""
    error_msg = f"Cannot convert {type(value).__name__} to {dtype_spec}"
    return _handle_conversion_error(
        error_msg, value, idx, column_name, ignore_errors, logger
    )


def _handle_conversion_error(
    error_msg: str,
    value,
    idx: int,
    column_name: str,
    ignore_errors: bool,
    logger: Union[Logger, None],
):
    """Handle a conversion error based on ignore_errors setting."""
    if ignore_errors:
        if logger:
            logger.warning(
                f"Column '{column_name}' row {idx}: {error_msg}. Using original value."
            )
        return value

    full_error_msg = f"Column '{column_name}' row {idx}: {error_msg}"
    if logger:
        logger.error(full_error_msg)
    raise TypeError(full_error_msg)
