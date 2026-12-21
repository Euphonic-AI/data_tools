"""This module contains the transform_pivot_dataframe tool."""

# Standard Libraries
from logging import Logger
from typing import List, Tuple

# Third Party Libraries
import pandas as pd

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger

# Constants for data keys and defaults
_INPUT_KEY = "input"
_OUTPUT_KEY = "output"
_DEFAULT_AGG_FUNCTION = "mean"
_DEFAULT_MARGINS_NAME = "All"

# Parameter name constants
_PARAM_INDEX_COLUMNS = "dataframe_index_column_names_list"
_PARAM_PIVOT_COLUMNS = "dataframe_columns_column_names_list"
_PARAM_VALUE_COLUMNS = "dataframe_values_column_names_list"
_PARAM_AGG_FUNCTION = "dataframe_aggfunc_dict"
_PARAM_FILL_VALUE = "dataframe_fill_value"
_PARAM_MARGINS = "dataframe_margins_bool"
_PARAM_DROPNA = "dataframe_dropna_bool"
_PARAM_MARGINS_NAME = "dataframe_margins_name_str"
_PARAM_FLATTEN_COLUMNS = "dataframe_flatten_columns_bool"
_PARAM_RESET_INDEX = "dataframe_reset_index_bool"


def _extract_input_dataframe(
    msg: ServiceMessage, config: ServiceConfig
) -> pd.DataFrame:
    """Extract and copy the source DataFrame from the message."""
    return msg.data[config.input_sources[_INPUT_KEY]].dataframe.copy(deep=True)


def _extract_pivot_parameters(config: ServiceConfig) -> dict:
    """Extract and organize pivot parameters for pd.pivot_table."""
    return {
        "values": config.parameters[_PARAM_VALUE_COLUMNS],
        "index": config.parameters[_PARAM_INDEX_COLUMNS],
        "columns": config.parameters[_PARAM_PIVOT_COLUMNS],
        "aggfunc": config.parameters.get(_PARAM_AGG_FUNCTION, _DEFAULT_AGG_FUNCTION),
        "fill_value": config.parameters.get(_PARAM_FILL_VALUE),
        "margins": config.parameters.get(_PARAM_MARGINS, False),
        "dropna": config.parameters.get(_PARAM_DROPNA, True),
        "margins_name": config.parameters.get(
            _PARAM_MARGINS_NAME, _DEFAULT_MARGINS_NAME
        ),
    }


def _extract_formatting_options(config: ServiceConfig) -> Tuple[bool, bool]:
    """Extract post-pivot formatting options."""
    flatten_columns = config.parameters.get(_PARAM_FLATTEN_COLUMNS, True)
    reset_index = config.parameters.get(_PARAM_RESET_INDEX, True)
    return flatten_columns, reset_index


def _log_pivot_error(
    error: Exception,
    index_columns: list,
    pivot_columns: list,
    value_columns: list,
    logger: Logger,
) -> None:
    """Log detailed information about pivot operation failure."""
    logger.error(
        f"Error during pivot_table operation: {error}. "
        f"Index: {index_columns}, Columns: {pivot_columns}, Values: {value_columns}"
    )


def _execute_pivot_operation(
    dataframe: pd.DataFrame, pivot_params: dict, logger: Logger
) -> pd.DataFrame:
    """Execute pandas pivot_table with error handling."""
    try:
        return pd.pivot_table(dataframe, **pivot_params)
    except (ValueError, KeyError, TypeError) as error:
        _log_pivot_error(
            error,
            pivot_params["index"],
            pivot_params["columns"],
            pivot_params["values"],
            logger,
        )
        raise


def _collapse_column_levels(columns: pd.MultiIndex) -> List[str]:
    """Join MultiIndex column levels with underscores."""
    return ["_".join(map(str, col)).strip() for col in columns.values]


def _flatten_multiindex_columns(
    dataframe: pd.DataFrame, logger: Logger
) -> pd.DataFrame:
    """Flatten MultiIndex columns into single-level string columns."""
    if not isinstance(dataframe.columns, pd.MultiIndex):
        return dataframe

    logger.info("Flattening MultiIndex columns.")
    dataframe.columns = _collapse_column_levels(dataframe.columns)
    return dataframe


def _reset_dataframe_index(dataframe: pd.DataFrame, logger: Logger) -> pd.DataFrame:
    """Reset DataFrame index to default integer index."""
    logger.info("Resetting index.")
    return dataframe.reset_index()


def _apply_post_pivot_formatting(
    pivoted_df: pd.DataFrame, flatten_columns: bool, reset_index: bool, logger: Logger
) -> pd.DataFrame:
    """Apply optional post-pivot formatting operations."""
    if flatten_columns:
        pivoted_df = _flatten_multiindex_columns(pivoted_df, logger)

    if reset_index:
        pivoted_df = _reset_dataframe_index(pivoted_df, logger)

    return pivoted_df


def _create_output_message(dataframe: pd.DataFrame, metadata: dict) -> ServiceMessage:
    """Create ServiceMessage with pivoted DataFrame as output."""
    return ServiceMessage(
        metadata=metadata,
        data={_OUTPUT_KEY: ServiceData(uri="about:blank", dataframe=dataframe)},
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=[
        "dataframe_index_column_names_list",
        "dataframe_columns_column_names_list",
        "dataframe_values_column_names_list",
    ],
    optional_parameters=[
        "dataframe_aggfunc_dict",
        "dataframe_fill_value",
        "dataframe_margins_bool",
        "dataframe_dropna_bool",
        "dataframe_margins_name_str",
        "dataframe_flatten_columns_bool",
        "dataframe_reset_index_bool",
    ],
    category="transform",
    display_name="Pivot Dataframe",
    parameter_types={
        "dataframe_index_column_names_list": "list",
        "dataframe_columns_column_names_list": "list",
        "dataframe_values_column_names_list": "list",
        "dataframe_aggfunc_dict": "dict",
        "dataframe_fill_value": "str",
        "dataframe_margins_bool": "bool",
        "dataframe_dropna_bool": "bool",
        "dataframe_margins_name_str": "str",
        "dataframe_flatten_columns_bool": "bool",
        "dataframe_reset_index_bool": "bool",
    },
)
def transform_pivot_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_pivot_dataframe"),
) -> ServiceMessage:
    r"""
    Pivot a DataFrame from long to wide format using specified index, columns, and values.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the
    `config.input_sources` dictionary. It reshapes the DataFrame using `pandas.pivot_table`,
    transforming unique values from specified 'index' column(s) into the new DataFrame's index,
    unique values from specified 'columns' column(s) into the new DataFrame's columns, and
    populating the cells with values from specified 'values' column(s).

    It uses `pandas.pivot_table`, which can handle duplicate entries for index/column
    combinations by applying an aggregation function.

    ### Required Input Sources:
    - input: DataFrame in a long format to be pivoted.

    ### Required Parameters:
    - dataframe_index_column_names_list: List of column names whose unique values will form the new DataFrame's index.
    - dataframe_columns_column_names_list: List of column names whose unique values will form the new DataFrame's columns.
    - dataframe_values_column_names_list: List of column names whose values will populate the new DataFrame's cells.

    ### Optional Parameters:
    - dataframe_aggfunc_dict: Aggregation function(s) to apply to the values in the pivoted table.
        - Can be a dictionary mapping value column names to aggregation functions (e.g., {'sales': 'sum', 'quantity': 'mean'}).
    - dataframe_fill_value: Value to replace missing values (NaN) in the pivoted table. Defaults to None (no replacement).
    - dataframe_margins_bool: If True, add all row / column subtotals and grand totals. Defaults to False.
    - dataframe_dropna_bool: If True, do not include columns whose entries are all NaN. Defaults to True.
    - dataframe_margins_name_str: Name of the row / column that will contain the totals when `dataframe_margins_bool` is True.
      Defaults to 'All'.
    - dataframe_flatten_columns_bool: If True and the pivot results in MultiIndex columns (e.g., multiple value columns),
      flatten the columns into a single level index (e.g., 'value_col_level0_col_level1'). Defaults to True.
    - dataframe_reset_index_bool: If True, reset the index of the pivoted table so that the index columns become regular columns.
       Defaults to True.


    ### Returns:
        ServiceMessage: A new message containing the pivoted DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### sales_data.output    | date       | region | product | sales | quantity |
    |------------|--------|---------|-------|----------|
    | 2023-01-15 | North  | Laptop  | 1200  | 1        |
    | 2023-01-15 | South  | Tablet  | 450   | 2        |
    | 2023-02-10 | North  | Tablet  | 400   | 1        |
    | 2023-02-10 | North  | Laptop  | 1350  | 1        |
    | 2023-01-15 | South  | Laptop  | 1100  | 1        |

    ### Node Configuration:
    ```json
        [
          {
            "name": "pivot-sales-by-region",
            "templateRef": {
              "name": "eai-tools",
              "template": "eai-tools"
            },
            "arguments": {
              "parameters": [
                {
                  "name": "config",
                  "value": "{\n  \"input_sources\": {\"input\": \"sales_data.output\"},\n  \"parameters\": {\n    \"dataframe_index_column_names_list\": [\"date\"],\n    \"dataframe_columns_column_names_list\": [\"region\"],\n    \"dataframe_values_column_names_list\": [\"sales\"],\n    \"dataframe_aggfunc_dict\": {\"sales\":\"sum\"},\n    \"dataframe_reset_index_bool\": true,\n    \"dataframe_fill_value\": 0\n  }\n}\n"
                },
                {
                  "name": "metadata",
                  "value": "{{workflow.parameters.metadata}}"
                },
                {
                  "name": "node_type",
                  "value": "transform_pivot_dataframe"
                },
                {
                  "name": "dependencies",
                  "value": "[\"sales_data\"]"
                }
              ]
            },
            "dependencies": [
              "sales_data"
            ]
          }
        ]
    ```

    ### Results:
    #### output
    | date       | sales_North | sales_South |
    |------------|-------|-------|
    | 2023-01-15 | 1200  | 1550  |
    | 2023-02-10 | 1750  | 0     |
    """  # noqa: E501
    input_dataframe = _extract_input_dataframe(msg, config)
    pivot_params = _extract_pivot_parameters(config)
    flatten_columns, reset_index = _extract_formatting_options(config)

    pivoted = _execute_pivot_operation(input_dataframe, pivot_params, logger)
    formatted = _apply_post_pivot_formatting(
        pivoted, flatten_columns, reset_index, logger
    )

    return _create_output_message(formatted, msg.metadata)
