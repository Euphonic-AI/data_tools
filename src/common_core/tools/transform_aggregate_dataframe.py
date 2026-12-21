"""Transform aggregate dataframe tool."""

# Standard Libraries
from functools import partial
from logging import Logger
from typing import Any, Callable, Dict, Optional, Union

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

# Constants
PRESERVE_TYPE_FUNCTIONS = {"concat", "first", "last", "list", "dict"}


# Module-level aggregation functions
def _create_concat_aggregator(separator: str) -> Callable:
    """Create concatenation aggregator with specified separator."""

    def concat_series(x: pd.Series) -> str:
        try:
            x = x.dropna().astype(str)
        except AttributeError:
            x = x.astype(str)
        return separator.join(x)

    return concat_series


def _get_first_value(x: pd.Series) -> Any:
    """Get first value in series."""
    return x.iloc[0] if len(x) > 0 else None


def _get_last_value(x: pd.Series) -> Any:
    """Get last value in series."""
    return x.iloc[-1] if len(x) > 0 else None


def _create_list_aggregator(unique: bool = False, dropna: bool = True) -> Callable:
    """Create list aggregator that collects values into a list.

    Args:
        unique: If True, remove duplicate values while preserving order
        dropna: If True, exclude NaN/None values from the list

    Returns:
        Function that converts a Series to a list
    """

    def list_series(x: pd.Series) -> list:
        if dropna:
            x = x.dropna()
        result = x.tolist()
        if unique:
            # Preserve order while removing duplicates
            seen = set()
            deduped = []
            for v in result:
                if v not in seen:
                    seen.add(v)
                    deduped.append(v)
            result = deduped
        return result

    return list_series


def _create_dict_aggregator_for_dataframe(
    df: pd.DataFrame, key_column: str, value_column: str
) -> Callable:
    """Create dict aggregator with closure over DataFrame for column access.

    Args:
        df: The DataFrame being aggregated (needed to access both columns)
        key_column: Name of column containing dictionary keys
        value_column: Name of column containing dictionary values

    Returns:
        Function that converts grouped rows to a dictionary
    """

    def dict_series(x: pd.Series) -> dict:
        # x is a series of values from the key_column
        # x.index contains the original DataFrame row indices
        indices = x.index
        keys = df.loc[indices, key_column].tolist()
        values = df.loc[indices, value_column].tolist()
        return dict(zip(keys, values))

    return dict_series


def _should_convert_to_float(agg_func: Union[str, list], preserve_funcs: set) -> bool:
    """Determine if column should be converted to float for aggregation."""
    if isinstance(agg_func, str):
        return agg_func not in preserve_funcs
    elif isinstance(agg_func, list):
        return not any(isinstance(f, str) and f in preserve_funcs for f in agg_func)
    return True


def _convert_column_to_float(df: pd.DataFrame, col: str, logger: Logger) -> None:
    """Attempt to convert column to float type in-place."""
    try:
        df[col] = df[col].astype(float)
    except ValueError:
        logger.warning(
            f"Column {col} could not be converted to float. Skipping conversion."
        )


def _prepare_dataframe_for_aggregation(
    df: pd.DataFrame, agg_config: Dict, logger: Logger
) -> pd.DataFrame:
    """Prepare DataFrame by converting columns to appropriate types for aggregation."""
    for col in df.columns:
        if col in agg_config:
            if _should_convert_to_float(agg_config[col], PRESERVE_TYPE_FUNCTIONS):
                _convert_column_to_float(df, col, logger)
    return df


def _prepare_aggregation_functions(
    agg_config: Dict,
    separator: str,
    df: pd.DataFrame,
    list_unique: bool = False,
    list_dropna: bool = True,
    dict_key_column: Optional[str] = None,
    dict_value_column: Optional[str] = None,
) -> tuple[Dict[str, Any], Dict[str, str]]:
    """Map aggregation function names to actual functions.

    Returns:
        Tuple of (aggregation_dict, column_rename_map) where column_rename_map
        maps internal column names to desired output column names for dict aggregation.
    """
    aggregation_function_map = {
        "concat": _create_concat_aggregator(separator),
        "first": _get_first_value,
        "last": _get_last_value,
        "list": _create_list_aggregator(unique=list_unique, dropna=list_dropna),
    }

    aggregation = {}
    column_rename_map = {}

    for key, value in agg_config.items():
        if isinstance(value, str) and value == "dict":
            # Special handling for dict aggregation
            # Apply the aggregation to the key_column, then rename to the desired output name
            if dict_key_column is None or dict_value_column is None:
                raise ValueError(
                    f"Dict aggregation for column '{key}' requires both "
                    "dataframe_dict_key_column_name and dataframe_dict_value_column_name parameters"
                )
            dict_agg_func = _create_dict_aggregator_for_dataframe(
                df, dict_key_column, dict_value_column
            )
            aggregation[dict_key_column] = dict_agg_func
            column_rename_map[dict_key_column] = key
        elif isinstance(value, str) and value in aggregation_function_map:
            aggregation[key] = aggregation_function_map[value]  # type: ignore[assignment]
        elif isinstance(value, list):
            aggregation[key] = [  # type: ignore[assignment]
                aggregation_function_map.get(v, v) if isinstance(v, str) else v
                for v in value
            ]
        else:
            # Pass through other aggregation functions (sum, mean, etc.)
            aggregation[key] = value

    return aggregation, column_rename_map


def _aggregate_grouped_data(
    df: pd.DataFrame,
    groupby_cols: list,
    aggregation: Dict,
    column_rename_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Perform aggregation with grouping."""
    result_df = df.groupby(groupby_cols).agg(aggregation)

    if isinstance(result_df.columns.values[0], tuple):
        result_df.columns = ["_".join(col).strip() for col in result_df.columns.values]

    result_df = result_df.reset_index()

    # Apply column renaming for dict aggregation
    if column_rename_map:
        result_df = result_df.rename(columns=column_rename_map)

    return result_df


def _aggregate_ungrouped_data(
    df: pd.DataFrame,
    aggregation: Dict,
    logger: Logger,
    column_rename_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Perform aggregation without grouping."""
    df_clean = df.reset_index(drop=True)
    agg_result = df_clean.agg(aggregation)

    if isinstance(agg_result, pd.Series):
        result_df = agg_result.to_frame().T
    elif agg_result.empty:
        raise ValueError(
            "Aggregation produced an empty DataFrame. "
            "Ensure input data is not empty and aggregation functions are valid."
        )
    else:
        logger.warning(
            f"Unexpected DataFrame result from aggregation with shape {agg_result.shape}, "
            "taking first row only"
        )
        try:
            result_df = agg_result.iloc[[0]].reset_index(drop=True)
        except IndexError as e:
            raise ValueError(
                f"Failed to extract first row from aggregation result with shape {agg_result.shape}. "
                "This may indicate an issue with the aggregation functions or input data."
            ) from e

    # Apply column renaming for dict aggregation
    if column_rename_map:
        result_df = result_df.rename(columns=column_rename_map)

    return result_df


@define_tool(
    required_input_sources=["input"],
    required_parameters=[
        "dataframe_aggregation_functions_dict",
    ],
    optional_parameters=[
        "dataframe_groupby_column_names_list",
        "dataframe_separator",
        "dataframe_list_unique_bool",
        "dataframe_list_dropna_bool",
        "dataframe_dict_key_column_name",
        "dataframe_dict_value_column_name",
    ],
    category="transform",
    display_name="Aggregate Dataframe",
    parameter_types={
        "dataframe_aggregation_functions_dict": "dict",
        "dataframe_groupby_column_names_list": "list",
        "dataframe_separator": "str",
        "dataframe_list_unique_bool": "bool",
        "dataframe_list_dropna_bool": "bool",
        "dataframe_dict_key_column_name": "str",
        "dataframe_dict_value_column_name": "str",
    },
)
def transform_aggregate_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_aggregate_dataframe"),
) -> ServiceMessage:
    r"""
    Aggregate data in a DataFrame based on specified grouping and aggregation functions.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then groups the DataFrame by the columns listed in the 'groupby' key of the `config.parameters` dictionary.
    Finally, it applies the aggregation functions defined in the 'aggregation' key of the `config.parameters`
    dictionary to the grouped DataFrame.

    ### Required Input Sources:
    - input: DataFrame to aggregate

    ### Required Parameters:
    - dataframe_aggregation_functions_dict: Dictionary of columns to aggregate and the aggregation function.
        The format is {column_name: aggregation_function}.
        Valid aggregation functions are: 'sum', 'mean', 'median', 'min', 'max', 'count', 'nunique', 'concat', 'first', 'last', 'list', 'dict'.
        - sum: Calculates the sum of the values in the column.
        - mean: Calculates the mean of the values in the column.
        - median: Calculates the median of the values in the column.
        - min: Calculates the minimum value in the column.
        - max: Calculates the maximum value in the column.
        - count: Counts the number of non-null values in the column.
        - nunique: Counts the number of unique values in the column.
        - concat: Concatenates the values in the column using the separator specified in the 'separator' key of the
        - first: Returns the first value in the column.
        - last: Returns the last value in the column.
        - list: Collects values into a Python list. See dataframe_list_unique_bool and dataframe_list_dropna_bool for options.
        - dict: Creates a dictionary from key/value column pairs. Requires dataframe_dict_key_column_name and dataframe_dict_value_column_name.

    ### Optional Parameters:
    - dataframe_groupby_column_names_list: List of columns to group by. Defaults to an empty list, which means no grouping is applied.
    - dataframe_separator: String to use as a separator when using the 'concat' aggregation function. Defaults to ' '.
    - dataframe_list_unique_bool: When using 'list' aggregation, if True, removes duplicate values while preserving order. Defaults to False.
    - dataframe_list_dropna_bool: When using 'list' aggregation, if True, excludes NaN/None values. Defaults to True.
    - dataframe_dict_key_column_name: When using 'dict' aggregation, specifies the column containing dictionary keys. Required for 'dict' aggregation.
    - dataframe_dict_value_column_name: When using 'dict' aggregation, specifies the column containing dictionary values. Required for 'dict' aggregation.

    ### Returns:
        ServiceMessage: A new message containing the aggregated DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Examples:
    ### Example 1:
    #### Input Data:
    ##### select-contact-info.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|
    #### Node Configuration:
    ```json
          [
            {
              "name": "count-unique-contacts",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"input\": \"select-contact-info.output\"},\n\"parameters\": {\n\"dataframe_groupby_column_names_list\": [], \"dataframe_aggregation_functions_dict\": {\"email\": \"nunique\"}\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_aggregate_dataframe"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "select-contact-info"
              ]
            }
          ]
    ```

    #### Results:
    ##### output
    |email|
    |---|
    |1|

    ### Example 2:
    #### Input Data:
    ##### select-contact-info.output    |zipcode|city|state|income|customer_id|
    |---|---|---|---|---|
    |10001|New York|NY|50000|1|
    |10002|New York|NY|60000|2|
    |10003|New York|NY|70000|3|
    |20001|Washington|DC|80000|4|

    #### Node Configuration:
    ```json
          [
            {
              "name": "aggregate-income-by-city",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"input\": \"select-contact-info.output\"},\n\"parameters\": {\n\"dataframe_groupby_column_names_list\": [\"city\"], \"dataframe_aggregation_functions_dict\": {\"income\": [\"sum\", \"min\", \"max\"]}\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_aggregate_dataframe"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "select-contact-info"
              ]
            }
          ]
    ```
    #### Results:
    ##### output
    |city|income_sum|income_min|income_max|
    |---|---|---|---|
    |New York|180000|50000|70000|
    |Washington|80000|80000|80000|
    """  # noqa: E501
    input_df = msg.data[config.input_sources["input"]].dataframe
    separator = config.parameters.get("dataframe_separator", " ")
    agg_config = config.parameters["dataframe_aggregation_functions_dict"]
    groupby_cols = config.parameters.get("dataframe_groupby_column_names_list", [])

    # Extract list aggregation parameters
    list_unique = config.parameters.get("dataframe_list_unique_bool", False)
    list_dropna = config.parameters.get("dataframe_list_dropna_bool", True)

    # Extract dict aggregation parameters
    dict_key_column = config.parameters.get("dataframe_dict_key_column_name")
    dict_value_column = config.parameters.get("dataframe_dict_value_column_name")

    prepared_df = _prepare_dataframe_for_aggregation(input_df, agg_config, logger)
    aggregation_funcs, column_rename_map = _prepare_aggregation_functions(
        agg_config,
        separator,
        prepared_df,
        list_unique,
        list_dropna,
        dict_key_column,
        dict_value_column,
    )

    result_df = (
        _aggregate_grouped_data(
            prepared_df, groupby_cols, aggregation_funcs, column_rename_map
        )
        if groupby_cols
        else _aggregate_ungrouped_data(
            prepared_df, aggregation_funcs, logger, column_rename_map
        )
    )

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=result_df)},
    )
