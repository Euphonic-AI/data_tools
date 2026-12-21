"""This module contains functions that are used to manipulate data in the common_core module."""

# Standard Libraries
from functools import partial
from typing import Callable, Any, TypedDict, Union
from enum import Enum
import ast

from logging import Logger

# Third Party Libraries
import pandas as pd
import polars as pl

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.interfaces.object_store.local_object_store import LocalObjectStore
from common_core.tools.tool_decorator import define_tool
from common_core.tools.transform_rename_columns import transform_rename_columns
from common_core.tools.transform_explode_dataframe import transform_explode_dataframe
from common_core.utils.logger_utils import get_logger
from common_core.utils.parquet_serialization import (
    serialize_complex_types,
    deserialize_complex_types,
)
from collections import Counter
import common_core.global_config as global_config


@define_tool(
    required_input_sources=[],
    optional_input_sources=[],
    category="join",
    display_name="Zip Dataframes",
)
def join_zip_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("join_zip_dataframes"),
) -> ServiceMessage:
    r"""
    Combine multiple DataFrames into a single DataFrame.

    ## Function Description
    This function combines multiple DataFrames horizontally (column-wise concatenation).

    Column naming behavior:
    - Columns that appear in only one DataFrame keep their original names
    - Columns that appear in multiple DataFrames are prefixed with their source name (e.g., customer.customer_id, orders.customer_id)

    ### Input Sources:
    DataFrames to combine are specified in the `config.input_sources` dictionary.

    ### Returns:
        ServiceMessage: A new message containing the combined DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### customers.output    |customer_id|customer_name|
    |---|---|
    |1|John Doe|
    |2|Jane Smith|

    #### orders.output    |order_id|customer_id|product|
    |---|---|---|
    |1|1|Laptop|
    |2|2|Phone|

    ### Node Configuration:
    ```json
        [
            {
              "name": "zip-dataframes",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"customers\": \"customers.output\", \"orders\": \"orders.output\"}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "join_zip_dataframes"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"customers\", \"orders\"]"
                  }
                ]
              },
              "dependencies": [
                "customers",
                "orders"
              ]
            }
          ]
    ```
    ### Results:
    #### output (with input_sources specified)
    |customers.customer_id|customer_name|order_id|orders.customer_id|product|
    |---|---|---|---|---|
    |1|John Doe|1|1|Laptop|
    |2|Jane Smith|2|2|Phone|

    Note: Column 'customer_id' appears in both DataFrames, so it is prefixed with the source name (customers.customer_id, orders.customer_id).

    """  # noqa: E501
    # Collect all dataframes from the provided input_sources
    # The decorator handles auto-mapping when input_sources is empty
    dataframes = []

    for _, mapping in config.input_sources.items():
        if mapping not in msg.data:
            logger.error(f"Input source '{mapping}' not found in message data")
            raise ValueError(f"Input source '{mapping}' not found in message data")

    all_col_names = [
        col
        for mapping in config.input_sources.values()
        for col in msg.data[mapping].dataframe.columns
    ]
    col_counts = Counter(all_col_names)
    duplicate_cols = [col for col, cnt in col_counts.items() if cnt > 1]
    logger.debug(f"Columns occurring more than once: {duplicate_cols}")

    for source, mapping in config.input_sources.items():
        temp_df = msg.data[mapping].dataframe
        new_columns = [
            col if col not in duplicate_cols else f"{source}.{col}"
            for col in temp_df.columns
        ]
        temp_df.columns = new_columns
        temp_df = temp_df.reset_index(drop=True)
        dataframes.append(temp_df)

    if not dataframes:
        raise ValueError("No dataframes to concatenate")
    result_df = pd.concat(dataframes, axis=1)
    logger.info(
        f"Successfully zipped {len(dataframes)} dataframes with columns: {result_df.columns.tolist()}"
    )
    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=result_df)},
    )


@define_tool(
    required_input_sources=[],
    required_parameters=[],
    category="join",
    display_name="Union Dataframes",
)
def join_union_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("join_union_dataframes"),
) -> ServiceMessage:
    r"""
    Concatenates multiple DataFrames into a single DataFrame.

    ## Function Description
    This function takes one or more DataFrames from the input sources specified in the `config.input_sources`
    dictionary.
    It then concatenates these DataFrames vertically, appending the rows of each subsequent DataFrame to the end of the
    previous one.

    ### Required Input Sources:
    - Any number of input sources containing DataFrames to be concatenated.

    ### Returns:
        ServiceMessage: A new message containing the concatenated DataFrame in the 'output' key of the `data`
        dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### input1.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|
    |emily.williams@org047.example.com|Emily|Williams|Data Scientist|

    #### input2.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |john.brown@org047.example.com|John|Brown|Project Manager|

    ### Node Configuration:
    ```json
        [
            {
              "name": "union-contacts",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input1\": \"input1.output\", \"input2\": \"input2.output\"}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "join_union_dataframes"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"input1\", \"input2\"]"
                  }
                ]
              },
              "dependencies": [
                "input1",
                "input2"
              ]
            }
          ]
    ```

    ### Results:
    #### output
    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|
    |emily.williams@org047.example.com|Emily|Williams|Data Scientist|
    |john.brown@org047.example.com|John|Brown|Project Manager|
    """  # noqa: E501
    # for each of the input sources, relabel the columns to avoid conflicts, then concatenate
    output_df = pd.DataFrame()

    for source in config.input_sources:
        output_df = pd.concat(
            [output_df, msg.data[config.input_sources[source]].dataframe]
        )

    output_df.reset_index(drop=True, inplace=True)

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=[],
    required_parameters=[],
    category="join",
    display_name="Union All Dataframes",
)
def join_union_all_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("join_union_all_dataframes"),
) -> ServiceMessage:
    r"""
    Concatenates multiple DataFrames into a single DataFrame (including duplicates).

    ## Function Description
    This function takes one or more DataFrames from the input sources specified in the `config.input_sources`
    dictionary and concatenates them vertically (union all operation).
    Unlike join_union_dataframes, this function does NOT remove duplicate rows.
    All DataFrames must have the same columns for this operation to work correctly.

    ### Required Input Sources:
    - Any number of input sources containing DataFrames to be concatenated.

    ### Returns:
        ServiceMessage: A new message containing the concatenated DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### input1.output    |email|firstname|lastname|
    |---|---|---|
    |alice@example.com|Alice|Smith|
    |bob@example.com|Bob|Jones|

    #### input2.output    |email|firstname|lastname|
    |---|---|---|
    |bob@example.com|Bob|Jones|
    |charlie@example.com|Charlie|Brown|

    ### Node Configuration:
    ```json
        [
            {
              "name": "union-all-contacts",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input1\": \"input1.output\", \"input2\": \"input2.output\"}\n}\n"
                  },
                  {
                    "name": "node_type",
                    "value": "join_union_all_dataframes"
                  }
                ]
              }
            }
          ]
    ```

    ### Results:
    #### output
    |email|firstname|lastname|
    |---|---|---|
    |alice@example.com|Alice|Smith|
    |bob@example.com|Bob|Jones|
    |bob@example.com|Bob|Jones|
    |charlie@example.com|Charlie|Brown|
    """  # noqa: E501
    output_df = pd.DataFrame()

    for source in config.input_sources:
        output_df = pd.concat(
            [output_df, msg.data[config.input_sources[source]].dataframe],
            ignore_index=True,
        )

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[],
    category="set_operations",
    display_name="Intersect Dataframes",
)
def intersect_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("intersect_dataframes"),
) -> ServiceMessage:
    r"""
    Find the intersection of two DataFrames (rows that appear in both).

    ## Function Description
    This function takes two DataFrames from the input sources and returns only the rows that appear in both DataFrames.
    The comparison is done on all columns, and the result contains unique rows (duplicates are removed).
    This is equivalent to a SQL INTERSECT operation.

    ### Required Input Sources:
    - left: First DataFrame for intersection.
    - right: Second DataFrame for intersection.

    ### Returns:
        ServiceMessage: A new message containing the intersection DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### left
    |id|name|department|
    |---|---|---|
    |1|Alice|Sales|
    |2|Bob|Marketing|
    |3|Charlie|Sales|

    #### right
    |id|name|department|
    |---|---|---|
    |2|Bob|Marketing|
    |3|Charlie|Sales|
    |4|David|IT|

    ### Node Configuration:
    ```json
        [
            {
              "name": "intersect-employees",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"left\": \"left\", \"right\": \"right\"}\n}\n"
                  },
                  {
                    "name": "node_type",
                    "value": "intersect_dataframes"
                  }
                ]
              }
            }
          ]
    ```

    ### Results:
    #### output
    |id|name|department|
    |---|---|---|
    |2|Bob|Marketing|
    |3|Charlie|Sales|
    """  # noqa: E501
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Find intersection using merge on all columns
    output_df = pd.merge(left_df, right_df, how="inner").drop_duplicates()

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[],
    category="set_operations",
    display_name="Except Dataframes",
)
def except_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("except_dataframes"),
) -> ServiceMessage:
    r"""
    Find rows in the left DataFrame that are not in the right DataFrame.

    ## Function Description
    This function takes two DataFrames and returns only the rows from the left DataFrame that do not appear
    in the right DataFrame. The comparison is done on all columns.
    This is equivalent to a SQL EXCEPT (or MINUS) operation.

    ### Required Input Sources:
    - left: DataFrame to subtract from.
    - right: DataFrame containing rows to exclude.

    ### Returns:
        ServiceMessage: A new message containing the difference DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### left
    |id|name|department|
    |---|---|---|
    |1|Alice|Sales|
    |2|Bob|Marketing|
    |3|Charlie|Sales|
    |4|David|IT|

    #### right
    |id|name|department|
    |---|---|---|
    |2|Bob|Marketing|
    |3|Charlie|Sales|

    ### Node Configuration:
    ```json
        [
            {
              "name": "except-employees",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"left\": \"left\", \"right\": \"right\"}\n}\n"
                  },
                  {
                    "name": "node_type",
                    "value": "except_dataframes"
                  }
                ]
              }
            }
          ]
    ```

    ### Results:
    #### output
    |id|name|department|
    |---|---|---|
    |1|Alice|Sales|
    |4|David|IT|
    """  # noqa: E501
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Find rows in left that are not in right using merge with indicator
    merged = pd.merge(
        left_df,
        right_df,
        how="left",
        indicator=True,
    )
    output_df = merged[merged["_merge"] == "left_only"].drop(columns=["_merge"])
    output_df = output_df.drop_duplicates()

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


# Helper function for shared DataFrame join implementation
def _perform_dataframe_join(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    how,  # Type is join strategy - 'inner', 'left', 'right', 'outer', 'cross'
    left_on,
    right_on,
    suffixes: list = ["_left", "_right"],
) -> pd.DataFrame:
    """
    Shared implementation for DataFrame join operations using polars.

    Args:
        left_df: Left DataFrame to join
        right_df: Right DataFrame to join
        how: Type of join ('inner', 'left', 'right', 'outer', 'cross')
        left_on: Column(s) to join on from left DataFrame
        right_on: Column(s) to join on from right DataFrame
        suffixes: List of suffixes for overlapping columns

    Returns:
        Joined DataFrame (as pandas DataFrame)
    """
    # Serialize DataFrames to handle UUID and other complex types
    # This converts UUIDs to strings so Polars/PyArrow can handle them
    left_df_clean, left_type_map = serialize_complex_types(left_df)
    right_df_clean, right_type_map = serialize_complex_types(right_df)

    # Convert pandas DataFrames to polars
    left_pl = pl.from_pandas(left_df_clean)
    right_pl = pl.from_pandas(right_df_clean)

    # Ensure left_on and right_on are lists
    if isinstance(left_on, str):
        left_on = [left_on]
    if isinstance(right_on, str):
        right_on = [right_on]

    # if the left or right dataframe is empty, but the other dataframe is not,
    # then set the datatype of the join column to match the non-empty dataframe
    # Only applies to non-cross joins
    if how != "cross" and left_on is not None and right_on is not None:
        if left_pl.is_empty() and not right_pl.is_empty():
            for l_col, r_col in zip(left_on, right_on):
                if l_col in left_pl.columns and r_col in right_pl.columns:
                    left_pl = left_pl.with_columns(
                        pl.col(l_col).cast(right_pl.schema[r_col])
                    )
        elif right_pl.is_empty() and not left_pl.is_empty():
            for l_col, r_col in zip(left_on, right_on):
                if l_col in left_pl.columns and r_col in right_pl.columns:
                    right_pl = right_pl.with_columns(
                        pl.col(r_col).cast(left_pl.schema[l_col])
                    )

    # To match pandas behavior, we need to:
    # 1. Apply suffixes only to overlapping non-key columns
    # 2. Keep both key columns when they have different names
    # 3. Keep only one key column when they have the same name

    if how == "cross":
        # Cross join doesn't use 'on' parameters
        # For cross joins, all overlapping columns need suffixes
        left_cols = set(left_pl.columns)
        right_cols = set(right_pl.columns)
        overlap_cols = left_cols & right_cols

        if overlap_cols:
            left_rename_map = {col: f"{col}{suffixes[0]}" for col in overlap_cols}
            right_rename_map = {col: f"{col}{suffixes[1]}" for col in overlap_cols}
            left_pl = left_pl.rename(left_rename_map)
            right_pl = right_pl.rename(right_rename_map)

            # Update type maps to reflect column renames
            updated_left_type_map = {
                left_rename_map.get(col, col): type_name
                for col, type_name in left_type_map.items()
            }
            updated_right_type_map = {
                right_rename_map.get(col, col): type_name
                for col, type_name in right_type_map.items()
            }
            combined_type_map = {**updated_left_type_map, **updated_right_type_map}
        else:
            combined_type_map = {**left_type_map, **right_type_map}

        result_pl = left_pl.join(right_pl, how=how, suffix="_polars_temp")
    else:
        # Find overlapping columns (excluding key columns)
        left_cols = set(left_pl.columns)
        right_cols = set(right_pl.columns)
        left_keys = set(left_on)
        right_keys = set(right_on)

        # Overlapping non-key columns that need suffixes
        overlap_cols = (left_cols & right_cols) - left_keys - right_keys

        # Rename overlapping non-key columns before the join
        if overlap_cols:
            left_rename_map = {col: f"{col}{suffixes[0]}" for col in overlap_cols}
            right_rename_map = {col: f"{col}{suffixes[1]}" for col in overlap_cols}
            left_pl = left_pl.rename(left_rename_map)
            right_pl = right_pl.rename(right_rename_map)

            # Update type maps to reflect column renames
            updated_left_type_map = {
                left_rename_map.get(col, col): type_name
                for col, type_name in left_type_map.items()
            }
            updated_right_type_map = {
                right_rename_map.get(col, col): type_name
                for col, type_name in right_type_map.items()
            }
            combined_type_map = {**updated_left_type_map, **updated_right_type_map}
        else:
            combined_type_map = {**left_type_map, **right_type_map}

        # Check if all key columns have the same names
        keys_match = left_on == right_on

        # Use coalesce only when key names match (to keep single key column like pandas)
        # When key names differ, don't coalesce (to keep both columns like pandas)
        result_pl = left_pl.join(
            right_pl,
            how=how,
            left_on=left_on,
            right_on=right_on,
            suffix="_polars_temp",
            coalesce=keys_match,
        )

    # Convert back to pandas
    result_df = result_pl.to_pandas()

    # Deserialize complex types back to their original forms (UUID, etc.)
    if combined_type_map:
        result_df = deserialize_complex_types(result_df, combined_type_map)

    return result_df


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=["dataframe_left_on_list", "dataframe_right_on_list"],
    optional_parameters=["dataframe_suffixes_list"],
    category="join",
    display_name="Outer Dataframes",
    parameter_types={
        "dataframe_left_on_list": "str_or_list",
        "dataframe_right_on_list": "str_or_list",
        "dataframe_suffixes_list": "list",
    },
)
def join_outer_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("join_outer_dataframes"),
) -> ServiceMessage:
    r"""
    Perform a full outer join on two DataFrames.

    ## Function Description
    This function takes two DataFrames from the input sources specified in the 'left' and 'right' keys of the
    `config.input_sources` dictionary.
    It then joins the DataFrames using a full outer join based on the columns specified in the 'left_on' and 'right_on'
    keys of the `config.parameters` dictionary.
    Optionally, suffixes can be specified in the 'suffixes' key of the `config.parameters` dictionary to differentiate
    columns from the left and right DataFrames.

    ### Required Input Sources:
    - left: DataFrame to join on the left side.
    - right: DataFrame to join on the right side.

    ### Required Parameters:
    - dataframe_left_on_list: Column name from the 'left' DataFrame to join on. Must be a single column or a list of column names.
    - dataframe_right_on_list: Column name from the 'right' DataFrame to join on. Must be a single column or a list of column names.

    ### Optional Parameters:
    - dataframe_suffixes_list: List of suffixes to append to column names from the left and right DataFrames respectively.
        Defaults to ["_left", "_right"].

    ### Returns:
        ServiceMessage: A new message containing the joined DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Example 1:
    #### Input Data:
    ##### left
    |id|name|age|
    |---|---|---|
    |1|Alice|25|
    |2|Bob|30|
    ##### right
    |id|city|
    |---|---|
    |1|New York|
    |3|London|
    #### Node Configuration:
    ```json
        [
        {
            "name": "full_outer_join",
            "templateRef": {
            "name": "eai-tools",
            "template": "eai-tools"
            },
            "arguments": {
            "parameters": [
                {
                "name": "config",
                "value": "{\n    \"input_sources\": {\"left\": \"left\", \"right\": \"right\"},\n    \"parameters\": {\n        \"dataframe_left_on_list\": \"id\", \"dataframe_right_on_list\": \"id\", \"dataframe_suffixes_list\": [\"_left\", \"_right\"]\n    }\n}\n"
                },
                {
                "name": "metadata",
                "value": "{{workflow.parameters.metadata}}"
                },
                {
                "name": "node_type",
                "value": "join_outer_dataframes"
                },
                {
                "name": "dependencies",
                "value": "[\"left\", \"right\"]"
                }
            ]
            },
            "dependencies": [
            "left",
            "right"
            ]
        }
        ]
    ```
    #### Results:
    ##### output
    |id_left|name|age|id_right|city|
    |---|---|---|---|---|
    |1|Alice|25|1|New York|
    |2|Bob|30|NaN|NaN|
    |NaN|NaN|NaN|3|London|

    ### Example 2:
    #### Input Data:
    ##### left
    |id|product_category|product_item|
    |---|---|---|
    |1|Electronics|Laptop|
    |3|Clothing-mens|Shirt|
    |4|Clothing-womens|Shirt|
    ##### right
    |product_category|product_item|price|
    |---|---|---|
    |Electronics|Laptop|1000|
    |Clothing-mens|Shirt|25|
    |Clothing-womens|Shirt|30|
    #### Node Configuration:
    ```json
        [
        {
            "name": "full_outer_join",
            "templateRef": {
            "name": "eai-tools",
            "template": "eai-tools"
            },
            "arguments": {
            "parameters": [
                {
                "name": "config",
                "value": "{\n    \"input_sources\": {\"left\": \"left\", \"right\": \"right\"},\n    \"parameters\": {\n        \"dataframe_left_on_list\": [\"product_category\",\"product_item\"] \"dataframe_right_on_list\": [\"product_category\",\"product_item\"] \"dataframe_suffixes_list\": [\"_left\", \"_right\"]\n    }\n}\n"
                },
                {
                "name": "metadata",
                "value": "{{workflow.parameters.metadata}}"
                },
                {
                "name": "node_type",
                "value": "join_outer_dataframes"
                },
                {
                "name": "dependencies",
                "value": "[\"left\", \"right\"]"
                }
            ]
            },
            "dependencies": [
            "left",
            "right"
            ]
        }
        ]
    ```
    #### Results:
    ##### output
    |id|product_category_left|product_item_left|product_category_right|product_item_right|price|
    |---|---|---|---|---|---|
    |1|Electronics|Laptop|Electronics|Laptop|1000|
    |3|Clothing-mens|Shirt|Clothing-mens|Shirt|25|
    |4|Clothing-womens|Shirt|Clothing-womens|Shirt|30|
    """  # noqa: E501
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    suffixes = config.parameters.get("dataframe_suffixes_list", ["_left", "_right"])

    output_df = _perform_dataframe_join(
        left_df,
        right_df,
        how="outer",
        left_on=config.parameters["dataframe_left_on_list"],
        right_on=config.parameters["dataframe_right_on_list"],
        suffixes=suffixes,
    )

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=["dataframe_left_on_list", "dataframe_right_on_list"],
    optional_parameters=["dataframe_suffixes_list"],
    category="join",
    display_name="Inner Dataframes",
    parameter_types={
        "dataframe_left_on_list": "str_or_list",
        "dataframe_right_on_list": "str_or_list",
        "dataframe_suffixes_list": "list",
    },
)
def join_inner_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("join_inner_dataframes"),
) -> ServiceMessage:
    r"""
    Perform a full inner join on two DataFrames.

    ## Function Description
    This function takes two DataFrames from the input sources specified in the 'left' and 'right' keys of the
    `config.input_sources` dictionary.
    It then joins the DataFrames using a full inner join based on the columns specified in the 'left_on' and 'right_on'
    keys of the `config.parameters` dictionary.
    Optionally, suffixes can be specified in the 'suffixes' key of the `config.parameters` dictionary to differentiate
    columns from the left and right DataFrames.
    Because this is an inner join rather than an outer join, the output will only contain rows where there is a
    matching value in both tables being joined

    ### Required Input Sources:
    - left: DataFrame to join on the left side.
    - right: DataFrame to join on the right side.

    ### Required Parameters:
    - dataframe_left_on_list: Column name from the 'left' DataFrame to join on.
    - dataframe_right_on_list: Column name from the 'right' DataFrame to join on.

    ### Optional Parameters:
    - dataframe_suffixes_list: List of suffixes to append to column names from the left and right DataFrames respectively.
        Defaults to ["_left", "_right"].

    ### Returns:
        ServiceMessage: A new message containing the joined DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Example 1:
    #### Input Data:
    ##### left
    |id|name|age|
    |---|---|---|
    |1|Alice|25|
    |2|Bob|30|
    ##### right
    |id|city|
    |---|---|
    |1|New York|
    |3|London|
    #### Node Configuration:
    ```json
          [
            {
              "name": "full_inner_join_customers",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"left\": \"left\", \"right\": \"right\"},\n\"parameters\": {\n\"dataframe_left_on_list\": \"id\", \"dataframe_right_on_list\": \"id\", \"dataframe_suffixes_list\": [\"_left\", \"_right\"]\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "join_inner_dataframes"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"left\", \"right\"]"
                  }
                ]
              },
              "dependencies": [
                "left",
                "right"
              ]
            }
          ]
    ```
    #### Results:
    ##### output
    |id_left|name|age|id_right|city|
    |---|---|---|---|---|
    |1|Alice|25|1|New York|

    ### Example 2:
    #### Input Data:
    ##### left
    |first_name|last_name|age|
    |---|---|---|---|
    |Alice|Smith|25|
    |Bob|Johnson|30|
    ##### right
    |first_name|last_name|city|
    |---|---|---|
    |Alice|Smith|New York|
    |John|Brown|London|
    #### Node Configuration:
    ```json
          [
            {
              "name": "full_inner_join_customers",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"left\": \"left\", \"right\": \"right\"},\n\"parameters\": {\n\"dataframe_left_on_list\": [\"first_name\", \"last_name\"], \"dataframe_right_on_list\": [\"first_name\", \"last_name\"], \"dataframe_suffixes_list\": [\"_left\", \"_right\"]\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "join_inner_dataframes"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"left\", \"right\"]"
                  }
                ]
              },
              "dependencies": [
                "left",
                "right"
              ]
            }
          ]
    ```
    #### Results:
    ##### output
    |first_name_left|last_name_left|age|first_name_right|last_name_right|city|
    |---|---|---|---|---|---|
    |Alice|Smith|25|Alice|Smith|New York|
    """  # noqa: E501
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    suffixes = config.parameters.get("dataframe_suffixes_list", ["_left", "_right"])

    output_df = _perform_dataframe_join(
        left_df,
        right_df,
        how="inner",
        left_on=config.parameters["dataframe_left_on_list"],
        right_on=config.parameters["dataframe_right_on_list"],
        suffixes=suffixes,
    )

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=["dataframe_left_on_list", "dataframe_right_on_list"],
    optional_parameters=["dataframe_suffixes_list"],
    category="join",
    display_name="Left Dataframes",
    parameter_types={
        "dataframe_left_on_list": "str_or_list",
        "dataframe_right_on_list": "str_or_list",
        "dataframe_suffixes_list": "list",
    },
)
def join_left_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("join_left_dataframes"),
) -> ServiceMessage:
    r"""
    Perform a left join on two DataFrames.

    ## Function Description
    This function takes two DataFrames from the input sources specified in the 'left' and 'right' keys of the
    `config.input_sources` dictionary.
    It then joins the DataFrames using a left join based on the columns specified in the 'left_on' and 'right_on'
    keys of the `config.parameters` dictionary.
    A left join returns all rows from the left DataFrame, and the matched rows from the right DataFrame.
    Rows in the left DataFrame with no match in the right DataFrame will have NaN values for right DataFrame columns.

    ### Required Input Sources:
    - left: DataFrame to join on the left side.
    - right: DataFrame to join on the right side.

    ### Required Parameters:
    - dataframe_left_on_list: Column name from the 'left' DataFrame to join on. Must be a single column or a list of column names.
    - dataframe_right_on_list: Column name from the 'right' DataFrame to join on. Must be a single column or a list of column names.

    ### Optional Parameters:
    - dataframe_suffixes_list: List of suffixes to append to column names from the left and right DataFrames respectively.
        Defaults to ["_left", "_right"].

    ### Returns:
        ServiceMessage: A new message containing the joined DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Example 1:
    #### Input Data:
    ##### left
    |id|name|age|
    |---|---|---|
    |1|Alice|25|
    |2|Bob|30|
    |3|Charlie|35|
    ##### right
    |id|city|
    |---|---|
    |1|New York|
    |3|London|
    #### Node Configuration:
    ```json
          [
            {
              "name": "left_join_customers",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"left\": \"left\", \"right\": \"right\"},\n\"parameters\": {\n\"dataframe_left_on_list\": \"id\", \"dataframe_right_on_list\": \"id\", \"dataframe_suffixes_list\": [\"_left\", \"_right\"]\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "join_left_dataframes"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"left\", \"right\"]"
                  }
                ]
              },
              "dependencies": [
                "left",
                "right"
              ]
            }
          ]
    ```
    #### Results:
    ##### output
    |id_left|name|age|id_right|city|
    |---|---|---|---|---|
    |1|Alice|25|1|New York|
    |2|Bob|30|NaN|NaN|
    |3|Charlie|35|3|London|
    """  # noqa: E501
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    suffixes = config.parameters.get("dataframe_suffixes_list", ["_left", "_right"])

    output_df = _perform_dataframe_join(
        left_df,
        right_df,
        how="left",
        left_on=config.parameters["dataframe_left_on_list"],
        right_on=config.parameters["dataframe_right_on_list"],
        suffixes=suffixes,
    )

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=["dataframe_left_on_list", "dataframe_right_on_list"],
    optional_parameters=["dataframe_suffixes_list"],
    category="join",
    display_name="Right Dataframes",
    parameter_types={
        "dataframe_left_on_list": "str_or_list",
        "dataframe_right_on_list": "str_or_list",
        "dataframe_suffixes_list": "list",
    },
)
def join_right_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("join_right_dataframes"),
) -> ServiceMessage:
    r"""
    Perform a right join on two DataFrames.

    ## Function Description
    This function takes two DataFrames from the input sources specified in the 'left' and 'right' keys of the
    `config.input_sources` dictionary.
    It then joins the DataFrames using a right join based on the columns specified in the 'left_on' and 'right_on'
    keys of the `config.parameters` dictionary.
    A right join returns all rows from the right DataFrame, and the matched rows from the left DataFrame.
    Rows in the right DataFrame with no match in the left DataFrame will have NaN values for left DataFrame columns.

    ### Required Input Sources:
    - left: DataFrame to join on the left side.
    - right: DataFrame to join on the right side.

    ### Required Parameters:
    - dataframe_left_on_list: Column name from the 'left' DataFrame to join on. Must be a single column or a list of column names.
    - dataframe_right_on_list: Column name from the 'right' DataFrame to join on. Must be a single column or a list of column names.

    ### Optional Parameters:
    - dataframe_suffixes_list: List of suffixes to append to column names from the left and right DataFrames respectively.
        Defaults to ["_left", "_right"].

    ### Returns:
        ServiceMessage: A new message containing the joined DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Example 1:
    #### Input Data:
    ##### left
    |id|name|age|
    |---|---|---|
    |1|Alice|25|
    |2|Bob|30|
    ##### right
    |id|city|
    |---|---|
    |1|New York|
    |3|London|
    |4|Paris|
    #### Node Configuration:
    ```json
          [
            {
              "name": "right_join_customers",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"left\": \"left\", \"right\": \"right\"},\n\"parameters\": {\n\"dataframe_left_on_list\": \"id\", \"dataframe_right_on_list\": \"id\", \"dataframe_suffixes_list\": [\"_left\", \"_right\"]\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "join_right_dataframes"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"left\", \"right\"]"
                  }
                ]
              },
              "dependencies": [
                "left",
                "right"
              ]
            }
          ]
    ```
    #### Results:
    ##### output
    |id_left|name|age|id_right|city|
    |---|---|---|---|---|
    |1|Alice|25|1|New York|
    |NaN|NaN|NaN|3|London|
    |NaN|NaN|NaN|4|Paris|
    """  # noqa: E501
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    suffixes = config.parameters.get("dataframe_suffixes_list", ["_left", "_right"])

    output_df = _perform_dataframe_join(
        left_df,
        right_df,
        how="right",
        left_on=config.parameters["dataframe_left_on_list"],
        right_on=config.parameters["dataframe_right_on_list"],
        suffixes=suffixes,
    )

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[],
    optional_parameters=["dataframe_suffixes_list"],
    category="join",
    display_name="Cross Dataframes",
    parameter_types={
        "dataframe_suffixes_list": "list",
    },
)
def join_cross_dataframes(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("join_cross_dataframes"),
) -> ServiceMessage:
    r"""
    Perform a cross join (Cartesian product) on two DataFrames.

    ## Function Description
    This function takes two DataFrames from the input sources specified in the 'left' and 'right' keys of the
    `config.input_sources` dictionary.
    It then performs a cross join, creating the Cartesian product of the two DataFrames.
    Every row from the left DataFrame is combined with every row from the right DataFrame.
    Note: This can result in very large output DataFrames if the inputs are large.

    ### Required Input Sources:
    - left: DataFrame to join on the left side.
    - right: DataFrame to join on the right side.

    ### Optional Parameters:
    - dataframe_suffixes_list: List of suffixes to append to column names from the left and right DataFrames respectively.
        Defaults to ["_left", "_right"].

    ### Returns:
        ServiceMessage: A new message containing the joined DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Example 1:
    #### Input Data:
    ##### left
    |product|
    |---|
    |Shirt|
    |Pants|
    ##### right
    |size|
    |---|
    |S|
    |M|
    |L|
    #### Node Configuration:
    ```json
          [
            {
              "name": "cross_join_products_sizes",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"left\": \"left\", \"right\": \"right\"},\n\"parameters\": {\n\"dataframe_suffixes_list\": [\"_left\", \"_right\"]\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "join_cross_dataframes"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"left\", \"right\"]"
                  }
                ]
              },
              "dependencies": [
                "left",
                "right"
              ]
            }
          ]
    ```
    #### Results:
    ##### output
    |product|size|
    |---|---|
    |Shirt|S|
    |Shirt|M|
    |Shirt|L|
    |Pants|S|
    |Pants|M|
    |Pants|L|
    """  # noqa: E501
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    suffixes = config.parameters.get("dataframe_suffixes_list", ["_left", "_right"])

    output_df = _perform_dataframe_join(
        left_df,
        right_df,
        how="cross",
        left_on=None,  # Not used for cross join
        right_on=None,  # Not used for cross join
        suffixes=suffixes,
    )

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_new_column_name"],
    optional_parameters=["dataframe_start_index"],
    category="transform",
    display_name="Add Row Number",
    parameter_types={
        "dataframe_new_column_name": "str",
        "dataframe_start_index": "int",
    },
)
def transform_add_row_number(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_add_row_number"),
) -> ServiceMessage:
    r"""
    Add a column containing the row number (index) to a DataFrame.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It adds a new column to this DataFrame. The name of the new column is specified by the
    'dataframe_new_column_name' parameter.
    The values in this new column will be a sequence of integers representing the row number.
    By default, numbering starts at 0, but can be configured to start at a different integer using the
    'dataframe_start_index' parameter.

    ### Required Input Sources:
    - input: DataFrame to add the row number column to.

    ### Required Parameters:
    - dataframe_new_column_name: Name of the new column to create for the row numbers. If a column
                                 with this name already exists, it will be overwritten.

    ### Optional Parameters:
    - dataframe_start_index: Integer value at which the row numbering should begin. Defaults to 0.
                             Example: If set to 1, the first row will have row number 1, the second 2, etc.

    ### Returns:
        ServiceMessage: A new message containing the modified DataFrame (with the added row number column)
                        in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### select-user-data.output    | user_id | status   | creation_date |
    |---------|----------|---------------|
    | usr_123 | active   | 2023-01-15    |
    | usr_456 | inactive | 2023-05-20    |
    | usr_789 | active   | 2024-02-10    |

    ### Node Configuration:
    ```json
        [
            {
              "name": "add-row-id",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-user-data.output\"},\n    \"parameters\": {\n        \"dataframe_new_column_name\": \"row_id\",\n        \"dataframe_start_index\": 1\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_add_row_number"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-user-data\"]"
                  }
                ]
              },
              "dependencies": [
                "select-user-data"
              ]
            }
          ]
    ```

    ### Results:
    #### output
    | user_id | status   | creation_date | row_id |
    |---------|----------|---------------|--------|
    | usr_123 | active   | 2023-01-15    | 1      |
    | usr_456 | inactive | 2023-05-20    | 2      |
    | usr_789 | active   | 2024-02-10    | 3      |
    """  # noqa: E501
    logger.info("Starting row number addition process.")

    # Get input DataFrame and parameters
    try:
        input_df_name = config.input_sources["input"]
        temp_df: pd.DataFrame = msg.data[input_df_name].dataframe.copy(deep=True)
        logger.debug(
            f"Input DataFrame '{input_df_name}' loaded with shape {temp_df.shape}."
        )

        new_column_name = config.parameters["dataframe_new_column_name"]
        start_index = int(
            config.parameters.get("dataframe_start_index", 0)
        )  # Default to 0 if not provided
        logger.debug(
            f"Row number column name: '{new_column_name}', Starting index: {start_index}"
        )

    except KeyError as e:
        logger.error(f"Missing required configuration key: {e}")
        raise ValueError(f"Configuration error: Missing key {e}") from e
    except Exception as e:
        logger.error(f"Failed to load configuration or data: {e}")
        raise e

    # Ensure a clean, sequential index starting from 0 for calculation
    temp_df.reset_index(drop=True, inplace=True)

    # Add the new row number column
    if new_column_name in temp_df.columns:
        logger.warning(
            f"Column '{new_column_name}' already exists and will be overwritten."
        )

    temp_df[new_column_name] = temp_df.index + start_index
    logger.info(
        f"Successfully added column '{new_column_name}' with row numbers starting from {start_index}."
    )

    # Prepare and return the output message
    output_data = ServiceData(uri="about:blank", dataframe=temp_df)
    logger.debug(f"Output DataFrame shape: {temp_df.shape}")

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": output_data},
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=[],
    optional_parameters=[
        "dataframe_reset_index_bool",
        "dataframe_index_name_str",
    ],
    category="transform",
    display_name="Transpose Dataframe",
    parameter_types={
        "dataframe_reset_index_bool": "bool",
        "dataframe_index_name_str": "str",
    },
)
def transform_transpose_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_transpose_dataframe"),
) -> ServiceMessage:
    r"""
    Transpose a DataFrame, swapping rows and columns.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the
    `config.input_sources` dictionary. It transposes the DataFrame using the pandas `.T` accessor,
    effectively flipping the DataFrame over its main diagonal. The original index becomes the
    new columns, and the original columns become the new index.

    Note: Transposing can change the data types of columns to 'object' if the original
    DataFrame contained mixed data types across different columns (as rows become columns).

    ### Required Input Sources:
    - input: DataFrame to be transposed.

    ### Required Parameters:
    - None

    ### Optional Parameters:
    - dataframe_reset_index_bool: If True, reset the index of the transposed DataFrame. The original
                                  columns (which became the new index) will be turned into a
                                  regular column. Defaults to False.
    - dataframe_index_name_str: If `dataframe_reset_index_bool` is True, this specifies the name
                                for the new column created from the transposed DataFrame's index
                                (which originated from the original DataFrame's columns).
                                Defaults to 'index' if not provided and reset_index is True.


    ### Returns:
        ServiceMessage: A new message containing the transposed DataFrame in the 'output' key
                        of the `data` dictionary.

    ## Node Usage Example 1 (Simple Transpose):
    ### Input Data:
    #### metrics.output    | metric | value_2024 | value_2025 |
    |--------|------------|------------|
    | Sales  | 1000       | 1200       |
    | Costs  | 600        | 700        |
    | Profit | 400        | 500        |

    ### Node Configuration:
    ```json
        [
          {
            "name": "transpose-metrics",
            "templateRef": {
              "name": "eai-tools",
              "template": "eai-tools"
            },
            "arguments": {
              "parameters": [
                {
                  "name": "config",
                  "value": "{\n  \"input_sources\": {\"input\": \"metrics.output\"},\n  \"parameters\": {}\n}\n"
                },
                { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                { "name": "node_type", "value": "transform_transpose_dataframe" },
                { "name": "dependencies", "value": "[\"metrics\"]" }
              ]
            },
            "dependencies": [ "metrics" ]
          }
        ]
    ```

    ### Results:
    #### output
    |            | Sales | Costs | Profit |
    |------------|-------|-------|--------|
    | metric     | Sales | Costs | Profit | # Note: may become 'object' dtype after transpose
    | value_2024 | 1000  | 600   | 400    |
    | value_2025 | 1200  | 700   | 500    |
    *Note: The first row shows the transposed index named 'metric'. Depending on pandas version and original data, the 'metric' column itself might have dtype 'object' after the transpose if it was the index.*
    *Correction: The first row is the *index* if reset_index=False. The first *column* ('metric') holds the original index values.*
    *(Corrected Example Result below)*

    ### Corrected Results (Example 1):
    #### output (index = original columns)
    |            | row_0 | row_1 | row_2 |  <- Original row index becomes columns
    |------------|-------|-------|-------|
    | metric     | Sales | Costs | Profit|  <- Values from original 'metric' column
    | value_2024 | 1000  | 600   | 400   |  <- Values from original 'value_2024' column
    | value_2025 | 1200  | 700   | 500   |  <- Values from original 'value_2025' column
    *(Assuming original DF index was 0, 1, 2 and 'metric' was a regular column)*

    *(Let's redo Example 1 assuming 'metric' was the index)*
    ### Example 1 (Revised Input/Output Assuming 'metric' is Index):
    ### Input Data:
    #### metrics.output (metric is index)
    |        | value_2024 | value_2025 |
    |:-------|-----------:|-----------:|
    | Sales  |       1000 |       1200 |
    | Costs  |        600 |        700 |
    | Profit |        400 |        500 |

    ### Results (Transpose, reset_index=False):
    #### output (index = original columns)
    |            | Sales | Costs | Profit | <- Original index becomes columns
    |:-----------|------:|------:|-------:|
    | value_2024 |  1000 |   600 |    400 | <- Original columns become index
    | value_2025 |  1200 |   700 |    500 |


    ## Node Usage Example 2 (Transpose with Reset Index):
    ### Input Data: (Same as Example 1 Revised)
    #### metrics.output (metric is index)
    |        | value_2024 | value_2025 |
    |:-------|-----------:|-----------:|
    | Sales  |       1000 |       1200 |
    | Costs  |        600 |        700 |
    | Profit |        400 |        500 |

    ### Node Configuration:
    ```json
        [
          {
            "name": "transpose-metrics-reset",
            "templateRef": {
              "name": "eai-tools",
              "template": "eai-tools"
            },
            "arguments": {
              "parameters": [
                {
                  "name": "config",
                  "value": "{\n  \"input_sources\": {\"input\": \"metrics.output\"},\n  \"parameters\": {\n    \"dataframe_reset_index_bool\": true,\n    \"dataframe_index_name_str\": \"Year\"\n  }\n}\n"
                },
                # ... other standard parameters (metadata, node_type, dependencies)
              ]
            },
            # ... dependencies
          }
        ]
    ```

    ### Results:
    #### output
    | Year       |   Sales |   Costs |   Profit |
    |:-----------|--------:|--------:|---------:|
    | value_2024 |    1000 |     600 |      400 |
    | value_2025 |    1200 |     700 |      500 |
    """  # noqa: E501
    logger.info("Starting DataFrame transpose process.")

    # Get input DataFrame and parameters
    try:
        input_df_name = config.input_sources["input"]
        temp_df: pd.DataFrame = msg.data[input_df_name].dataframe.copy(deep=True)
        logger.debug(
            f"Input DataFrame '{input_df_name}' loaded with shape {temp_df.shape}."
        )

        # Optional parameters
        reset_index = config.parameters.get("dataframe_reset_index_bool", False)
        index_name = config.parameters.get(
            "dataframe_index_name_str"
        )  # Defaults to None

    except KeyError as e:
        logger.error(f"Missing required configuration key: {e}")
        raise ValueError(f"Configuration error: Missing key {e}") from e
    except Exception as e:
        logger.error(f"Failed to load configuration or data: {e}")
        raise

    # Perform the transpose operation
    try:
        logger.debug("Applying transpose (.T) to the DataFrame.")
        transposed_df = temp_df.T

        # Check data types after transpose, log if changed significantly
        if not temp_df.empty and not transposed_df.empty:
            # Simple check: if any column is now object where none were before (excluding index)
            original_non_object = all(dt != "object" for dt in temp_df.dtypes)
            transposed_has_object = any(dt == "object" for dt in transposed_df.dtypes)
            if transposed_has_object and original_non_object:
                logger.warning(
                    "Transposing resulted in 'object' dtype columns, potentially due to mixed types in original rows."
                )
            elif any(transposed_df.dtypes == "object"):
                logger.info("Transposed DataFrame contains 'object' dtype columns.")

        # Optionally reset the index
        if reset_index:
            logger.info("Resetting index after transpose.")
            # Store the name of the index (original columns) before resetting
            original_columns_index_name = transposed_df.index.name
            transposed_df = transposed_df.reset_index()

            # Determine the default name given by reset_index() to the new column
            # It's usually 'index' if the original index had no name, or the index's name(s) if it had one/them.
            default_new_col_name = "index"  # Default assumption
            if original_columns_index_name is not None:
                default_new_col_name = original_columns_index_name

            # Rename the column created from the index if a specific name was provided
            if index_name is not None:
                if default_new_col_name in transposed_df.columns:
                    logger.debug(
                        f"Renaming column '{default_new_col_name}' to '{index_name}'."
                    )
                    transposed_df = transposed_df.rename(
                        columns={default_new_col_name: index_name}
                    )
                else:
                    logger.warning(
                        f"Could not find default column '{default_new_col_name}'"
                        f" to rename to '{index_name}' after reset_index."
                        f" Columns present: {transposed_df.columns.tolist()}"
                    )
            elif default_new_col_name != "index":
                # If no specific name given, but the index had a name, keep it. Log it.
                logger.info(
                    f"Using original columns' index name '{default_new_col_name}' for the new column after reset."
                )

    except Exception as e:
        logger.error(f"Error during transpose operation: {e}")
        raise  # Re-raise the exception after logging

    logger.info(
        f"Transpose operation complete. Output DataFrame shape: {transposed_df.shape}"
    )

    # Prepare and return the output message
    output_data = ServiceData(uri="about:blank", dataframe=transposed_df)

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": output_data},
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_sort_list"],
    category="transform",
    display_name="Sort Dataframe",
    parameter_types={
        "dataframe_sort_list": "list",
    },
)
def transform_sort_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_sort_dataframe"),
) -> ServiceMessage:
    r"""
    Sort a DataFrame by one or more columns.

    ## Function Description
    This function takes a DataFrame from the specified input source and sorts it based on a
    list of sorting criteria. Each criterion specifies a column and the sort order ('ASC' or 'DESC').

    ### Required Input Sources:
    - input: The DataFrame to be sorted.

    ### Required Parameters:
    - dataframe_sort_list: A list of dictionaries, where each dictionary specifies a sorting criterion.
        - Each dictionary must contain:
            - 'sort_column_name' (str): The name of the column to sort by.
            - 'sort_order' (str): The sort direction, either 'ASC' for ascending or 'DESC' for descending.

    ### Returns:
        ServiceMessage: A new message containing the sorted DataFrame in the 'output' key
        of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### sales_data.output    | city       | product | sales |
    |------------|---------|-------|
    | New York   | Laptop  | 1500  |
    | London     | Tablet  | 800   |
    | New York   | Tablet  | 900   |
    | London     | Laptop  | 1200  |
    | New York   | Phone   | 1100  |

    ### Node Configuration:
    ```json
        [
            {
                "name": "sort-sales-data",
                "templateRef": {
                    "name": "eai-tools",
                    "template": "eai-tools"
                },
                "arguments": {
                    "parameters": [
                        {
                            "name": "config",
                            "value": "{\n  \"input_sources\": {\"input\": \"sales_data.output\"},\n  \"parameters\": {\n    \"dataframe_sort_list\": [\n      {\n        \"sort_column_name\": \"city\",\n        \"sort_order\": \"ASC\"\n      },\n      {\n        \"sort_column_name\": \"sales\",\n        \"sort_order\": \"DESC\"\n      }\n    ]\n  }\n}\n"
                        },
                        {
                            "name": "metadata",
                            "value": "{{workflow.parameters.metadata}}"
                        },
                        {
                            "name": "node_type",
                            "value": "transform_sort_dataframe"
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
    (Sorted by city ascending, then by sales descending)
    | city       | product | sales |
    |------------|---------|-------|
    | London     | Laptop  | 1200  |
    | London     | Tablet  | 800   |
    | New York   | Laptop  | 1500  |
    | New York   | Phone   | 1100  |
    | New York   | Tablet  | 900   |
    """  # noqa: E501
    logger.info("Starting DataFrame sort process.")

    # Get a copy of the input DataFrame
    try:
        input_df_name = config.input_sources["input"]
        temp_df: pd.DataFrame = msg.data[input_df_name].dataframe.copy(deep=True)
        logger.debug(
            f"Input DataFrame '{input_df_name}' loaded with shape {temp_df.shape}."
        )
    except KeyError as e:
        logger.error(f"Missing required input source in config: {e}")
        raise ValueError(f"Configuration error: Missing input source '{e}'") from e

    # Get and parse sort parameters from the list of dictionaries
    sort_list = config.parameters["dataframe_sort_list"]

    if not isinstance(sort_list, list) or not sort_list:
        raise ValueError(
            "'dataframe_sort_list' must be a non-empty list of dictionaries."
        )

    sort_keys = []
    ascending_order = []

    for item in sort_list:
        if (
            not isinstance(item, dict)
            or "sort_column_name" not in item
            or "sort_order" not in item
        ):
            raise ValueError(
                "Each item in 'dataframe_sort_list' must be a dictionary with 'sort_column_name' and 'sort_order' keys."
            )

        sort_keys.append(item["sort_column_name"])

        sort_order = item["sort_order"].upper()
        if sort_order == "ASC":
            ascending_order.append(True)
        elif sort_order == "DESC":
            ascending_order.append(False)
        else:
            raise ValueError(
                f"Invalid sort_order '{item['sort_order']}'. Must be 'ASC' or 'DESC'."
            )

    logger.debug(f"Sorting by keys: {sort_keys}")
    logger.debug(f"Sort order (ascending): {ascending_order}")

    # Validate that sort keys exist in the DataFrame
    missing_keys = [key for key in sort_keys if key not in temp_df.columns]
    if missing_keys:
        raise ValueError(f"Sort keys not found in DataFrame columns: {missing_keys}")

    # Perform the sort operation
    try:
        temp_df.sort_values(
            by=sort_keys, ascending=ascending_order, inplace=True, ignore_index=True
        )
        logger.info("DataFrame sorted successfully.")
    except Exception as e:
        logger.error(f"An error occurred during the sort operation: {e}")
        raise

    # Prepare and return the output message
    temp_df.reset_index(drop=True, inplace=True)
    output_data = ServiceData(uri="about:blank", dataframe=temp_df)
    logger.debug(f"Output DataFrame shape: {temp_df.shape}")

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": output_data},
    )
