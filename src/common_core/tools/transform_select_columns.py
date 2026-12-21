"""Module for selecting and dropping columns from pandas DataFrames.

This module provides functionality to select specific columns, drop columns, or both
from DataFrames. It supports static column lists and dynamic column selection from
DataFrame columns.
"""

# Standard Libraries
import ast
from logging import Logger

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


@define_tool(
    required_input_sources=["input"],
    required_parameters=[],
    optional_parameters=[
        "dataframe_column_names_list",
        "dataframe_drop_columns_list",
        "dataframe_select_column_names_column",
    ],
    category="transform",
    display_name="Select Columns",
    parameter_types={
        "dataframe_column_names_list": "list",
        "dataframe_drop_columns_list": "list",
        "dataframe_select_column_names_column": "str",
    },
)
def transform_select_columns(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_select_columns"),
) -> ServiceMessage:
    r"""
    Select or drop specified columns from a DataFrame.

    ## Function Description
    Modifies the columns of a DataFrame by selecting specific columns, dropping columns, or both.
    Column names can be specified statically or dynamically from a DataFrame column containing
    a list of column names.

    ### Required Input Sources:
    - input: DataFrame to transform.

    ### Optional Parameters:
    - dataframe_column_names_list (list[str]): Static list of column names to select.
    - dataframe_drop_columns_list (list[str]): List of column names to drop from the result.
    - dataframe_select_column_names_column (str): Name of a DataFrame column that contains a
      list of column names to select. The value in this column can be either a Python list object
      or a string representation of a list (e.g., "['col1', 'col2']").

    ### Behavior:
    Column selection is performed first, followed by column dropping:

    1. **Selection Phase:**
       - If `dataframe_column_names_list` is provided: Select these columns.
       - If `dataframe_select_column_names_column` is provided: Select columns from the first
         row's value in this column (which should contain a list of column names).
       - If both are provided: Combine both lists (union) and select all specified columns.
       - If neither is provided: Keep all columns (pass-through).

    2. **Dropping Phase:**
       - If `dataframe_drop_columns_list` is provided: Drop these columns from the result
         of the selection phase.

    ### Returns:
        ServiceMessage: New message with the transformed DataFrame in the 'output' key.

    ## Node Usage Examples:

    ### Example 1: Select Columns (Original Behavior)
    #### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|

    #### Node Configuration:
    ```json
        [
            {
              "name": "select-email-and-firstname",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    \"parameters\": {\n        \"dataframe_column_names_list\": [\"email\", \"firstname\"]\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_select_columns"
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
    |email|firstname|
    |---|---|
    |aiden.kelly@org047.example.com|Aiden|

    ### Example 2: Drop Columns
    #### Input Data:
    #### employee-data.output    |email|firstname|lastname|jobtitle|salary|
    |---|---|---|---|---|
    |john.smith@company.com|John|Smith|Manager|75000|
    |jane.doe@company.com|Jane|Doe|Developer|65000|

    #### Node Configuration:
    ```json
        [
            {
              "name": "drop-sensitive-data",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"employee-data.output\"},\n    \"parameters\": {\n        \"dataframe_drop_columns_list\": [\"salary\"]\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_select_columns"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"employee-data\"]"
                  }
                ]
              },
              "dependencies": [
                "employee-data"
              ]
            }
          ]
    ```

    #### Results:
    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |john.smith@company.com|John|Smith|Manager|
    |jane.doe@company.com|Jane|Doe|Developer|

    ### Example 3: Select and Drop Columns (Combined)
    #### Input Data:
    #### full-contact-info.output    |id|email|firstname|lastname|phone|address|ssn|
    |---|---|---|---|---|---|---|
    |1|alice.wong@tech.com|Alice|Wong|555-0101|123 Main St|123-45-6789|
    |2|bob.lee@tech.com|Bob|Lee|555-0102|456 Oak Ave|987-65-4321|

    #### Node Configuration:
    ```json
        [
            {
              "name": "select-and-clean-contact-info",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"full-contact-info.output\"},\n    \"parameters\": {\n        \"dataframe_column_names_list\": [\"email\", \"firstname\", \"lastname\", \"phone\", \"ssn\"],\n        \"dataframe_drop_columns_list\": [\"ssn\"]\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_select_columns"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"full-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "full-contact-info"
              ]
            }
          ]
    ```

    #### Results:
    |email|firstname|lastname|phone|
    |---|---|---|---|
    |alice.wong@tech.com|Alice|Wong|555-0101|
    |bob.lee@tech.com|Bob|Lee|555-0102|
    """  # noqa: E501
    # Set defaults
    temp_df: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe

    # Get the parameters
    select_cols_list = config.parameters.get("dataframe_column_names_list", [])
    drop_cols = config.parameters.get("dataframe_drop_columns_list", [])
    select_cols_column = config.parameters.get(
        "dataframe_select_column_names_column", None
    )

    # Log initial state
    logger.debug(f"Initial DataFrame columns: {list(temp_df.columns)}")

    # Step 1: Build the combined selection list
    select_cols = list(select_cols_list)  # Start with static list

    # Add dynamic columns from DataFrame column if specified
    if select_cols_column:
        if select_cols_column not in temp_df.columns:
            error_msg = (
                f"Column '{select_cols_column}' specified in dataframe_select_column_names_column "
                f"was not found in the DataFrame"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Get the list from the first row of the specified column
        if len(temp_df) != 0:
            dynamic_cols = temp_df[select_cols_column].iloc[0]
        else:
            dynamic_cols = []

        # Handle both list objects and string representations of lists
        if isinstance(dynamic_cols, str):
            try:
                dynamic_cols = ast.literal_eval(dynamic_cols)
                logger.debug(f"Parsed string representation to list: {dynamic_cols}")
            except (ValueError, SyntaxError) as e:
                error_msg = f"Column '{select_cols_column}' contains a string that could not be parsed as a list: {e}"
                logger.error(error_msg)
                raise ValueError(error_msg)

        if not isinstance(dynamic_cols, list):
            error_msg = (
                f"Column '{select_cols_column}' must contain a list or string representation of a list, "
                f"but found {type(dynamic_cols).__name__}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        logger.debug(f"Dynamic columns from '{select_cols_column}': {dynamic_cols}")
        # Combine with static list (union to avoid duplicates)
        select_cols = list(set(select_cols + dynamic_cols))

    if select_cols:
        logger.debug(f"Combined columns to select: {select_cols}")

    if drop_cols:
        logger.debug(f"Columns to drop: {drop_cols}")

    # Step 2: Handle column selection (if specified)
    if select_cols:
        # Check for missing columns and raise error
        missing_cols = [col for col in select_cols if col not in temp_df.columns]
        if missing_cols:
            error_msg = (
                f"The following columns were not found in the DataFrame: {missing_cols}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        logger.debug(f"All columns to select found in DataFrame: {select_cols}")
        temp_df = temp_df[select_cols]

    # Step 3: Handle column dropping (if specified)
    if drop_cols:
        # Check for missing columns and log warning
        missing_cols = [col for col in drop_cols if col not in temp_df.columns]
        if missing_cols:
            logger.warning(
                f"The following columns to drop were not found in the DataFrame "
                f"and will be ignored: {missing_cols}"
            )

        # Drop only the columns that exist
        valid_drop_cols = [col for col in drop_cols if col in temp_df.columns]
        if valid_drop_cols:
            logger.debug(
                f"Valid columns to drop (found in DataFrame): {valid_drop_cols}"
            )
            temp_df = temp_df.drop(columns=valid_drop_cols)

    # Log final state
    logger.debug(f"Final DataFrame columns: {list(temp_df.columns)}")

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=temp_df)},
    )
