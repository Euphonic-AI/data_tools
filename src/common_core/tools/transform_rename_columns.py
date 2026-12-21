"""This module contains the transform_rename_columns function."""

# Standard Libraries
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

# Constants
COLUMN_NAMES_LIST_PARAM = "dataframe_column_names_list"
COLUMN_NAMES_DICT_PARAM = "dataframe_column_names_dict"


def _validate_rename_parameters(config: ServiceConfig, logger: Logger) -> None:
    """Validate that exactly one rename parameter is provided."""
    has_list = COLUMN_NAMES_LIST_PARAM in config.parameters
    has_dict = COLUMN_NAMES_DICT_PARAM in config.parameters

    if not has_list and not has_dict:
        error_msg = f"Either '{COLUMN_NAMES_LIST_PARAM}' or '{COLUMN_NAMES_DICT_PARAM}' must be provided."
        logger.error(error_msg)
        raise ValueError(error_msg)

    if has_list and has_dict:
        error_msg = (
            f"Both '{COLUMN_NAMES_LIST_PARAM}' and '{COLUMN_NAMES_DICT_PARAM}' "
            "cannot be provided at the same time."
        )
        logger.error(error_msg)
        raise ValueError(error_msg)


def _validate_list_length(
    column_list: list, dataframe: pd.DataFrame, logger: Logger
) -> None:
    """Validate that list length matches number of dataframe columns."""
    if len(column_list) != len(dataframe.columns):
        error_msg = (
            f"The length of '{COLUMN_NAMES_LIST_PARAM}' must match the number "
            "of columns in the input DataFrame."
        )
        logger.error(error_msg)
        raise ValueError(error_msg)


def _validate_dict_keys(
    column_mapping: dict, dataframe: pd.DataFrame, logger: Logger
) -> None:
    """Validate that all dictionary keys exist in dataframe columns."""
    missing = set(column_mapping) - set(dataframe.columns)
    if missing:
        error_msg = f"Rename mapping contains columns not in DataFrame: {missing}"
        logger.error(error_msg)
        raise ValueError(error_msg)


def _rename_with_list(dataframe: pd.DataFrame, column_list: list) -> pd.DataFrame:
    """Apply list-based column renaming."""
    column_mapping = dict(zip(dataframe.columns, column_list))
    return dataframe.rename(columns=column_mapping)


def _rename_with_dict(dataframe: pd.DataFrame, column_mapping: dict) -> pd.DataFrame:
    """Apply dictionary-based column renaming."""
    return dataframe.rename(columns=column_mapping)


@define_tool(
    required_input_sources=["input"],
    required_parameters=[],
    optional_parameters=[COLUMN_NAMES_LIST_PARAM, COLUMN_NAMES_DICT_PARAM],
    category="transform",
    display_name="Rename Columns",
    parameter_types={
        COLUMN_NAMES_LIST_PARAM: "list",
        COLUMN_NAMES_DICT_PARAM: "dict",
    },
)
def transform_rename_columns(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_rename_columns"),
) -> ServiceMessage:
    r"""
    Rename columns in a DataFrame.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then renames the columns of the DataFrame based on the list of column names provided in the 'column_names' key
    of the `config.parameters` dictionary.

    ### Required Input Sources:
    - input: DataFrame to rename columns.

    ### Optional Parameters:
    (One of the following must be provided)

    - dataframe_column_names_list: List of new column names. The length of the list must match the number of columns in the input
        DataFrame.
    - dataframe_column_names_dict: Dictionary of new column names. The keys of the dictionary must match the column names in the input
        DataFrame. The format is as follows {'old_column_name': 'new_column_name'}. Each key value pair will be evaluated.

    ### Returns:
        ServiceMessage: A new message containing the DataFrame with renamed columns in the 'output' key of the `data`
        dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|

    ### Node Configuration:
    ```json
        [
            {
              "name": "rename-columns",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    \"parameters\": {\n        \"dataframe_column_names_dict\": {\"email\":\"Email\", \"firstname\":\"First Name\", \"lastname\":\"Last Name\", \"jobtitle\":\"Job Title\"}\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_rename_columns"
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

    ### Results:
    #### output
    |Email|First Name|Last Name|Job Title|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|
    """  # noqa: E501
    dataframe = msg.data[config.input_sources["input"]].dataframe

    _validate_rename_parameters(config, logger)

    if COLUMN_NAMES_LIST_PARAM in config.parameters:
        column_list = config.parameters[COLUMN_NAMES_LIST_PARAM]
        _validate_list_length(column_list, dataframe, logger)
        renamed_dataframe = _rename_with_list(dataframe, column_list)

    elif COLUMN_NAMES_DICT_PARAM in config.parameters:
        column_mapping = config.parameters[COLUMN_NAMES_DICT_PARAM]
        _validate_dict_keys(column_mapping, dataframe, logger)
        renamed_dataframe = _rename_with_dict(dataframe, column_mapping)

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=renamed_dataframe)},
    )
