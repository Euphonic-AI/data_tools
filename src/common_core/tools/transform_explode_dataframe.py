"""Transform tool for exploding DataFrame columns with list values into multiple rows."""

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


def _validate_column_exists(dataframe: pd.DataFrame, column_name: str) -> None:
    """
    Validate that the specified column exists in the dataframe.

    Args:
        dataframe: DataFrame to validate
        column_name: Name of the column to check

    Raises:
        ValueError: If the column does not exist in the dataframe
    """
    if column_name not in dataframe.columns:
        raise ValueError(
            f"Column '{column_name}' not found in the DataFrame. "
            f"Check the column name, case, and spelling."
        )


def _is_list_type(value) -> bool:
    """Check if a value is of list type."""
    return isinstance(value, list)


def _column_contains_lists(dataframe: pd.DataFrame, column_name: str) -> bool:
    """
    Check if all values in the column are lists.

    Args:
        dataframe: DataFrame to check
        column_name: Name of the column to check

    Returns:
        True if all values are lists, False otherwise
    """
    return dataframe[column_name].apply(_is_list_type).all()


def _convert_strings_to_lists(
    dataframe: pd.DataFrame, column_name: str
) -> pd.DataFrame:
    """
    Convert string representations of lists to actual list objects.

    Args:
        dataframe: DataFrame containing the column to convert
        column_name: Name of the column to convert

    Returns:
        DataFrame with the column converted to list type
    """
    dataframe[column_name] = dataframe[column_name].apply(ast.literal_eval)
    return dataframe


def _explode_column(
    dataframe: pd.DataFrame,
    column_name: str,
) -> pd.DataFrame:
    """
    Explode a column containing lists into multiple rows.

    Args:
        dataframe: DataFrame to explode
        column_name: Name of the column to explode

    Returns:
        Exploded DataFrame
    """
    return dataframe.explode(column_name, ignore_index=True)


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_column_name"],
    category="transform",
    display_name="Explode Dataframe",
    parameter_types={
        "dataframe_column_name": "str",
    },
)
def transform_explode_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_explode_dataframe"),
) -> ServiceMessage:
    r"""
    Explode a column with list values into multiple rows.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then explodes a column with list values into multiple rows, duplicating the other columns in the DataFrame for
    each value in the list.

    ### Required Input Sources:
    - input: DataFrame to explode

    ### Required Parameters:
    - dataframe_column_name: Column name with list values to explode.

    ### Returns:
        ServiceMessage: A new message containing the exploded DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|skills|
    |---|---|---|---|---|
    |james@somewhere.com|James|Smith|Data Scientist|["Python", "R", "SQL"]|
    |sarah@somewhere.com|Sarah|Johnson|Software Engineer|["Java", "Python"]|

    ### Node Configuration:
    ```json
          [
            {
              "name": "explode-skills",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"input\": \"select-contact-info.output\"},\n\"parameters\": {\n\"dataframe_column_name\": \"skills\"\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_explode_dataframe"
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
    |email|firstname|lastname|jobtitle|skills|
    |---|---|---|---|---|
    |james@somewhere.com|James|Smith|Data Scientist|Python|
    |james@somewhere.com|James|Smith|Data Scientist|R|
    |james@somewhere.com|James|Smith|Data Scientist|SQL|
    |sarah@somewhere.com|Sarah|Johnson|Software Engineer|Java|
    |sarah@somewhere.com|Sarah|Johnson|Software Engineer|Python|
    """  # noqa: E501
    input_dataframe = msg.data[config.input_sources["input"]].dataframe
    column_name = config.parameters["dataframe_column_name"]

    logger.info(
        f"Exploding column '{column_name}' from DataFrame with shape {input_dataframe.shape}"
    )

    _validate_column_exists(input_dataframe, column_name)

    if not _column_contains_lists(input_dataframe, column_name):
        logger.debug(f"Column '{column_name}' contains strings, converting to lists")
        input_dataframe = _convert_strings_to_lists(input_dataframe, column_name)

    exploded_dataframe = _explode_column(input_dataframe, column_name)

    logger.info(f"Exploded DataFrame has shape {exploded_dataframe.shape}")

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=exploded_dataframe)},
    )
