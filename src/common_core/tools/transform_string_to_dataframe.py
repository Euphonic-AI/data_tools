"""Module for transforming string data into pandas DataFrames.

This module provides functionality to parse string data in various formats
(CSV, JSON, HTML) into pandas DataFrames, with support for MIME type detection
and automatic format inference.
"""

# Standard Libraries
import io
from typing import Optional
import logging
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

logger: logging.Logger = get_logger(__name__)


def _string_to_dataframe_with_mimetype(
    data_string: str, mime_type: str
) -> Optional[pd.DataFrame]:
    """
    Convert a string into a pandas DataFrame using the provided MIME type.

    Args:
        data_string: A string containing the data.
        mime_type: The MIME type of the data (e.g., 'text/csv', 'application/json').

    Returns:
        A pandas DataFrame if parsing is successful, otherwise None.
    """
    data_io = io.StringIO(data_string)

    # Normalize the MIME type to handle variations like 'text/csv; charset=UTF-8'
    clean_mime_type = mime_type.lower().split(";")[0].strip()
    logger.debug(f"Attempting to parse with MIME type: {clean_mime_type}")

    try:
        if clean_mime_type == "text/csv":
            return pd.read_csv(data_io)
        elif clean_mime_type == "application/json":
            return pd.read_json(data_io, orient="records")

        elif clean_mime_type == "text/html":
            # pd.read_html returns a list of all tables found
            try:
                # First try with bs4 flavor
                tables = pd.read_html(data_io, flavor="bs4")
            except Exception:
                # If bs4 fails, try with html5lib
                data_io.seek(0)  # Reset buffer
                try:
                    tables = pd.read_html(data_io, flavor="html5lib")
                except Exception:
                    # Final fallback: try the raw string with bs4, then html5lib.
                    # Omitting `flavor` would let pandas fall back to lxml,
                    # which is flagged by semgrep (lxml-in-pandas).
                    try:
                        tables = pd.read_html(data_string, flavor="bs4")
                    except Exception:
                        tables = pd.read_html(data_string, flavor="html5lib")

            if tables:
                if len(tables) > 1:
                    logger.warning(
                        "Warning: Multiple tables found in HTML. Returning the first table."
                    )
                return tables[0]  # Return the first table
            else:
                logger.warning(
                    "Warning: HTML MIME type provided, but no tables were found."
                )
                return None

        else:
            logger.error(f"Error: Unsupported MIME type '{mime_type}'.")
            return None

    except Exception as e:
        # Catches errors if the data is malformed despite a correct MIME type
        logger.error(f"Error: Failed to parse data. Reason: {e}")
        return None


def _string_to_dataframe(data_string: str) -> Optional[pd.DataFrame]:
    """
    Convert a string of CSV, JSON, or HTML table data into a pandas DataFrame.

    It intelligently tries to parse the data in the following order: JSON, HTML, CSV.

    Args:
        data_string: A string containing the data.

    Returns:
        A pandas DataFrame if parsing is successful, otherwise None.
    """
    data_io = io.StringIO(data_string)

    try:
        df = pd.read_json(data_io, orient="records")
        logger.debug("Parsed as JSON.")
        return df
    except (ValueError, TypeError):
        data_io.seek(0)  # Reset buffer for the next attempt
        logger.debug("JSON parsing failed.")

    try:
        # Try with bs4 first
        tables = pd.read_html(data_io, flavor="bs4")
    except Exception:
        # If bs4 fails, try with html5lib
        data_io.seek(0)  # Reset buffer
        try:
            tables = pd.read_html(data_io, flavor="html5lib")
        except Exception:
            logger.error("bs4 and html5lib parsing failed. Unable to parse HTML.")
            data_io.seek(0)  # Reset buffer for next attempt
            tables = None

    if tables:
        if len(tables) > 1:
            logger.warning(
                "Warning: Multiple tables found in HTML. Returning the first table."
            )
        logger.debug("Parsed as HTML.")
        return tables[0]  # Return the first table found
    else:
        logger.debug("No tables found in HTML.")
        data_io.seek(0)  # Reset buffer for next attempt

    try:
        df = pd.read_csv(data_io)
        if not df.empty and df.shape[1] > 0:
            logger.debug("Parsed as CSV.")
            return df
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        logger.debug("CSV parsing failed.")

    # If all attempts fail
    logger.error("Error: Could not parse the string into a DataFrame.")
    return None


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_string_column_name"],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_mime_type_column_name",
        "dataframe_ignore_errors_bool",
        "dataframe_include_source_fields_bool",
    ],
    category="transform",
    display_name="String To Dataframe",
    parameter_types={
        "dataframe_string_column_name": "str",
        "dataframe_mime_type_column_name": "str",
        "dataframe_ignore_errors_bool": "bool",
        "dataframe_include_source_fields_bool": "bool",
    },
)
def transform_string_to_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_string_to_dataframe"),
) -> ServiceMessage:
    r"""
    Transform a string of data into a pandas DataFrame.

    ## Function Description
    This function takes a DataFrame containing string data and converts each string into a pandas DataFrame.
    It can automatically detect the format (JSON, HTML, CSV) or use a specified MIME type to parse the string data.
    The resulting DataFrames are concatenated into a single output DataFrame.

    ### Required Input Sources:
    - input: DataFrame containing the string data to transform.

    ### Required Parameters:
    - dataframe_string_column_name (str): Name of the column containing the string data to parse.

    ### Optional Parameters:
    - dataframe_mime_type_column_name (str): Name of the column containing the MIME type of the string data.
        If provided, uses this to determine the parsing method. Defaults to "mime_type".
    - dataframe_ignore_errors_bool (bool): Flag indicating whether to ignore errors during string parsing.
        If True, rows with errors are skipped; otherwise, the function fails. Defaults to True.
    - dataframe_include_source_fields_bool (bool): Flag indicating whether to include all columns from the
        source DataFrame in the output. Defaults to False.

    ### Returns:
        ServiceMessage: A new message containing the transformed DataFrame in the 'output' key of the `data` dictionary.

    **Notes:**
    - Supports parsing of CSV, JSON, and HTML table formats.
    - When MIME type is not provided, attempts to intelligently parse in the order: JSON, HTML, CSV.
    - When including source fields, will error if any source column names conflict with parsed DataFrame columns.
    - This function produces a single output DataFrame by concatenating all parsed DataFrames into `output`.

    ## Node Usage Example:
    ### Example 1: Parsing CSV strings
    #### Input Data:
    ##### input
    |id|string_data|mime_type|
    |---|---|---|
    |1|'name,age\nAlice,30\nBob,25'|text/csv|
    |2|'name,age\nCharlie,35\nDiana,28'|text/csv|

    #### Node Configuration:
    ```json
    [
        {
            "name": "parse-csv-strings",
            "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
            },
            "arguments": {
                "parameters": [
                    {
                        "name": "config",
                        "value": "{\n\"input_sources\": {\"input\": \"input\"},\n\"parameters\": {\n\"dataframe_string_column_name\": \"string_data\", \"dataframe_mime_type_column_name\": \"mime_type\", \"dataframe_include_source_fields_bool\": false\n}\n}\n"
                    },
                    {
                        "name": "metadata",
                        "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                        "name": "node_type",
                        "value": "transform_string_to_dataframe"
                    },
                    {
                        "name": "dependencies",
                        "value": "[\"input\"]"
                    }
                ]
            },
            "dependencies": [
                "input"
            ]
        }
    ]
    ```

    #### Results:
    ##### output
    |name|age|
    |---|---|
    |Alice|30|
    |Bob|25|
    |Charlie|35|
    |Diana|28|

    ### Example 2: Parsing JSON strings with source fields included
    #### Input Data:
    ##### input
    |source|timestamp|string_data|
    |---|---|---|
    |api_1|2024-01-01|'[{"product":"laptop","price":999},{"product":"mouse","price":29}]'|
    |api_2|2024-01-02|'[{"product":"keyboard","price":89}]'|

    #### Node Configuration:
    ```json
    [
        {
            "name": "parse-json-with-metadata",
            "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
            },
            "arguments": {
                "parameters": [
                    {
                        "name": "config",
                        "value": "{\n\"input_sources\": {\"input\": \"input\"},\n\"parameters\": {\n\"dataframe_string_column_name\": \"string_data\", \"dataframe_include_source_fields_bool\": true\n}\n}\n"
                    },
                    {
                        "name": "metadata",
                        "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                        "name": "node_type",
                        "value": "transform_string_to_dataframe"
                    },
                    {
                        "name": "dependencies",
                        "value": "[\"input\"]"
                    }
                ]
            },
            "dependencies": [
                "input"
            ]
        }
    ]
    ```

    #### Results:
    ##### output
    |product|price|source|timestamp|
    |---|---|---|---|---|
    |laptop|999|api_1|2024-01-01|
    |mouse|29|api_1|2024-01-01|
    |keyboard|89|api_2|2024-01-02|
    """  # noqa: E501
    # Get parameters with defaults
    dataframe_string_column_name = config.parameters.get(
        "dataframe_string_column_name", "string_data"
    )
    dataframe_mime_type_column_name = config.parameters.get(
        "dataframe_mime_type_column_name", "mime_type"
    )
    dataframe_ignore_errors_bool = config.parameters.get(
        "dataframe_ignore_errors_bool", True
    )
    dataframe_include_source_fields_bool = config.parameters.get(
        "dataframe_include_source_fields_bool", False
    )
    # Set defaults and get a copy of the dataframe
    temp_df: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe.copy(
        deep=True
    )

    processed_dfs = []

    for index, row in temp_df.iterrows():
        data_string = row.get(dataframe_string_column_name)

        if not isinstance(data_string, str):
            error_msg = f"Row {index}: Data in column '{dataframe_string_column_name}' is not a string."
            if dataframe_ignore_errors_bool:
                logger.warning(error_msg + " Skipping row.")
                continue
            else:
                logger.error(error_msg + " Aborting.")
                raise TypeError(error_msg)

        mime_type = row.get(dataframe_mime_type_column_name, None)

        try:
            if mime_type and isinstance(mime_type, str):
                df = _string_to_dataframe_with_mimetype(data_string, mime_type)
            else:
                df = _string_to_dataframe(data_string)

            if df is None or df.empty:
                error_msg = f"Row {index}: Could not parse string into DataFrame."
                if dataframe_ignore_errors_bool:
                    logger.warning(error_msg + " Skipping row.")
                    continue
                else:
                    logger.error(error_msg + " Aborting.")
                    raise ValueError(error_msg)

            if dataframe_include_source_fields_bool:
                # verify columns do not exist in new dataframe
                for col in row.index:
                    if col in df.columns or col == dataframe_string_column_name:
                        error_msg = f"Row {index}: Column '{col}' skipped."
                        if dataframe_ignore_errors_bool:
                            logger.warning(error_msg + " Skipping row.")
                            continue
                        else:
                            logger.error(error_msg + " Aborting.")
                            raise ValueError(error_msg)
                    # Add original row columns to new dataframe
                    df[col] = row[col]

            processed_dfs.append(df)

        except Exception as e:
            error_msg = f"Row {index}: Error processing string - {e}"
            if dataframe_ignore_errors_bool:
                logger.warning(error_msg + " Skipping row.")
                continue
            else:
                logger.error(error_msg + " Aborting.")
                raise

    # Set the output
    if processed_dfs:
        response_df = pd.concat(processed_dfs, ignore_index=True)
    else:
        response_df = pd.DataFrame()  # Return empty DataFrame if no data processed
    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=response_df)},
        metadata=msg.metadata,
    )
