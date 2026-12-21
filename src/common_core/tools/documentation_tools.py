"""Documentation tools for introspecting and extracting information from registered tools."""

# Native Libraries
import json
from datetime import datetime, timezone
from logging import Logger
from typing import Any, Dict, List

# Third Party Libraries
import pandas as pd

# Local Libraries
import common_core
from common_core.utils.logger_utils import get_logger
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.statistics_tools import define_tool
from common_core.utils.tool_registry import get_all_tools
from common_core.tools.tool_utilities import get_tool_schema
from common_core.tools.tool_docstring_utilities import build_tool_palette_definition


@define_tool(
    optional_parameters=["merge_docstrings"],
    category="retrieve",
    display_name="EAI Tool Docstrings",
    parameter_types={
        "merge_docstrings": "bool",
    },
)
def retrieve_eai_tool_docstrings(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("retrieve_eai_tool_docstrings"),
) -> ServiceMessage:
    r"""
    Read the docstrings of the EAI tools.

    ## Function Description
    This function reads the docstrings of the EAI tools and returns them as a DataFrame.

    The DataFrame contains the following columns:
    - node_type: The type of the EAI tool.
    - docstring: The docstring of the EAI tool.
    OR
    - docstring: The fully concatenated docstrings of the EAI tools.

    ### Required Input Sources:
    - None

    ### Required Parameters:
    - None

    ### Optional Parameters:
    - merge_docstrings: A boolean value that determines whether to merge the docstrings into a single string.
      Default is False.

    ### Returns:
        ServiceMessage: A new message containing the docstrings of the EAI tools in the 'output' key of the `data`
        dictionary as a DataFrame.

    ## Node Usage Examples:
    ### Example 1:
    #### Node Configuration:
    ```json
        [
        {
            "name": "retrieve_eai_tool_docstrings",
            "templateRef": {
            "name": "eai-tools",
            "template": "eai-tools"
            },
            "arguments": {
            "parameters": [
                {
                "name": "config",
                "value": "{\n    \"input_sources\": {},\n    \"parameters\": {}\n}\n"
                },
                {
                "name": "metadata",
                "value": "{{workflow.parameters.metadata}}"
                },
                {
                "name": "node_type",
                "value": "retrieve_eai_tool_docstrings"
                }
            ]
            }
        }
        ]
    ```

    #### Results:
    ##### output
    |node_type|docstring|
    |---|---|
    |retrieve_uris|Fetch data from a specified URI and returns it as a ServiceMessage.|
    |transform_generate_dataframe|Generate a DataFrame from the data provided in the 'data' key of the `config.parameters`...|
    |retrieve_eai_tool_docstrings|Read the docstrings of the EAI tools.|

    ### Example 2:
    #### Node Configuration:
    ```json
        [
        {
            "name": "retrieve_eai_tool_docstrings",
            "templateRef": {
            "name": "eai-tools",
            "template": "eai-tools"
            },
            "arguments": {
            "parameters": [
                {
                "name": "config",
                "value": "{\n\"input_sources\": {},\n\"parameters\": {\n\"merge_docstrings\": true\n}\n}\n"
                },
                {
                "name": "metadata",
                "value": "{{workflow.parameters.metadata}}"
                },
                {
                "name": "node_type",
                "value": "retrieve_eai_tool_docstrings"
                }
            ]
            }
        }
        ]
    ```

    #### Results:
    ##### output
    |docstring|
    |---|
    |# retrieve_uris\n\nFetch data from a specified URI and returns it as a ServiceMessage.\n\n# transform_generate_dataframe...|

    """  # noqa: E501
    # Get all functions from the registry
    functions = get_all_tools().values()

    # Create a DataFrame with the function names and docstrings
    df = pd.DataFrame(
        {
            "node_type": [f.__name__ for f in functions],
            "docstring": [
                f.__doc__ if f.__doc__ is not None else "" for f in functions
            ],
        }
    )

    # Merge the docstrings if specified
    if config.parameters.get("merge_docstrings", False):
        df["docstring"] = "# " + df["node_type"] + "\n\n" + df["docstring"]
        df = pd.DataFrame([{"docstring": "\n\n".join(df["docstring"].to_list())}])

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=df)},
    )


@define_tool(
    optional_parameters=["exclude_internal", "output_format"],
    category="retrieve",
    display_name="Tool Palette Definitions",
    parameter_types={
        "exclude_internal": "bool",
        "output_format": "str",
    },
    parameter_enums={
        "output_format": ["json", "dataframe"],
    },
    internal=True,
)
def retrieve_tool_palette_definitions(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("retrieve_tool_palette_definitions"),
) -> ServiceMessage:
    r"""
    Generate tool palette definitions from registered tools.

    ## Function Description
    This function introspects all registered tools and generates JSON tool
    definitions suitable for a visual DAG/workflow editor's tool palette. The output includes
    tool metadata, input sources, parameters with types, and enum constraints.

    ### Required Input Sources:
    - None

    ### Required Parameters:
    - None

    ### Optional Parameters:
    - exclude_internal: If True (default), exclude tools marked as internal.
    - output_format: Output format - "json" (default) or "dataframe".

    ### Returns:
        ServiceMessage: Tool definitions as JSON string or DataFrame.

    """  # noqa: E501
    exclude_internal = config.parameters.get("exclude_internal", True)
    output_format = config.parameters.get("output_format", "json")

    # Get all registered tools
    tools = get_all_tools()
    tool_definitions: List[Dict[str, Any]] = []

    for tool_name in sorted(tools.keys()):
        schema = get_tool_schema(tool_name)
        if not schema:
            logger.warning(f"Could not get schema for tool: {tool_name}")
            continue

        requirements = schema.get("requirements", {})

        # Skip internal tools if requested
        if exclude_internal and requirements.get("internal", False):
            logger.debug(f"Skipping internal tool: {tool_name}")
            continue

        # Build palette definition
        definition = build_tool_palette_definition(tool_name, schema)
        tool_definitions.append(definition)

    logger.info(f"Generated {len(tool_definitions)} tool definitions")

    # Build full output structure
    output_data = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "Tool Palette Definitions",
        "description": "Tool palette definitions for a workflow editor - Auto-generated",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": common_core.__version__,
        "tool_count": len(tool_definitions),
        "tools": tool_definitions,
    }

    if output_format == "dataframe":
        # Return as DataFrame with one row per tool
        df = pd.DataFrame(tool_definitions)
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )
    else:
        # Return as single-row DataFrame with JSON string
        json_str = json.dumps(output_data, indent=2)
        df = pd.DataFrame([{"tool_definitions": json_str}])
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )
