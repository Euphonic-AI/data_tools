"""This module contains the export_output_artifacts tool."""

# Standard Libraries
from logging import Logger

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger

# Constants
DEFAULT_OUTPUT_URI = "about:blank"


@define_tool(
    required_input_sources=["input"],
    category="export",
    display_name="Output Artifacts",
)
def export_output_artifacts(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("export_output_artifacts"),
) -> ServiceMessage:
    r"""
    Mark the output artifacts for export.

    ## Function Description
    This function passes the data through to the output.
    Using this function tags the output as an artifact to be exported once the workflow has completed.

    ### Required Input Sources:
    - input: DataFrame to pass through.

    ### Returns:
        ServiceMessage: A new message containing the DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|

    ### Node Configuration:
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
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "export_output_artifacts"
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
    #### output.csv
    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|
    """  # noqa: E501
    logger.debug(f"Exporting artifact with URI: {DEFAULT_OUTPUT_URI}")

    result = ServiceMessage(
        metadata=msg.metadata,
        data={
            "output": ServiceData(
                uri=DEFAULT_OUTPUT_URI,
                dataframe=msg.data[config.input_sources["input"]].dataframe,
            )
        },
    )

    logger.info("Export artifact configured successfully")
    return result
