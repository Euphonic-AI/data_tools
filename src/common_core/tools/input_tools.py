"""Tools with only input functionality."""

# standard libraries
from logging import Logger

# third-party libraries
import pandas as pd

# local libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger


@define_tool(
    required_parameters=["uri"],
    category="retrieve",
    display_name="Uris",
    parameter_types={
        "uri": "str",
    },
)
def retrieve_uris(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("retrieve_uris"),
) -> ServiceMessage:
    r"""
    Fetch data from a specified URI and returns it as a ServiceMessage.

    ## Function Description
    This function retrieves data from the URI provided in the 'uri' key of the `config.parameters` dictionary.
    The retrieved data is then packaged into a new ServiceMessage.

    ### Required Parameters:
    - uri: The URI to fetch data from.

    ### Returns:
        ServiceMessage: A new message containing the fetched data in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|

    ### Node Configuration:
    ```json
        [
            {
              "name": "fetch-data",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"parameters\": {\n        \"uri\": \"https://www.example.com/data.csv\"\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "retrieve_uris"
                  }
                ]
              }
            }
          ]
    ```

    ### Results:

    #### output
    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|
    """  # noqa: E501
    return ServiceMessage(
        data={"output": ServiceData.from_uri(config.parameters["uri"])},
        metadata=msg.metadata,
    )


# Generate a Datframe from a config dictionary
@define_tool(
    required_parameters=["dataframe_data_list"],
    category="transform",
    display_name="Generate Dataframe",
    parameter_types={
        "dataframe_data_list": "list",
    },
)
def transform_generate_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_generate_dataframe"),
) -> ServiceMessage:
    r"""
    Generate a DataFrame from the data provided in the 'data' key of the `config.parameters` dictionary.

    ## Function Description
    This function generates a DataFrame from the data provided in the 'data' key of the `config.parameters` dictionary.
    The generated DataFrame is then packaged into a new ServiceMessage.

    ### Required Parameters:
    - dataframe_data_list: The data to generate a DataFrame from.

    ### Returns:
        ServiceMessage: A new message containing the generated DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Node Configuration:
    ```json
        [
            {
              "name": "generate-dataframe",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"parameters\": {\n        \"dataframe_data_list\": {\n            \"email\": [\"john.smith@org009.example.com\", \"sarah.jane@org047.example.com\"]\n            \"name\": \"John Smith\", \"Sarah Jane\"],\n            \"age\": [25, 30]\n            }\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_generate_dataframe"
                  }
                ]
              }
            }
          ]
    ```
    ### Results:
    #### output
    |email|name|age|
    |---|---|---|
    |john.smith@org009.example.com|John Smith|25|
    |sarah.jane@org047.example.com|Sarah Jane|30|
    """  # noqa: E501
    return ServiceMessage(
        data={
            "output": ServiceData(
                uri="about:blank",
                dataframe=pd.DataFrame(config.parameters["dataframe_data_list"]),
            )
        },
        metadata=msg.metadata,
    )
