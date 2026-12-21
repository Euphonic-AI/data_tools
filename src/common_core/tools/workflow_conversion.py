"""Workflow related tools for the common core tools."""

# standard libraries
import uuid
import json
import os
from logging import Logger
from collections.abc import Callable
from typing import Any, Optional, Union

# third party libraries
import pandas as pd

# local libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.data_classes.workflow_classes import (
    EuphonicNode,
    EuphonicConnection,
    EuphonicWorkflow,
)

from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger

from common_core.tools.tool_utilities import (
    column_exists,
    check_column_name,
)


# Support functions
def _fetch_node_red_tools(logger: Logger = get_logger("fetch_node_red_tools")) -> dict:
    """Fetch node red tools from the node red instance."""
    # Get available tools list
    # fetch available tools in node red and verify against common_core tools
    # TODO: consider moving to an external process / file as part of the build step
    from common_core.utils.tool_registry import get_all_tools

    common_core_tools = list(get_all_tools().keys())

    # TODO: Ensure the nr-flows.json file is part of the build process
    with open(
        os.path.join(os.path.dirname(__file__), "../data/nr-flows.json"), "r"
    ) as f:
        data = json.load(f)

    node_red_tools: dict[str, str] = {}
    for node in data:
        if node["type"] == "subflow" and node.get("category", None) != "Foundation":
            # check for node name errors
            if node.get("name", None) is None:
                logger.warning(f"Node {node['id']} has no name. Skipping.")
                continue

            if node["name"] not in common_core_tools:
                logger.warning(f"Tool {node['name']} not found in common_core tools.")
                continue

            node_red_tools[node["id"]] = node["name"]
    # add the inversed tool mapping for easier lookup.
    # this means that both directions are in the same dictionary (id -> name and name -> id)
    node_red_tools.update({v: k for k, v in node_red_tools.items()})

    return node_red_tools


def _generate_node_red_parameter_type(value: Any) -> str:
    """Generate node red type from value."""
    # default to string
    parameter_type = "str"

    if isinstance(value, (str)):
        # check for bool
        if value.lower() in ["true", "false", "True", "False"]:
            parameter_type = "bool"

        # check for int
        try:
            int(value)
            parameter_type = "int"
        except ValueError:
            pass

        # check for json
        try:
            json.loads(value)
            parameter_type = "json"
        except ValueError:
            pass

    elif isinstance(value, (int, float)):
        parameter_type = "int"
    elif isinstance(value, (list, dict)):
        parameter_type = "json"
    else:
        raise ValueError(f"Unknown type {type(value)}")

    return parameter_type


def _fetch_node_red_parameters(node_red_node: dict) -> tuple[dict, dict]:
    """Fetch node red parameters from the node red node."""
    parameters: dict = {}
    input_sources: dict = {}
    for value in node_red_node.get("env", []):
        parameter_name = value.get("name", None)
        if parameter_name is not None and parameter_name not in [
            "NODE_NAME",
            "input_sources",
        ]:
            parameter_type = _generate_node_red_parameter_type(value["value"])
            if parameter_type == "json":
                parameters[parameter_name] = json.loads(value["value"])
            else:
                parameters[value["name"]] = value["value"]
        if parameter_name == "input_sources":
            input_sources = json.loads(value["value"])
    return parameters, input_sources


def _convert_node_red_to_native(
    node_red_workflow: list, available_tools: dict
) -> EuphonicWorkflow:
    """Fetch node red nodes from the workflow."""
    # fetch workflow
    for node_red_node in node_red_workflow:
        if node_red_node["type"] == "tab":
            workflow_id = node_red_node["id"]
            workflow_label = node_red_node["label"]
            workflow_description = node_red_node.get("info", "")
            # Should only be one so stop at first
            break
    workflow = EuphonicWorkflow(
        id=workflow_id,
        label=workflow_label,
        description=workflow_description,
        nodes={},
        connections=set(),
    )

    # fetch nodes
    for node_red_node in node_red_workflow:
        if node_red_node.get("z", None) == workflow.id:
            if "subflow:" in node_red_node["type"]:
                temp_node = {}
                temp_node["id"] = node_red_node["id"]
                temp_node["type"] = available_tools[node_red_node["type"].split(":")[1]]
                temp_node["label"] = node_red_node["name"]
                temp_node["parameters"], temp_node["input_sources"] = (
                    _fetch_node_red_parameters(node_red_node)
                )
                workflow.nodes[temp_node["id"]] = EuphonicNode(**temp_node)

    # fetch connections
    for node_red_node in node_red_workflow:
        if node_red_node.get("z", None) == workflow.id:
            if (
                node_red_node.get("wires", None) is None
                or len(node_red_node["wires"]) == 0
            ):
                print(
                    f"Node '{node_red_node['id']}' named '{node_red_node['name']}' has no wires. Skipping..."
                )
                continue
            for connection in node_red_node["wires"][0]:
                temp_connection = {}
                temp_connection["source_node"] = node_red_node["id"]
                temp_connection["target_node"] = connection
                if (
                    temp_connection["source_node"] in workflow.nodes
                    and temp_connection["target_node"] in workflow.nodes
                ):
                    workflow.connections.add(EuphonicConnection(**temp_connection))
    return workflow


def _fetch_root_nodes(workflow: EuphonicWorkflow) -> list:
    return list(
        set(
            [
                node.id
                for node in workflow.nodes.values()
                if node.id
                not in [connection.target_node for connection in workflow.connections]
            ]
        )
    )


def _calculate_node_positions(workflow: EuphonicWorkflow) -> dict:
    """Calculate the position of the node in the workflow."""
    node_positions: dict[str, tuple] = {}
    MAX_DEPTH: int = 32

    # fetch root nodes
    for node_id in _fetch_root_nodes(workflow):
        node_positions[node_id] = (1, 1)

    # calculate node depths
    temp_node_positions: dict[str, tuple] = {}
    for level in range(2, MAX_DEPTH):
        temp_node_positions = node_positions.copy()
        for node_id in node_positions.keys():
            if node_positions[node_id][0] == level - 1:
                for connection in workflow.connections:
                    if connection.source_node == node_id:
                        temp_node_positions[connection.target_node] = (level, 1)
        node_positions = temp_node_positions

    # calculate node sequences
    temp_node_positions_list: list[str] = []
    for level in range(1, MAX_DEPTH):
        # fetch all nodes with a depth of level
        temp_node_positions_list = []
        for node_id in node_positions.keys():
            if node_positions[node_id][0] == level:
                temp_node_positions_list.append(node_id)
        # calculate node sequences
        for node_id in temp_node_positions_list:
            node_positions[node_id] = (
                node_positions[node_id][0],
                temp_node_positions_list.index(node_id) + 1,
            )

    return node_positions


def _from_native_to_node_red(workflow: EuphonicWorkflow, available_tools: dict) -> str:
    """Convert a native workflow to node red."""
    node_red_workflow = []
    temp_node: dict[str, Any] = {}

    # Add workflow tab
    temp_node = {
        "id": workflow.id,
        "type": "tab",
        "label": workflow.label,
        "disabled": False,
        "info": "",
        "env": [
            {"name": "WORKFLOW_ID", "value": workflow.id, "type": "str"},
        ],
    }
    node_red_workflow.append(temp_node)

    # calculate node positions into a lookup dictionary
    node_position = _calculate_node_positions(workflow)

    # Add tool nodes
    for node_id, node in workflow.nodes.items():
        node_depth, node_sequence = node_position.get(node_id, (0, []))

        temp_wires = [
            connection.target_node
            for connection in workflow.connections
            if connection.source_node == node.id
        ]
        temp_connections = max(
            1,
            len(
                [
                    connection.source_node
                    for connection in workflow.connections
                    if connection.target_node == node.id
                ]
            ),
        )

        # check if the node type is available in the tools
        if node.type not in available_tools:
            raise ValueError(
                f"Node type '{node.type}' not found in available tools. This tool not supported in Node-RED conversion."
            )

        temp_node = {
            "id": node.id,
            "type": f"subflow:{available_tools[node.type]}",
            "x": str(node_depth * 250 + 100),
            "y": str(node_sequence * 75 + 100),
            "z": workflow.id,
            "name": node.label,
            "env": [
                {
                    "name": "input_sources",
                    "value": json.dumps(node.input_sources),
                    "type": "json",
                },
                {"name": "NODE_NAME", "value": node.label, "type": "str"},
                {
                    "name": "EXPECTED_CONNECTIONS",
                    "value": str(temp_connections),
                    "type": "str",
                },
            ],
            "wires": [temp_wires],
        }
        for parameter in node.parameters:
            temp_parameter = {
                "name": parameter,
                "type": _generate_node_red_parameter_type(node.parameters[parameter]),
            }
            if temp_parameter["type"] == "json":
                temp_parameter["value"] = json.dumps(node.parameters[parameter])
            else:
                temp_parameter["value"] = node.parameters[parameter]
            temp_node["env"].append(temp_parameter)
        node_red_workflow.append(temp_node)

    # Add special nodes
    # Add inject node for workflow start
    # Anchor any node that does not have an input to the inject node
    temp_node = {
        "id": str(uuid.uuid4()),
        "type": "inject",
        "z": workflow.id,
        "name": "Start",
        "props": [{"p": "payload"}, {"p": "topic", "vt": "str"}],
        "repeat": "",
        "crontab": "",
        "once": False,
        "onceDelay": 0.1,
        "topic": "",
        "payload": '{"metadata":{"global":{"event_data":"\'XXXX-XXXX\'"}}}',
        "payloadType": "json",
        "x": "100",
        "y": "100",
        "wires": [_fetch_root_nodes(workflow)],
    }
    node_red_workflow.append(temp_node)
    return json.dumps(node_red_workflow)


def _fetch_node_id_by_name(workflow: EuphonicWorkflow, node_name: str) -> Optional[str]:
    """Fetch node uuid from the workflow."""
    for node in workflow.nodes.values():
        if node.label == node_name:
            return node.id
    return None


def _fetch_node_name_by_id(workflow: EuphonicWorkflow, node_id: str) -> Optional[str]:
    """Fetch node name from the workflow."""
    for node in workflow.nodes.values():
        if node.id == node_id:
            return node.label
    return None


def _convert_argo_input_sources_to_native(
    input_sources: dict[str, str],
) -> dict[str, str]:
    """Convert argo input sources to native input sources."""
    temp_input_sources = {}
    for key, value in input_sources.items():
        temp_input_sources[key] = value
    return temp_input_sources


def _convert_argo_to_native(
    argo_workflow: dict, available_tools: dict
) -> EuphonicWorkflow:
    """Fetch argo workflow nodes from the workflow."""
    # fetch workflow
    workflow_id = str(uuid.uuid4())
    workflow_label = argo_workflow["metadata"].get(
        "name", argo_workflow["metadata"].get("generateName", "")
    )
    workflow_description = (
        argo_workflow["metadata"].get("annotations", {}).get("description", "")
    )
    workflow = EuphonicWorkflow(
        id=workflow_id,
        label=workflow_label,
        description=workflow_description,
        nodes={},
        connections=set(),
    )

    # fetch nodes
    temp_node: dict[str, Any] = {}
    for node in argo_workflow["spec"]["templates"]:
        if node["name"] == "main":
            if node.get("dag", None) is not None:
                for task in node["dag"]["tasks"]:
                    temp_args = {
                        parameter.get("name", ""): parameter.get("value", "")
                        for parameter in task["arguments"]["parameters"]
                    }
                    temp_config = json.loads(temp_args.get("config", {}))
                    temp_node = {}
                    temp_node["id"] = str(uuid.uuid4().hex)
                    temp_node["label"] = task["name"]
                    temp_node["type"] = temp_args.get("node_type", "")
                    temp_node["parameters"] = temp_config.get("parameters", {})
                    temp_node["input_sources"] = _convert_argo_input_sources_to_native(
                        temp_config.get("input_sources", {})
                    )
                    workflow.nodes[temp_node["id"]] = EuphonicNode(**temp_node)

    # fetch connections
    temp_connection: dict[str, str] = {}
    for node in argo_workflow["spec"]["templates"]:
        if node["name"] == "main":
            if node.get("dag", None) is not None:
                for task in node["dag"]["tasks"]:
                    for dependency in task.get("dependencies", []):
                        temp_connection = {}
                        temp_source_node = _fetch_node_id_by_name(workflow, dependency)
                        temp_target_node = _fetch_node_id_by_name(
                            workflow, task["name"]
                        )
                        if temp_source_node is None or temp_target_node is None:
                            continue
                        temp_connection["source_node"] = temp_source_node
                        temp_connection["target_node"] = temp_target_node

                        if (
                            temp_connection["source_node"] in workflow.nodes
                            and temp_connection["target_node"] in workflow.nodes
                        ):
                            workflow.connections.add(
                                EuphonicConnection(**temp_connection)
                            )

    return workflow


def _convert_native_input_sources_to_argo(input_sources: dict) -> dict:
    """Convert native input sources to argo input sources."""
    temp_input_sources = {}
    for key, value in input_sources.items():
        temp_input_sources[key] = value
    return temp_input_sources


def _from_native_to_argo(workflow: EuphonicWorkflow, available_tools: dict) -> str:
    """Convert a native workflow to argo workflow."""
    # fetch nodes
    # TODO: Add check for node type in available tools
    task_nodes: list[dict] = []
    temp_node: dict[str, Any] = {}
    for node_id, node in workflow.nodes.items():
        temp_node = {}
        temp_node["name"] = node.label
        if node.type != "export_output_artifacts":
            temp_node["templateRef"] = {"name": "eai-tools", "template": "eai-tools"}
        else:
            temp_node["templateRef"] = {"name": "eai-views", "template": "eai-report"}
        temp_node["arguments"] = {
            "parameters": [
                {
                    "name": "config",
                    "value": json.dumps(
                        {
                            "parameters": node.parameters,
                            "input_sources": _convert_native_input_sources_to_argo(
                                node.input_sources
                            ),
                        }
                    ),
                },
                {"name": "node_type", "value": node.type},
                {
                    "name": "dependencies",
                    "value": json.dumps(
                        [
                            _fetch_node_name_by_id(workflow, dependency.source_node)
                            for dependency in workflow.connections
                            if dependency.target_node == node.id
                        ]
                    ),
                },
            ]
        }
        temp_node["dependencies"] = [
            _fetch_node_name_by_id(workflow, dependency.source_node)
            for dependency in workflow.connections
            if dependency.target_node == node.id
        ]

        task_nodes.append(temp_node)

    argo_workflow: dict = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {
            "generateName": workflow.label,
            "annotations": {
                "description": workflow.description,
            },
        },
        "spec": {
            "onExit": "display-debug",
            "ttlStrategy": {"secondsAfterCompletion": 86400},
            "imagePullSecrets": [{"name": "github-argo"}],
            "arguments": {
                "parameters": [
                    {
                        "name": "base-image",
                        "value": "example.com/common_core",
                    },
                    {"name": "config", "value": "{}"},
                    {"name": "metadata", "value": "{}"},
                    {"name": "logging_level", "value": "INFO"},
                ]
            },
            "volumeClaimTemplates": [
                {
                    "metadata": {"name": "workdir"},
                    "spec": {
                        "accessModes": ["ReadWriteOnce"],
                        "resources": {"requests": {"storage": "1Gi"}},
                    },
                }
            ],
            "entrypoint": "main",
            "templates": [
                {
                    "name": "display-debug",
                    "dag": {
                        "tasks": [
                            {
                                "name": "display-debug",
                                "templateRef": {
                                    "name": "eai-views",
                                    "template": "eai-debug",
                                },
                            }
                        ]
                    },
                },
                {"name": "main", "dag": {"tasks": task_nodes}},
            ],
        },
    }

    return json.dumps(argo_workflow)


@define_tool(
    required_input_sources=["input"],
    optional_input_sources=[],
    required_parameters=[
        "workflow_from_format",
        "workflow_to_format",
        "dataframe_workflow_column_name",
        "dataframe_workflow_response_column_name",
    ],
    optional_parameters=[],
    category="transform",
    display_name="Workflow Format",
    parameter_types={
        "workflow_from_format": "str",
        "workflow_to_format": "str",
        "dataframe_workflow_column_name": "str",
        "dataframe_workflow_response_column_name": "str",
    },
    parameter_enums={
        "workflow_from_format": ["node-red", "argo"],
        "workflow_to_format": ["node-red", "argo"],
    },
)
def transform_workflow_format(
    msg: ServiceMessage,
    config: ServiceConfig,
    logger: Logger = get_logger("transform_node_red_workflows_argo"),
) -> ServiceMessage:
    r"""
    Convert workflow definitions between different formats within a DataFrame.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary. It reads workflow definitions from a specified column, converts them from one format to another,
    and writes the converted workflows to a new column in the DataFrame.

    ### Required Input Sources:
    - input: DataFrame containing workflow definitions.

    ### Required Parameters:
    - workflow_from_format: The original format of the workflow definitions.
        Valid values are: 'node-red', 'argo'.
        - 'node-red':  Workflows are in Node-RED JSON format.
        - 'argo': Workflows are in Argo JSON format.
    - workflow_to_format: The target format for the workflow definitions.
        Valid values are: 'node-red', 'argo'.
        - 'node-red':  Workflows will be converted to Node-RED JSON format.
        - 'argo': Workflows will be converted to Argo JSON format.
    - dataframe_workflow_column_name: The name of the column in the DataFrame that contains the workflow definitions
      to be converted.
    - dataframe_workflow_response_column_name: The name of the new column in the DataFrame where the converted
      workflow definitions will be written.

    ### Returns:
    ServiceMessage: A new message containing the modified DataFrame. The DataFrame includes a new column
      (specified by 'dataframe_workflow_response_column_name') containing the converted workflow definitions.
      The original workflow definitions column is unchanged.

    ## Node Usage Examples:
    ### Example 1: Convert Node-RED workflows to Argo workflows.
    #### Input Data:
    ##### workflows
    |id|workflow_node_red|data|
    |---|---|---|
    |1|'[{"id":"n1","type":"inject","name":"inject","...|{"key": "value"}|
    |2|'[{"id":"n3","type":"http request","name":"get...|{"key": "value2"}|

    #### Node Configuration:
    ```json
    [
      {
        "name": "convert-workflows",
        "templateRef": {
          "name": "eai-tools",
          "template": "eai-tools"
        },
        "arguments": {
          "parameters": [
            {
              "name": "config",
              "value": "{\n  \"input_sources\": {\"input\": \"workflows\"},\n  \"parameters\": {\n    \"workflow_from_format\": \"node-red\",\n    \"workflow_to_format\": \"argo\",\n    \"dataframe_workflow_column_name\": \"workflow_node_red\",\n    \"dataframe_workflow_response_column_name\": \"workflow_argo\"\n  }\n}\n"
            },
            {
              "name": "metadata",
              "value": "{{workflow.parameters.metadata}}"
            },
            {
              "name": "node_type",
              "value": "transform_workflow_format"
            },
            {
              "name": "dependencies",
              "value": "[]"
            }
          ]
        },
        "dependencies": []
      }
    ]
    ```

    #### Results:
    ##### output
    |id|workflow_node_red|data|workflow_argo|
    |---|---|---|---|
    |1|...|{"key": "value"}|'apiVersion: argoproj.io/v1alpha1\nkind: Workflow...|
    |2|...|{"key": "value2"}|'apiVersion: argoproj.io/v1alpha1\nkind: Workflow...|
    """  # noqa: E501
    df_input: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe.copy(
        deep=True
    )
    dataframe_workflow_column_name: str = config.parameters.get(
        "dataframe_workflow_column_name", ""
    )
    dataframe_workflow_response_column_name: str = config.parameters.get(
        "dataframe_workflow_response_column_name", ""
    )
    workflow_from_format: str = config.parameters.get("workflow_from_format", "")
    workflow_to_format: str = config.parameters.get("workflow_to_format", "")

    # check if the config parameters are valid
    if workflow_from_format not in ["node-red", "argo"]:
        raise ValueError(
            f"workflow_from_format must be one of ['node-red', 'argo'], got {workflow_from_format}"
        )
    if workflow_to_format not in ["node-red", "argo"]:
        raise ValueError(
            f"workflow_to_format must be one of ['node-red', 'argo'], got {workflow_to_format}"
        )
    if dataframe_workflow_column_name == "":
        raise ValueError("dataframe_workflow_column_name must be set.")
    if dataframe_workflow_response_column_name == "":
        raise ValueError("dataframe_workflow_response_column_name must be set.")

    # Check if the request column exists in the dataframe
    if not column_exists(df_input, dataframe_workflow_column_name):
        raise ValueError(
            f"Column '{dataframe_workflow_column_name}' does not exist in the dataframe."
        )
    if column_exists(df_input, dataframe_workflow_response_column_name):
        raise ValueError(
            f"Column '{dataframe_workflow_response_column_name}' already exists in the dataframe."
        )

    # temporary internal column for native format
    native_workflow_column_name = str(uuid.uuid4().hex)

    available_tools = _fetch_node_red_tools()
    logger.debug(f"Available tools: {available_tools}")

    def _passthrough_conversion(x: Any, available_tools: dict) -> Any:
        return x

    from_conversion_function: Callable = _passthrough_conversion
    to_conversion_function: Callable = _passthrough_conversion

    if workflow_from_format == "node-red":
        from_conversion_function = _convert_node_red_to_native
    if workflow_from_format == "argo":
        from_conversion_function = _convert_argo_to_native

    if workflow_to_format == "node-red":
        to_conversion_function = _from_native_to_node_red
    if workflow_to_format == "argo":
        to_conversion_function = _from_native_to_argo

    if (
        from_conversion_function == _passthrough_conversion
        or to_conversion_function == _passthrough_conversion
    ):
        raise ValueError(
            f"Conversion from {workflow_from_format} to {workflow_to_format} is not supported."
        )

    # convert all workflows in the dataframe to native format
    df_input[native_workflow_column_name] = df_input[
        dataframe_workflow_column_name
    ].apply(lambda x: from_conversion_function(json.loads(x), available_tools))

    # convert all workflows in the dataframe to the target format
    df_input[dataframe_workflow_response_column_name] = df_input[
        native_workflow_column_name
    ].apply(lambda x: to_conversion_function(x, available_tools))

    output_df = df_input.drop(columns=[native_workflow_column_name])
    output_df.reset_index(drop=True, inplace=True)
    return ServiceMessage(
        metadata=msg.metadata,
        data={
            "output": ServiceData(uri="about:blank", dataframe=output_df),
        },
    )
