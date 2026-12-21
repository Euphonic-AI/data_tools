"""Workflow syntax validation tool.

This module provides the validate_workflow_syntax tool for verifying workflow
definitions including their structure, node configurations, and parameter
requirements across different workflow formats (Node-RED, Argo, native).
"""

# Standard Libraries
import json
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
from common_core.tools.tool_utilities import (
    column_exists,
    validate_node_red_workflow,
    validate_argo_workflow,
    validate_native_workflow,
)
from common_core.tools.workflow_conversion import (
    _convert_node_red_to_native,
    _convert_argo_to_native,
    _fetch_node_red_tools,
)


@define_tool(
    required_input_sources=["input"],
    required_parameters=["workflow_column", "workflow_format"],
    optional_parameters=["result_column", "verify_conversions", "include_node_details"],
    category="inspect",
    display_name="Validate Workflow Syntax",
    parameter_types={
        "workflow_column": "str",
        "workflow_format": "str",
        "result_column": "str",
        "verify_conversions": "bool",
        "include_node_details": "bool",
    },
    parameter_enums={
        "workflow_format": ["node-red", "argo", "native"],
    },
)
def validate_workflow_syntax(
    msg: ServiceMessage,
    config: ServiceConfig,
    logger: Logger = get_logger("validate_workflow_syntax"),
) -> ServiceMessage:
    r"""
    Verify the syntax, structure, and node configurations of workflow definitions.

    ## Function Description
    This function validates workflow definitions including their structure, node configurations,
    and parameter requirements. It uses schema-based validation and checks node-level configurations
    against tool requirements.

    ### Required Input Sources:
    - input: DataFrame containing workflow definitions.

    ### Required Parameters:
    - workflow_column: The name of the column containing workflow definitions.
    - workflow_format: The format of the workflows. Valid values: 'node-red', 'argo', 'native'.

    ### Optional Parameters:
    - result_column: The name of the column to store verification results. Default: 'verification_result'.
    - verify_conversions: If true, also verify that workflows can be converted to/from native format. Default: false.
    - include_node_details: If true, include detailed node validation results. Default: false.

    ### Returns:
    ServiceMessage: A new message containing the DataFrame with verification results added.
    The verification results include:
    - valid: Boolean indicating if the workflow syntax is valid
    - errors: List of error objects with 'message' and 'corrective_action' fields
    - warnings: List of warning objects with 'message' and 'corrective_action' fields
    - nodes_count: Number of nodes/tasks in the workflow
    - node_validations: Detailed validation for each node (if include_node_details is true)
    - conversion_errors: Errors during conversion (if verify_conversions is true)

    ## Node Usage Examples:
    ### Example 1: Verify Node-RED workflows with node configuration validation
    #### Input Data:
    ##### workflows.csv
    |workflow_id|workflow_json|
    |-----------|-------------|
    |wf1|'[{"id":"tab1","type":"tab","label":"My Workflow"}...]'|
    |wf2|'[{"id":"tab2","type":"tab","label":"Another WF"}...]'|

    #### Node Configuration:
    ```json
    {
        "name": "verify-workflows",
        "templateRef": {
            "name": "eai-tools",
            "template": "eai-tools"
        },
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": "{\"input_sources\":{\"input\":\"workflows.csv\"},"
                        "\"parameters\":{\"workflow_column\":\"workflow_json\","
                        "\"workflow_format\":\"node-red\",\"verify_conversions\":true,"
                        "\"include_node_details\":true}}"
                },
                {
                    "name": "node_type",
                    "value": "validate_workflow_syntax"
                }
            ]
        }
    }
    ```

    #### Results:
    ##### output
    |workflow_id|workflow_json|verification_result|
    |-----------|-------------|-------------------|
    |wf1|...|{"valid": true, "errors": [], "warnings": [], "nodes_count": 5, ...}|
    |wf2|...|{"valid": false, "errors": [{"message": "Node n1: Missing required parameter 'column_name'", ...}], ...}|

    ### Example 2: Verify Argo workflows
    #### Input Data:
    ##### argo_workflows.csv
    |workflow_name|workflow_yaml|
    |-------------|-------------|
    |data-pipeline|'apiVersion: argoproj.io/v1alpha1\nkind: Workflow...'|

    #### Node Configuration:
    ```json
    {
        "name": "verify-argo-workflows",
        "templateRef": {
            "name": "eai-tools",
            "template": "eai-tools"
        },
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": "{\"input_sources\":{\"input\":\"argo_workflows.csv\"},"
                        "\"parameters\":{\"workflow_column\":\"workflow_yaml\","
                        "\"workflow_format\":\"argo\"}}"
                },
                {
                    "name": "node_type",
                    "value": "validate_workflow_syntax"
                }
            ]
        }
    }
    ```

    #### Results:
    ##### output
    |workflow_name|workflow_yaml|verification_result|
    |-------------|-------------|-------------------|
    |data-pipeline|...|{"valid": true, "errors": [], "warnings": [], "nodes_count": 8}|
    """
    df_input: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe.copy(
        deep=True
    )

    workflow_column = config.parameters.get("workflow_column")
    workflow_format = config.parameters.get("workflow_format")
    result_column = config.parameters.get("result_column", "verification_result")
    verify_conversions = config.parameters.get("verify_conversions", False)
    include_node_details = config.parameters.get("include_node_details", False)

    if not workflow_column or not column_exists(df_input, workflow_column):
        raise ValueError(f"Column '{workflow_column}' does not exist in the dataframe.")

    if workflow_format not in ["node-red", "argo", "native"]:
        raise ValueError(
            f"Invalid workflow_format: {workflow_format}. Must be one of: node-red, argo, native"
        )

    if column_exists(df_input, result_column):
        raise ValueError(f"Column '{result_column}' already exists in the dataframe.")

    available_tools = None
    if workflow_format == "node-red" or verify_conversions:
        available_tools = _fetch_node_red_tools(logger)

    results = []

    for idx, row in df_input.iterrows():
        workflow_text = row[workflow_column]
        result = {}

        try:
            if workflow_format == "node-red":
                workflow_json = json.loads(workflow_text)
                result = validate_node_red_workflow(
                    workflow_json, available_tools or {}
                )

                if verify_conversions and result["valid"]:
                    try:
                        native_wf = _convert_node_red_to_native(
                            workflow_json, available_tools or {}
                        )
                        native_result = validate_native_workflow(native_wf)
                        if not native_result["valid"]:
                            result["conversion_errors"] = native_result["errors"]
                    except Exception as e:
                        result["conversion_errors"] = [
                            {
                                "message": f"Failed to convert to native: {str(e)}",
                                "corrective_action": (
                                    "Check that all node types are valid and the workflow structure is correct."
                                ),
                            }
                        ]

            elif workflow_format == "argo":
                workflow_json = json.loads(workflow_text)
                result = validate_argo_workflow(workflow_json)

                if verify_conversions and result["valid"]:
                    try:
                        native_wf = _convert_argo_to_native(
                            workflow_json, available_tools or {}
                        )
                        native_result = validate_native_workflow(native_wf)
                        if not native_result["valid"]:
                            result["conversion_errors"] = native_result["errors"]
                    except Exception as e:
                        result["conversion_errors"] = [
                            {
                                "message": f"Failed to convert to native: {str(e)}",
                                "corrective_action": (
                                    "Check that all node types are valid and the workflow structure is correct."
                                ),
                            }
                        ]

            elif workflow_format == "native":
                from common_core.data_classes.workflow_classes import EuphonicWorkflow

                # Deserialize from JSON
                workflow_dict = json.loads(workflow_text)
                workflow_obj = EuphonicWorkflow(**workflow_dict)
                result = validate_native_workflow(workflow_obj)

        except json.JSONDecodeError as e:
            result = {
                "format": workflow_format,
                "valid": False,
                "errors": [
                    {
                        "message": f"Invalid JSON: {str(e)}",
                        "corrective_action": (
                            "Ensure the workflow is valid JSON. Check for missing quotes, brackets, or commas."
                        ),
                    }
                ],
                "warnings": [],
                "nodes_count": 0,
                "node_validations": [],
            }
        except Exception as e:
            result = {
                "format": workflow_format,
                "valid": False,
                "errors": [
                    {
                        "message": f"Verification failed: {str(e)}",
                        "corrective_action": (
                            "Check the workflow format and structure. Ensure it matches the expected format."
                        ),
                    }
                ],
                "warnings": [],
                "nodes_count": 0,
                "node_validations": [],
            }

        if not include_node_details and "node_validations" in result:
            del result["node_validations"]

        results.append(json.dumps(result))

    df_input[result_column] = results

    return ServiceMessage(
        metadata=msg.metadata,
        data={
            "output": ServiceData(uri="about:blank", dataframe=df_input),
        },
    )
