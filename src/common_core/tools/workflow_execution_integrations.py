"""Tools for executing workflows and working with workflow artifacts."""

from io import BytesIO
from logging import Logger
import traceback
import pandas as pd
from pathlib import Path
import ast
import uuid

from common_core.global_config.settings import get_settings_value
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.interfaces.object_store.local_object_store import LocalObjectStore
from common_core.tools.tool_decorator import define_tool
from common_core.tools.tool_utilities import column_exists
from common_core.utils.logger_utils import get_logger
from common_core.utils.workflow_utils import Workflow, load_workflow_string
from common_core.realtime_engine.component import (
    NODE_STATUS,
    async_run_workflow,
    save_workflow_artifact,
)
from common_core.tools.tool_utilities import str_to_bool
from common_core.utils.datetime_utils import get_now_iso
from common_core.utils.parquet_serialization import load_dataframe_from_parquet


def _make_nodes_error_df(
    workflow_name: str, error_message: str, error_type: str = "workflow-error"
) -> pd.DataFrame:
    """Create a standardized error node DataFrame.

    Args:
        workflow_name: Name of the workflow
        error_message: Error message to include
        error_type: Type of error (e.g., 'workflow-validation-error', 'workflow-execution-error')
    """
    startedAt = get_now_iso()
    finishedAt = startedAt
    return pd.DataFrame(
        [
            {
                "workflowName": workflow_name,
                "name": error_type,
                "nodeId": error_type,
                "nodeType": "error",
                "phase": NODE_STATUS.ERROR.value,
                "startedAt": startedAt,
                "finishedAt": finishedAt,
                "artifacts": [],
                "artifactBucketId": "",
                "execution_log": error_message,
            }
        ]
    )


def _make_workflow_error_entry(
    workflow_name: str, phase: str = "Errored", artifact_bucket_id: str = ""
) -> dict:
    """Create a standardized workflow error entry.

    Args:
        workflow_name: Name of the workflow
        phase: Phase of the workflow (e.g., 'Errored')
        artifact_bucket_id: ID of the artifact bucket (empty for errors)
    """
    timestamp = get_now_iso()
    return {
        "name": workflow_name,
        "phase": phase,
        "startedAt": timestamp,
        "finishedAt": timestamp,
        "artifactBucketId": artifact_bucket_id,
    }


@define_tool(
    required_input_sources=["workflow_input"],
    optional_input_sources=["input"],
    optional_parameters=["workflow_format", "ignore_errors"],
    category="execute",
    display_name="Local Workflows",
    parameter_types={
        "workflow_format": "str",
        "ignore_errors": "bool",
    },
    parameter_enums={
        "workflow_format": ["node-red", "argo", "native"],
    },
)
def execute_local_workflows(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("execute_local_workflows"),
) -> ServiceMessage:
    r"""
    Execute a workflow locally.

    ## Function Description
    This function executes a workflow locally. It expects an input DataFrame with columns
    `workflowName`, `workflowYaml`.
    It iterates through the rows of the DataFrame, fetches the workflowYaml for each row's workflowName, and
    runs the workflow locally to produce the resulting artifacts from each node.
    The function also includes error handling for cases where the required input columns are missing or when the
    workflow execution fails.

    ### Required Input Sources:
    - workflow_input: DataFrame containing `workflowName`, `workflowYaml` columns.

    ### Optional Input Sources:
    - input: DataFrame containing the input data for the workflow execution. This input
             will be made available to any node in the workflow which consumes it.

    ### Optional Parameters:
    - workflow_format: The format of the workflow text. Default is 'yaml', also accepts 'json'.
    - workflow_column: The name of the column in the input DataFrame containing the workflow text. Default is 'workflowYaml'.
    - ignore_errors: Boolean indicating whether to continue execution when errors occur. Default is True.
      When set to True, workflow validation errors will result in a single fake node with error status,
      and node execution errors will be captured in the node's status rather than stopping execution.
      When set to False, any errors will result in an exception being raised.

    ### Returns:
        ServiceMessage: A new message containing the submitted workflows in the 'output' key of the `data` dictionary.
        The output DataFrame contains columns `workflowName`, `response_status`, and `response`.
        It also includes artifactBucketId which is the name of the bucket where the artifacts have been saved to in the object store.

        The nodes DataFrame includes an `execution_log` column that:
        - Contains the execution log and error message string when a workflow or node fails and `ignore_errors` is True
        - Is empty (typically an empty string, but may be None or NaN depending on context) for successful nodes or when there are no errors
        - Allows tracking which specific workflows or nodes encountered errors during execution

    ## Node Usage Example:
    ### Input Data:
    #### select-workflow-submit.output
    |workflowName|workflowYaml|
    |------------|------------|
    |my-workflow|'apiVersion: argoproj.io/v1alpha1\nkind: Workflow ...'|

    ### Node Configuration:
    ```json
        [
            {
              "name": "submit-workflow",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\":{\"input\":\"select-workflow-submit.output\"},\n\"parameters\":{\"workflow_column\":\"workflowYaml\", \"workflow_format\":\"yaml\"}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "execute_argo_workflows"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-workflow-submit\"]"
                  }
                ]
              },
              "dependencies": [
                "select-workflow-submit"
              ]
            }
          ]
    ```
    ### Results:
    #### workflows
    | name | phase | startedAt | finishedAt | artifactBucketId |
    |------|-------|-----------|------------|------------------|
    | wf1  | Succeeded | 2022-01-01T00:00:00Z | 2022-01-01T00:01:00Z | my-workflow-bucket |

    #### nodes
    | workflowName | name | nodeId | nodeType | phase | startedAt | finishedAt | artifacts | artifactBucketId | execution_log |
    |--------------|------|--------|----------|-------|-----------|------------|-----------|------------------|---------------|
    | wf1 | node1 | 1 | transform_generate_dataframe | Succeeded | 2022-01-01T00:00:00Z | 2022-01-01T00:01:00Z | [art1, art2] | my-bucket-id | |
    | wf1 | node2 | 2 | export_output_artifacts | Running | 2022-01-01T00:00:00Z | None | [report] | my-bucket-id | |
    | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
    """  # noqa: E501
    # Extract configuration parameters
    workflow_source_df: pd.DataFrame = msg.data[
        config.input_sources["workflow_input"]
    ].dataframe
    workflow_format = config.parameters.get("workflow_format", "yaml")
    workflow_column = config.parameters.get("workflow_column", "workflowYaml")
    ignore_errors = str_to_bool(config.parameters.get("ignore_errors"), True)

    # Validate input DataFrame
    if workflow_column not in workflow_source_df.columns:
        raise ValueError(
            f"workflow_column '{workflow_column}' not found in the input dataframe."
        )

    # Initialize object store
    local_object_store_dir: str = config.execution_config.get(
        "local_object_store_dir", get_settings_value("local_object_store_dir")
    )
    local_object_store = LocalObjectStore(local_object_store_dir)

    # Initialize output DataFrames
    workflow_output_df = pd.DataFrame(
        columns=["name", "phase", "startedAt", "finishedAt", "artifactBucketId"]
    )
    nodes_df = pd.DataFrame(
        columns=[
            "workflowName",
            "name",
            "nodeId",
            "nodeType",
            "phase",
            "startedAt",
            "finishedAt",
            "artifacts",
            "artifactBucketId",
            "execution_log",
        ]
    )

    # Prepare data for workflow execution (excluding workflow_input)
    data = {
        k: msg.data[v]
        for k, v in config.input_sources.items()
        if k != "workflow_input" and v in msg.data.keys()
    }
    realtime_svc_msg = ServiceMessage(data=data, metadata=msg.metadata)

    logger.info("Running workflows")

    # VALIDATION PHASE: Validate all workflows first
    validated_workflows = {}
    for idx, row in workflow_source_df.iterrows():
        logger.info(f"Validating workflow {idx}: {row['workflowName']}")
        workflow_name = row["workflowName"]
        workflow_text = row[workflow_column]
        logger.debug(f"Workflow text: {workflow_text}")

        workflow_state = {
            "workflow_name": workflow_name,
            "workflow_obj": None,
            "error_message": None,
            "error_type": None,
        }

        # Try to load/parse the workflow
        try:
            workflow_state["workflow_obj"] = load_workflow_string(
                workflow_text, format=workflow_format
            )
        except Exception as e:
            stack_trace = traceback.format_exc()
            workflow_state["error_message"] = (
                f"Error loading workflow '{workflow_name}': {str(e)}\n\nStack trace:\n{stack_trace}"
            )
            workflow_state["error_type"] = "workflow-validation-error"
            logger.error(workflow_state["error_message"])
            if not ignore_errors:
                logger.debug("ignore_errors is False, raising exception")
                raise e

        validated_workflows[idx] = workflow_state

    # EXECUTION PHASE: Execute validated workflows and handle errors
    for idx, workflow_state in validated_workflows.items():
        workflow_name = workflow_state["workflow_name"]
        workflow_obj = workflow_state["workflow_obj"]
        error_message = workflow_state["error_message"]
        error_type = workflow_state["error_type"]

        # Skip execution if validation failed
        if error_message:
            logger.info(
                f"Skipping execution of workflow {workflow_name} due to validation error"
            )
            # Add workflow entry with Errored status
            workflow_output_df = pd.concat(
                [
                    workflow_output_df,
                    pd.DataFrame([_make_workflow_error_entry(workflow_name)]),
                ],
                ignore_index=True,
            )
            # Add error node
            nodes_df = pd.concat(
                [
                    nodes_df,
                    _make_nodes_error_df(workflow_name, error_message, error_type),
                ],
                ignore_index=True,
            )
            continue

        # Execute the validated workflow
        logger.info(f"Running workflow {idx}: {workflow_name}")
        workflow_run_id = str(uuid.uuid4())
        workflow_run_state = pd.DataFrame(
            columns=["name", "status", "node_type", "artifacts"]
        )
        startedAt = get_now_iso()
        phase = "Succeeded"
        execution_error = None

        try:
            # Pre-save input data to object store so workflow nodes can access it
            # This is necessary because run_workflow clears svc_msg.data after root nodes start
            logger.debug(
                f"Pre-saving input data to object store for workflow {workflow_name} with run_id {workflow_run_id}"
            )
            # Extract global metadata to preserve in input artifacts
            global_metadata = (
                realtime_svc_msg.metadata.get("global", {})
                if realtime_svc_msg.metadata
                else {}
            )
            for input_name, svc_data in realtime_svc_msg.data.items():
                # Determine output URI with .parquet extension
                output_uri = (
                    input_name
                    if input_name.endswith(".parquet")
                    else f"{input_name}.parquet"
                )
                # Use centralized save function for type and metadata preservation
                save_workflow_artifact(
                    workflow_run_id,
                    output_uri,
                    svc_data,
                    local_object_store,
                    global_metadata,
                )

            workflow_run_id, workflow_run_state = async_run_workflow(
                workflow_obj, realtime_svc_msg, local_object_store, workflow_run_id
            )
        except Exception as e:
            stack_trace = traceback.format_exc()
            execution_error = f"Error running workflow '{workflow_name}': {str(e)}\n\nStack trace:\n{stack_trace}"
            logger.error(execution_error)
            if not ignore_errors:
                logger.debug("ignore_errors is False, raising exception")
                raise e
            phase = "Errored"

        finishedAt = get_now_iso()

        # Handle execution errors
        if execution_error:
            # Add workflow entry with Errored status
            # Use workflow object's generateName if available
            workflow_display_name = workflow_obj.metadata.generateName
            workflow_output_df = pd.concat(
                [
                    workflow_output_df,
                    pd.DataFrame([_make_workflow_error_entry(workflow_display_name)]),
                ],
                ignore_index=True,
            )
            # Add error node
            nodes_df = pd.concat(
                [
                    nodes_df,
                    _make_nodes_error_df(
                        workflow_name, execution_error, "workflow-execution-error"
                    ),
                ],
                ignore_index=True,
            )
            continue

        # Check for errors in node execution
        errored_idx = workflow_run_state["status"] == NODE_STATUS.ERROR.value
        if errored_idx.any():
            errored_node_names = workflow_run_state[errored_idx]["name"].to_list()
            logger.error(f"Errors in one or more nodes: {errored_node_names}")

        # Add successful workflow output entry
        workflow_output_df = pd.concat(
            [
                workflow_output_df,
                pd.DataFrame(
                    [
                        {
                            "name": workflow_obj.metadata.generateName,
                            "phase": phase,
                            "startedAt": startedAt,
                            "finishedAt": finishedAt,
                            "artifactBucketId": workflow_run_id,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

        # Add nodes from workflow execution
        for row in workflow_run_state.itertuples():
            node_data = {
                "workflowName": workflow_name,
                "name": row.name,
                "nodeId": row.name,
                "nodeType": row.node_type,
                "phase": row.status,
                "startedAt": getattr(row, "started_at", None) or startedAt,
                "finishedAt": getattr(row, "finished_at", None) or finishedAt,
                "artifacts": row.artifacts,
                "artifactBucketId": workflow_run_id,
                "execution_log": getattr(row, "execution_log", None),
            }
            nodes_df = pd.concat(
                [
                    nodes_df,
                    pd.DataFrame([node_data]),
                ],
                ignore_index=True,
            )
        logger.info(f"Workflow {workflow_name} complete")
    logger.info("All workflows complete")
    return ServiceMessage(
        metadata=msg.metadata,
        data={
            "workflows": ServiceData(uri="url", dataframe=workflow_output_df),
            "nodes": ServiceData(uri="url", dataframe=nodes_df),
        },
    )


@define_tool(
    required_input_sources=["input"],
    optional_parameters=["include_metadata", "row_limit"],
    category="retrieve",
    display_name="Local Workflow Artifacts",
    parameter_types={
        "include_metadata": "bool",
        "row_limit": "int",
    },
)
def retrieve_local_workflow_artifacts(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("retrieve_local_workflow_artifacts"),
) -> ServiceMessage:
    r"""
        Retrieve an set of artifact from a workflow in an Argo server.

        ## Function Description
        This function retrieves artifacts from a workflow in an Argo server. It expects an input DataFrame with columns
        `workflowName`, `nodeId`, and `artifacts`.
        It iterates through the rows of the DataFrame, fetches artifacts for each row's workflowName, nodeId, and artifacts
        list, and stores them in a new DataFrame.
        The function also includes error handling for cases where the required input columns are missing or when the
        artifact retrieval fails.

        ### Required Input Sources:
        - input: DataFrame containing `workflowName`, `nodeId`, and `artifacts` columns.

        ### Optional Parameters:
        - include_metadata (bool): If True (default), adds metadata columns (workflowName, nodeId, nodeType,
          artifactName, response_status) to the output DataFrame. If False, only artifact data is returned.
          When True and conflicts occur, existing data columns are renamed with '_data' suffix.

        - row_limit (int, optional): Maximum number of rows to return per artifact.
          When None, returns all rows. When 0, returns empty DataFrame. When > 0, limits each
          artifact to this many rows. Default: None.

        ### Returns:
            ServiceMessage: A new message containing the retrieved artifacts in the 'output' key of the `data` dictionary.
            The output DataFrame contains columns `workflowName`, `nodeId`, `artifactName`, `response_status`, and the
            artifact data itself.
            **Note:** The artifact data columns will be dependent on the type of artifact retrieved.

        ## Node Usage Example:
        ### Input Data:
        #### select-workflow-artifacts.output
        |workflowName|artifactBucketId|nodeId|nodeType|artifacts|
        |------------|----------------|------|--------|---------|
        |my-workflow | my-bucket-id   | 1    | transform_generate_dataframe |['result', 'logs.log']|
        |my-workflow | my-bucket-id   | 2    | export_output_artifacts |['report']|

        ### Node Configuration:
        ```json
    [
                {
                    "name": "get-workflow-artifacts",
                    "templateRef": {
                    "name": "eai-tools",
                    "template": "eai-tools"
                    },
                    "arguments": {
                    "parameters": [
                        {
                        "name": "config",
                        "value": "{\n\"input_sources\": {\"input\": \"select-workflow-artifacts.output\"},\n\"parameters\": {}\n}\n"
                        },
                        {
                        "name": "metadata",
                        "value": "{{workflow.parameters.metadata}}"
                        },
                        {
                        "name": "node_type",
                        "value": "retrieve_argo_workflow_artifacts"
                        },
                        {
                        "name": "dependencies",
                        "value": "[\"select-workflow-artifacts\"]"
                        }
                    ]
                    },
                    "dependencies": [
                    "select-workflow-artifacts"
                    ]
                }
                ]
        ```
        ### Results:
        #### output
        | workflowName | nodeId | nodeType | artifactName | response_status | ... |
        |--------------|--------|----------|--------------|-----------------|-----|
        | my-workflow | 1 | transform_generate_dataframe | result | 200 | ... |
        | my-workflow | 1 | transform_generate_dataframe | logs.log | 200 | ... |
        | my-workflow | 2 | export_output_artifacts | report | 200 | ... |
    """  # noqa: E501
    input_df: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe

    row_limit = config.parameters.get("row_limit")
    include_metadata = config.parameters.get("include_metadata", True)

    for column in [
        "workflowName",
        "artifactBucketId",
        "nodeId",
        "nodeType",
        "artifacts",
    ]:
        if column_exists(input_df, column) is False:
            raise ValueError(f"Column '{column}' not found in the input dataframe.")

    # Initialize output DataFrame with metadata columns only if include_metadata is True
    if include_metadata:
        output_df = pd.DataFrame(
            columns=[
                "workflowName",
                "nodeId",
                "nodeType",
                "artifactName",
                "response_status",
            ]
        )
    else:
        output_df = pd.DataFrame()

    local_object_store_dir: str = config.execution_config.get(
        "local_object_store_dir", get_settings_value("local_object_store_dir")
    )
    local_object_store = LocalObjectStore(local_object_store_dir)
    logger.debug(f"Retrieving artifacts from {len(input_df)} nodes")
    logger.debug(f"Input DF: {input_df}")

    # Collect global metadata from all parquet files
    collected_global_metadata = {}

    for _, row in input_df.iterrows():
        workflow_name = row["workflowName"]
        bucket_id = row["artifactBucketId"]
        node_id = row["nodeId"]
        node_type = row["nodeType"]
        artifacts = row["artifacts"]
        # Account for cases where artifacts is a string representation of a list
        if not isinstance(artifacts, list):
            try:
                # attempt to parse artifacts as a literal list
                artifacts = ast.literal_eval(artifacts)
            except ValueError:
                logger.error(
                    f"Failed to parse artifacts for workflow '{workflow_name}', node '{node_id}': {artifacts}"
                )
                raise ValueError(f"Artifacts must be a list, got {type(artifacts)}")
        for artifact_uri in artifacts:
            artifact_data: str | bytes = local_object_store.load(
                bucket_id, artifact_uri
            )
            if artifact_uri.lower().endswith(".parquet"):
                try:
                    # Parquet data should be bytes
                    if isinstance(artifact_data, str):
                        artifact_data = artifact_data.encode("utf-8")
                    data, global_metadata = load_dataframe_from_parquet(
                        BytesIO(artifact_data), row_limit=row_limit
                    )
                    # Merge global metadata from this artifact
                    if global_metadata:
                        collected_global_metadata.update(global_metadata)
                except pd.errors.EmptyDataError:
                    logger.warning(f"Empty Parquet file: {artifact_uri}")
                    data = pd.DataFrame()
            elif artifact_uri.lower().endswith(".log"):
                # Log data should be str
                if isinstance(artifact_data, bytes):
                    artifact_data = artifact_data.decode("utf-8")
                data = pd.DataFrame([{"log": artifact_data}])
            else:
                logger.warning(f"Skipping unsupported artifact type: {artifact_uri}")
                continue

            # Add metadata columns if requested
            if include_metadata:
                # Define metadata columns to add
                metadata_columns = {
                    "workflowName": workflow_name,
                    "nodeId": node_id,
                    "nodeType": node_type,
                    "artifactName": artifact_uri,
                    "response_status": 200,
                }

                # Check for conflicts and rename data columns if necessary
                for col_name in metadata_columns.keys():
                    if col_name in data.columns:
                        logger.warning(
                            f"Column name conflict: '{col_name}' already exists in artifact data from "
                            f"{artifact_uri}. Renaming data column to '{col_name}_data'."
                        )
                        data.rename(
                            columns={col_name: f"{col_name}_data"}, inplace=True
                        )

                # Add metadata columns
                for col_name, col_value in metadata_columns.items():
                    data[col_name] = col_value

            output_df = pd.concat(
                [output_df, data],
                ignore_index=True,
            )
    # Preserve global metadata if collected from parquet files
    output_metadata = msg.metadata.copy() if msg.metadata else {}
    if collected_global_metadata:
        # NOTE: The key "global" is used here for ServiceMessage metadata, while the Parquet storage layer
        # (see src/common_core/utils/parquet_serialization.py) uses the key b"euphonic_global_metadata".
        # This two-tier naming convention is intentional to separate storage details from service-level metadata.
        # See ADR docs/adr/0002-workflow-metadata-global-persistence.md for more details.
        #
        # Merge collected metadata with existing global metadata, preserving both.
        # IMPORTANT: This is a SHALLOW merge (consistent with component.py:353).
        # - Top-level keys from both dictionaries are preserved
        # - When keys conflict, collected metadata takes precedence
        # - Nested dictionaries are NOT recursively merged; the entire nested dict
        #   from collected_global_metadata replaces the one from existing_global
        # Example: existing={"params": {"a": 1}}, collected={"params": {"b": 2}}
        #          Result: {"params": {"b": 2}}  (params.a is lost)
        existing_global = output_metadata.get("global", {})
        output_metadata["global"] = {**existing_global, **collected_global_metadata}

    return ServiceMessage(
        metadata=output_metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_parameters=["workflow_file_path"],
    optional_input_sources=["input"],
    optional_parameters=["workflow_format", "ignore_errors"],
    category="execute",
    display_name="Workflow File",
    parameter_types={
        "workflow_file_path": "str",
        "workflow_format": "str",
        "ignore_errors": "bool",
    },
    parameter_enums={
        "workflow_format": ["json", "yaml"],
    },
)
def execute_workflow_file(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("execute_workflow_file"),
) -> ServiceMessage:
    r"""
    Load a workflow from a file, execute it locally, and retrieve artifacts from output nodes.

    ## Function Description
    This function loads a workflow definition from a specified file path, executes it locally,
    and then retrieves and returns the CSV artifacts produced by the workflow's output nodes.
    An output node is defined as a node within the main DAG that is not a dependency for any other node.

    ### Required Parameters:
    - workflow_file_path (str): The local file system path to the workflow definition file (e.g., YAML or JSON).

    ### Optional Input Sources:
    - input: DataFrame containing input data for the workflow execution. This input
             will be made available to any node in the workflow that consumes it under the key 'input'.

    ### Optional Parameters:
    - workflow_format (str): The format of the workflow file. Defaults to 'json'. Accepts 'yaml'.
    - ignore_errors: Boolean indicating whether to continue execution when errors occur. Default is True.
      When set to True, workflow validation errors will result in a single fake node with error status,
      and node execution errors will be captured in the node's status rather than stopping execution.
      When set to False, any errors will result in an exception being raised.

    ### Returns:
        ServiceMessage: A new message containing:
        - "nodes": A ServiceData object with a DataFrame detailing the status, artifacts, and metadata for each node executed in the workflow.
          The DataFrame includes an `execution_log` column that:
          - Contains the execution log and error message string when a workflow or node fails and `ignore_errors` is True
          - Is empty (None or NaN) for successful nodes, or when there are no errors and `ignore_errors` is False
          - Allows tracking which specific workflows or nodes encountered errors during execution
        - "{node_name}.output": For each identified output node that successfully produced CSV artifacts, a ServiceData object
          containing a DataFrame of its (potentially concatenated) CSV output. The key is the output node's name suffixed with ".output".
        - "error" (conditionally): If critical errors occur (e.g., workflow file not found, DAG parsing error), a ServiceData object with error details.

    ## Node Usage Example:
    ### Node Configuration:
    ```json
    [
        {
            "name": "run-workflow-from-file",
            "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
            },
            "arguments": {
                "parameters": [
                    {
                        "name": "config",
                        "value": "{\n\"parameters\":{\"workflow_file_path\":\"/path/to/my_workflow.yaml\", \"workflow_format\":\"yaml\"},\n\"input_sources\":{\"input\":\"previous_step.output\"}\n}\n"
                    },
                    {
                        "name": "metadata",
                        "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                        "name": "node_type",
                        "value": "execute_workflow_file"
                    }
                ]
            }
        }
    ]
    ```
    ### Results (Example):
    #### nodes (DataFrame)
    | workflowName | name  | nodeId | nodeType   | phase     | startedAt            | finishedAt           | artifacts        | artifactBucketId | execution_log |
    |--------------|-------|--------|------------|-----------|----------------------|----------------------|------------------|------------------|---------------|
    | my-wf        | nodeA | nodeA  | typeA      | Succeeded | 2023-01-01T10:00:00Z | 2023-01-01T10:00:05Z | ['dataA']    | run123           | |
    | my-wf        | nodeB | nodeB  | typeB      | Succeeded | 2023-01-01T10:00:05Z | 2023-01-01T10:00:10Z | ['dataB']    | run123           | |

    #### nodeB.output (DataFrame, assuming nodeB is an output node)
    | col1 | col2 |
    |------|------|
    | val1 | val2 |
    | ...  | ...  |
    """  # noqa: E501
    # Now we can import at the top level without circular dependency

    error_message = None
    try:
        workflow_file_path = config.parameters["workflow_file_path"]
        workflow_format = config.parameters.get("workflow_format", "json").lower()
        ignore_errors = str_to_bool(config.parameters.get("ignore_errors"), True)
        workflow_path = (
            Path(get_settings_value("workflow_file_dir")) / workflow_file_path
        ).resolve()
        workflow_name = workflow_path.stem
        logger.info(
            f"Executing workflow from file: {workflow_name} at {workflow_file_path} with format {workflow_format}"
        )
        workflow_text = workflow_path.read_text()
    except FileNotFoundError as e:
        error_message = f"Workflow file not found: {workflow_file_path}"
        logger.error(error_message)
        if not ignore_errors:
            logger.debug("ignore_errors is False, raising exception")
            raise e
    except Exception as e:
        stack_trace = traceback.format_exc()
        error_message = f"Error occurred while executing workflow: {str(e)}\n\nStack trace:\n{stack_trace}"
        logger.error(error_message)
        if not ignore_errors:
            logger.debug("ignore_errors is False, raising exception")
            raise e

    if error_message:
        # Return a fake error node for file not found
        nodes_df = _make_nodes_error_df(
            workflow_name, error_message, "workflow-file-not-found"
        )
        return ServiceMessage(
            metadata=msg.metadata,
            data={
                "nodes": ServiceData(
                    uri="workflow_run_nodes_status", dataframe=nodes_df
                )
            },
        )

    # Try to load workflow, handle errors if ignore_errors is True
    try:
        workflow_obj: Workflow = load_workflow_string(
            workflow_text, format=workflow_format
        )
    except Exception as e:
        stack_trace = traceback.format_exc()
        error_message = f"Error occurred while executing workflow: {str(e)}\n\nStack trace:\n{stack_trace}"
        logger.error(error_message)
        if not ignore_errors:
            logger.debug("ignore_errors is False, raising exception")
            raise e
        # Return a fake error node for invalid workflow
        nodes_df = _make_nodes_error_df(
            workflow_name, error_message, "workflow-validation-error"
        )
        return ServiceMessage(
            metadata=msg.metadata,
            data={
                "nodes": ServiceData(
                    uri="workflow_run_nodes_status", dataframe=nodes_df
                )
            },
        )

    # Identify output nodes from the workflow definition
    output_node_names: list[str] = workflow_obj.get_output_node_names()
    if not output_node_names:
        logger.warning(
            "Could not identify any output nodes in the workflow's entrypoint DAG, "
            "or the DAG is empty/not found. No specific node outputs will be retrieved."
        )
    else:
        logger.info(f"Identified potential output nodes: {output_node_names}")

    # Execute the workflow
    local_object_store_dir: str = config.execution_config.get(
        "local_object_store_dir", get_settings_value("local_object_store_dir")
    )
    local_object_store = LocalObjectStore(local_object_store_dir)

    data_for_workflow = {
        k: msg.data[v] for k, v in config.input_sources.items() if v in msg.data.keys()
    }
    realtime_svc_msg = ServiceMessage(data=data_for_workflow, metadata=msg.metadata)

    try:
        logger.info(
            f"Running workflow from file '{workflow_file_path}' with format '{workflow_format}'"
        )

        # Pre-generate run_id and save input data to object store
        workflow_run_id = str(uuid.uuid4())
        logger.debug(
            f"Pre-saving input data to object store for workflow {workflow_name} with run_id {workflow_run_id}"
        )
        # Extract global metadata to preserve in input artifacts
        global_metadata = (
            realtime_svc_msg.metadata.get("global", {})
            if realtime_svc_msg.metadata
            else {}
        )
        for input_name, svc_data in realtime_svc_msg.data.items():
            # Determine output URI with .parquet extension
            output_uri = (
                input_name
                if input_name.endswith(".parquet")
                else f"{input_name}.parquet"
            )
            # Use centralized save function for type and metadata preservation
            save_workflow_artifact(
                workflow_run_id,
                output_uri,
                svc_data,
                local_object_store,
                global_metadata,
            )

        workflow_run_id, workflow_run_state_df = async_run_workflow(
            workflow_obj, realtime_svc_msg, local_object_store, workflow_run_id
        )

        logger.info(
            f"Workflow '{workflow_name}' executed successfully with run ID: {workflow_run_id}"
        )
    except Exception as e:
        stack_trace = traceback.format_exc()
        error_message = (
            f"Error running workflow from file '{workflow_file_path}': {str(e)}\n\n"
            f"Stack trace:\n{stack_trace}"
        )
        logger.error(error_message)
        if not ignore_errors:
            logger.debug("ignore_errors is False, raising exception")
            raise e
        nodes_df = _make_nodes_error_df(
            workflow_name, error_message, "workflow-execution-error"
        )
        return ServiceMessage(
            metadata=msg.metadata,
            data={
                "nodes": ServiceData(
                    uri="workflow_run_nodes_status", dataframe=nodes_df
                )
            },
        )

    # Prepare nodes_df (status of all executed nodes)
    nodes_df = workflow_run_state_df.rename(
        columns={
            "node_type": "nodeType",
            "status": "phase",
            "started_at": "startedAt",
            "finished_at": "finishedAt",
        }
    )
    workflow_instance_name = workflow_name
    nodes_df["workflowName"] = workflow_instance_name
    nodes_df["nodeId"] = nodes_df["name"]  # Assuming node name is unique ID
    nodes_df["artifactBucketId"] = workflow_run_id

    required_node_cols = [
        "workflowName",
        "name",
        "nodeId",
        "nodeType",
        "phase",
        "startedAt",
        "finishedAt",
        "artifacts",
        "artifactBucketId",
        "execution_log",
    ]
    for col in required_node_cols:
        if col not in nodes_df.columns:
            nodes_df[col] = pd.NA
    nodes_df = nodes_df.reindex(columns=required_node_cols)

    # Retrieve artifacts for output nodes
    output_data_map = {}
    successful_output_nodes_df = nodes_df[
        nodes_df["name"].isin(output_node_names)
        & (nodes_df["phase"] == NODE_STATUS.DONE.value)
        & nodes_df["artifacts"].apply(lambda x: isinstance(x, list) and len(x) > 0)
    ]

    for _, node_row in successful_output_nodes_df.iterrows():
        node_name = node_row["name"]
        bucket_id = node_row["artifactBucketId"]
        artifacts_list = node_row["artifacts"]
        logger.debug(
            f"Processing output node '{node_name}' with artifacts: {artifacts_list}"
        )

        for artifact_uri in artifacts_list:
            if artifact_uri == "nodes":
                logger.debug(
                    f"Skipping artifact URI '{artifact_uri}' for output node '{node_name}' as it is a reserverd name."
                )
                continue
            if not isinstance(artifact_uri, str) or not artifact_uri.lower().endswith(
                ".parquet"
            ):
                logger.debug(
                    f"Skipping non-Parquet or invalid artifact URI '{artifact_uri}' for output node '{node_name}'"
                )
                continue

            try:
                artifact_content: str | bytes = local_object_store.load(
                    bucket_id, artifact_uri
                )
                current_artifact_df = pd.DataFrame()  # Default to empty DataFrame

                # Convert to bytes if needed for Parquet
                if isinstance(artifact_content, str):
                    artifact_bytes = artifact_content.encode("utf-8")
                else:
                    artifact_bytes = artifact_content

                if not artifact_bytes or len(artifact_bytes) == 0:
                    logger.warning(
                        f"Empty content for Parquet artifact: {artifact_uri} for node {node_name}"
                    )
                    # current_artifact_df remains empty as initialized
                else:
                    current_artifact_df = pd.read_parquet(BytesIO(artifact_bytes))

                logger.info(
                    f"Successfully loaded artifact '{artifact_uri}' for node '{node_name}'"
                )

                # Sanitize artifact_uri for use as a key, e.g., replace path separators if any
                # For now, assuming artifact_uri is a simple filename.
                # If artifact_uri can be like "outputs/data.parquet", use os.path.basename or similar.
                # For simplicity, let's assume artifact_uri is "filename.parquet"
                output_key = f"{node_name}.{artifact_uri}"

                output_data_map[output_key] = ServiceData(
                    uri=f"local://{bucket_id}/{node_name}/{artifact_uri}",
                    dataframe=current_artifact_df,
                )

            except pd.errors.EmptyDataError:
                logger.warning(
                    f"Pandas EmptyDataError for CSV: {artifact_uri} for node {node_name}. Creating empty DataFrame."
                )
                output_key = f"{node_name}.{artifact_uri}"
                output_data_map[output_key] = ServiceData(
                    uri=f"local://{bucket_id}/{node_name}/{artifact_uri}",
                    dataframe=pd.DataFrame(),  # Store empty DataFrame
                )
            except Exception as e:
                logger.error(
                    f"Error processing artifact {artifact_uri} for node {node_name}: {e}"
                )

    # Construct final response
    response_data = {
        "nodes": ServiceData(uri="workflow_run_nodes_status", dataframe=nodes_df)
    }
    response_data.update(output_data_map)

    logger.info(
        f"execute_workflow_file returning data keys: {list(response_data.keys())}"
    )

    return ServiceMessage(metadata=msg.metadata, data=response_data)
