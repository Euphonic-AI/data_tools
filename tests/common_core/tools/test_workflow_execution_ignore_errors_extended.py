"""Extended tests for comprehensive ignore_errors coverage in workflow execution tools."""

import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import Mock
from logging import Logger

from common_core.realtime_engine.component import NODE_STATUS
from common_core.tools import tools
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger

# Import fixtures from main test file
from tests.common_core.tools.test_workflow_execution_integrations import (
    node_failure_workflow_yaml,
)  # noqa: F401


# Test tool that always raises an error (not a test function - used by tests)
@define_tool()
def _test_tool_raises_error(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("test_tool_raises_error"),
) -> ServiceMessage:
    """Test tool that always raises a runtime error."""
    raise RuntimeError("Test tool intentionally raises error")


# Workflow that uses the error-raising tool
workflow_with_error_tool = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: workflow-error-tool-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: error-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: '{}'
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: _test_tool_raises_error
"""


def test_execute_workflow_file_runtime_error_with_ignore_errors_false(
    tmp_path, workflow_one_node, monkeypatch
):
    """Test execute_workflow_file with runtime error and ignore_errors=False."""
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()

    # Write a valid workflow to file
    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(workflow_one_node)

    # Mock async_run_workflow to raise an exception
    def mock_async_run_workflow(*args, **kwargs):
        raise RuntimeError("Simulated runtime error during execution")

    monkeypatch.setattr(
        "common_core.tools.workflow_execution_integrations.async_run_workflow",
        mock_async_run_workflow,
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank",
                dataframe=pd.read_parquet("tests/data/simple.parquet"),
            )
        }
    )
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
            "ignore_errors": "false",  # Explicitly set to false
        },
        input_sources={"input": "input"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # Should raise the runtime error
    with pytest.raises(RuntimeError, match="Simulated runtime error during execution"):
        tools["execute_workflow_file"](msg, config)


def test_execute_workflow_file_runtime_error_with_ignore_errors_true(
    tmp_path, workflow_one_node, monkeypatch
):
    """Test execute_workflow_file with runtime error and ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()

    # Write a valid workflow to file
    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(workflow_one_node)

    # Mock async_run_workflow to raise an exception
    def mock_async_run_workflow(*args, **kwargs):
        raise RuntimeError("Simulated runtime error during execution")

    monkeypatch.setattr(
        "common_core.tools.workflow_execution_integrations.async_run_workflow",
        mock_async_run_workflow,
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank",
                dataframe=pd.read_parquet("tests/data/simple.parquet"),
            )
        }
    )
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
            "ignore_errors": "true",  # Explicitly set to true
        },
        input_sources={"input": "input"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # Should return error node instead of raising
    result_msg = tools["execute_workflow_file"](msg, config)

    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "workflow-execution-error"
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.ERROR.value
    assert "Simulated runtime error" in nodes_df.iloc[0]["execution_log"]


def test_execute_local_workflows_runtime_error_with_ignore_errors_false(
    tmp_path, workflow_one_node, monkeypatch
):
    """Test execute_local_workflows with runtime error and ignore_errors=False."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Mock async_run_workflow to raise an exception
    def mock_async_run_workflow(*args, **kwargs):
        raise RuntimeError("Simulated workflow execution error")

    monkeypatch.setattr(
        "common_core.tools.workflow_execution_integrations.async_run_workflow",
        mock_async_run_workflow,
    )

    input_df = pd.DataFrame(
        {"workflowName": ["workflow_one_node"], "workflowYaml": [workflow_one_node]}
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # With ignore_errors=False, should raise the exception
    with pytest.raises(RuntimeError, match="Simulated workflow execution error"):
        tools["execute_local_workflows"](
            msg=ServiceMessage(
                data={
                    "workflow_input": input_data,
                    "input": ServiceData(
                        uri="about:blank",
                        dataframe=pd.read_parquet("tests/data/simple.parquet"),
                    ),
                }
            ),
            config=ServiceConfig(
                input_sources={"workflow_input": "workflow_input", "input": "input"},
                parameters={"ignore_errors": "false"},  # Explicitly set to false
                execution_config={"local_object_store_dir": str(local_dir)},
            ),
        )


def test_execute_local_workflows_node_failure_with_ignore_errors_false(
    tmp_path, node_failure_workflow_yaml  # noqa: F811
):
    """Test execute_local_workflows with node failure and ignore_errors=False.

    Note: ignore_errors controls workflow-level error handling, not node-level.
    Node failures are reported in the workflow state regardless of ignore_errors.
    """
    local_dir = Path(tmp_path, ".local_object_store")

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_node_fails"],
            "workflowYaml": [node_failure_workflow_yaml],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # With ignore_errors=False, workflow still completes but reports node failures
    result = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
                # No input provided, so formula node will fail
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            parameters={"ignore_errors": "false"},  # Explicitly set to false
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # Workflow completes but with error nodes
    nodes_df = result.data["nodes"].dataframe
    error_nodes = nodes_df[nodes_df["phase"] == NODE_STATUS.ERROR.value]
    assert len(error_nodes) > 0  # Should have node failure recorded


def test_execute_workflow_file_node_failure_with_ignore_errors_true(
    tmp_path, node_failure_workflow_yaml  # noqa: F811
):
    """Test execute_workflow_file with node failure and ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()

    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(node_failure_workflow_yaml)

    msg = ServiceMessage(data={})  # No input, so node will fail
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
            "ignore_errors": "true",  # Explicitly set to true
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # Should complete with error nodes but not raise
    result_msg = tools["execute_workflow_file"](msg, config)

    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe

    # Should have at least one error node
    error_nodes = nodes_df[nodes_df["phase"] == NODE_STATUS.ERROR.value]
    assert len(error_nodes) > 0


def test_execute_workflow_file_node_failure_with_ignore_errors_false(
    tmp_path, node_failure_workflow_yaml  # noqa: F811
):
    """Test execute_workflow_file with node failure and ignore_errors=False.

    Note: ignore_errors controls workflow-level error handling, not node-level.
    Node failures are reported in the workflow state regardless of ignore_errors.
    """
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()

    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(node_failure_workflow_yaml)

    msg = ServiceMessage(data={})  # No input, so node will fail
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
            "ignore_errors": "false",  # Explicitly set to false
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # With ignore_errors=False, workflow still completes but reports node failures
    result = tools["execute_workflow_file"](msg, config)

    # Should have nodes with errors
    assert "nodes" in result.data
    nodes_df = result.data["nodes"].dataframe
    error_nodes = nodes_df[nodes_df["phase"] == NODE_STATUS.ERROR.value]
    assert len(error_nodes) > 0  # Should have node failure recorded


def test_multiple_workflows_mixed_failures_with_ignore_errors_true(
    tmp_path, workflow_one_node
):
    """Test multiple workflows with mixed failures and ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Register the test tool temporarily
    tools["_test_tool_raises_error"] = _test_tool_raises_error

    try:
        # Create a mix of valid and invalid workflows
        invalid_yaml = "invalid yaml { not valid: }"

        input_df = pd.DataFrame(
            {
                "workflowName": [
                    "valid_workflow_1",
                    "invalid_workflow",
                    "workflow_with_error",
                ],
                "workflowYaml": [
                    workflow_one_node,
                    invalid_yaml,
                    workflow_with_error_tool,
                ],
            }
        )
        input_data = ServiceData(uri="about:blank", dataframe=input_df)

        # Execute with ignore_errors=True
        execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
            msg=ServiceMessage(
                data={
                    "workflow_input": input_data,
                    "input": ServiceData(
                        uri="about:blank",
                        dataframe=pd.read_parquet("tests/data/simple.parquet"),
                    ),
                }
            ),
            config=ServiceConfig(
                input_sources={"workflow_input": "workflow_input", "input": "input"},
                parameters={"ignore_errors": "true"},  # Process all despite errors
                execution_config={"local_object_store_dir": str(local_dir)},
            ),
        )

        workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
        nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

        # Should have processed all three workflows
        assert len(workflows_df) == 3

        # First workflow should succeed
        assert workflows_df.iloc[0]["phase"] == "Succeeded"

        # Second workflow should fail (invalid YAML)
        assert workflows_df.iloc[1]["phase"] == "Errored"

        # Third workflow executes successfully but has a node failure
        # The workflow itself succeeds (completes execution) even though a node fails
        assert workflows_df.iloc[2]["phase"] == "Succeeded"

        # Should have error nodes for the failures
        error_nodes = nodes_df[nodes_df["phase"] == NODE_STATUS.ERROR.value]
        assert len(error_nodes) == 2  # One for validation error, one for node error

        # Check error types for validation error
        validation_error = error_nodes[
            error_nodes["name"] == "workflow-validation-error"
        ]
        assert len(validation_error) == 1

        # The node error should be from the error-node in the third workflow
        node_error = error_nodes[error_nodes["name"] == "error-node"]
        assert len(node_error) == 1
        # Verify the node error is from the correct workflow
        assert node_error.iloc[0]["workflowName"] == "workflow_with_error"

    finally:
        # Clean up: remove the test tool from registry
        del tools["_test_tool_raises_error"]


def test_multiple_workflows_mixed_failures_with_ignore_errors_false(
    tmp_path, workflow_one_node
):
    """Test multiple workflows with mixed failures and ignore_errors=False."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Create a mix of valid and invalid workflows
    invalid_yaml = "invalid yaml { not valid: }"

    input_df = pd.DataFrame(
        {
            "workflowName": ["valid_workflow", "invalid_workflow", "another_valid"],
            "workflowYaml": [workflow_one_node, invalid_yaml, workflow_one_node],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Execute with ignore_errors=False - should stop on first error
    with pytest.raises(Exception) as exc_info:
        tools["execute_local_workflows"](
            msg=ServiceMessage(
                data={
                    "workflow_input": input_data,
                    "input": ServiceData(
                        uri="about:blank",
                        dataframe=pd.read_parquet("tests/data/simple.parquet"),
                    ),
                }
            ),
            config=ServiceConfig(
                input_sources={"workflow_input": "workflow_input", "input": "input"},
                parameters={"ignore_errors": "false"},  # Stop on first error
                execution_config={"local_object_store_dir": str(local_dir)},
            ),
        )

    # Should fail on the invalid YAML (second workflow)
    assert (
        "yaml" in str(exc_info.value).lower()
        or "parsing" in str(exc_info.value).lower()
    )


def test_default_ignore_errors_value_is_true(tmp_path):
    """Test that default ignore_errors value is True when not specified."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Create invalid YAML workflow
    invalid_yaml = "invalid yaml { not valid: }"

    input_df = pd.DataFrame(
        {"workflowName": ["test_default"], "workflowYaml": [invalid_yaml]}
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Execute WITHOUT specifying ignore_errors parameter
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            # No parameters specified - should use default
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # Should succeed with error node (default ignore_errors=True behavior)
    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert workflows_df.iloc[0]["phase"] == "Errored"

    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "workflow-validation-error"
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.ERROR.value


def test_missing_required_input_with_ignore_errors_true(tmp_path):
    """Test workflow with missing required input and ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Workflow that requires an input but won't get it
    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-missing-input-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: formula-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "formula": "df['result'] = df['value'] * 2"
                      }
                    }
                - name: node_type
                  value: transform_apply_formula
"""

    input_df = pd.DataFrame(
        {"workflowName": ["test_missing"], "workflowYaml": [workflow_yaml]}
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Execute with ignore_errors=True - no input provided
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
                # No 'input' provided - will cause node to fail
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            parameters={"ignore_errors": "true"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # Should complete but with errors
    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    # Workflow should show as succeeded or errored depending on error handling
    assert len(workflows_df) == 1

    # Should have error node for missing input
    error_nodes = nodes_df[nodes_df["phase"] == NODE_STATUS.ERROR.value]
    assert len(error_nodes) > 0


def test_missing_required_input_with_ignore_errors_false(tmp_path):
    """Test workflow with missing required input and ignore_errors=False."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Workflow that requires an input but won't get it
    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-missing-input-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: formula-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "formula": "df['result'] = df['value'] * 2"
                      }
                    }
                - name: node_type
                  value: transform_apply_formula
"""

    input_df = pd.DataFrame(
        {"workflowName": ["test_missing"], "workflowYaml": [workflow_yaml]}
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Execute with ignore_errors=False
    # Note: Missing input causes node failure but workflow completes with errors
    # Since ignore_errors=False is about workflow-level errors, not node errors,
    # this will still complete but report the error
    result = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
                # No 'input' provided - will cause node to fail
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            parameters={"ignore_errors": "false"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # Should complete but with node errors
    nodes_df = result.data["nodes"].dataframe
    error_nodes = nodes_df[nodes_df["phase"] == NODE_STATUS.ERROR.value]
    assert len(error_nodes) > 0  # Should have error node for missing input
