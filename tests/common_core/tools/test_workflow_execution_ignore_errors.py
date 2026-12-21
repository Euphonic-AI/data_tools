"""Tests for ignore_errors functionality in workflow execution tools."""

import json
from pathlib import Path
import pandas as pd
import pytest
import yaml
import tempfile

from common_core.realtime_engine.component import NODE_STATUS
from common_core.tools import tools
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)


def test_execute_local_workflow_invalid_yaml_with_ignore_errors(tmp_path):
    """Test handling of invalid workflow YAML with ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Create invalid YAML workflow
    invalid_yaml = "invalid yaml { not valid: }"

    input_df = pd.DataFrame(
        {"workflowName": ["invalid_workflow"], "workflowYaml": [invalid_yaml]}
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Execute with ignore_errors=True
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            parameters={"ignore_errors": "true"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    # Should have one workflow entry with Errored status
    assert len(workflows_df) == 1
    assert workflows_df.iloc[0]["phase"] == "Errored"

    # Should have one error node
    assert len(nodes_df) == 1
    error_node = nodes_df.iloc[0]
    assert error_node["name"] == "workflow-validation-error"
    assert error_node["nodeType"] == "error"
    assert error_node["phase"] == NODE_STATUS.ERROR.value
    assert "execution_log" in nodes_df.columns
    assert error_node["execution_log"] is not None
    # Verify log contains error details and stack trace
    assert "Error loading workflow" in error_node["execution_log"]
    assert "Stack trace:" in error_node["execution_log"]


def test_execute_local_workflow_invalid_yaml_without_ignore_errors(tmp_path):
    """Test handling of invalid workflow YAML with ignore_errors=False."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Create invalid YAML workflow
    invalid_yaml = "invalid yaml { not valid: }"

    input_df = pd.DataFrame(
        {"workflowName": ["invalid_workflow"], "workflowYaml": [invalid_yaml]}
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Execute with ignore_errors=False explicitly (should raise exception)
    with pytest.raises(Exception):
        tools["execute_local_workflows"](
            msg=ServiceMessage(
                data={
                    "workflow_input": input_data,
                }
            ),
            config=ServiceConfig(
                input_sources={"workflow_input": "workflow_input"},
                parameters={"ignore_errors": "false"},
                execution_config={"local_object_store_dir": str(local_dir)},
            ),
        )


def test_execute_local_workflow_mixed_valid_invalid_with_ignore_errors(
    tmp_path, workflow_one_node
):
    """Test handling of mixed valid and invalid workflows with ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Create a mix of valid and invalid workflows
    invalid_yaml = "invalid yaml { not valid: }"

    input_df = pd.DataFrame(
        {
            "workflowName": ["valid_workflow", "invalid_workflow"],
            "workflowYaml": [workflow_one_node, invalid_yaml],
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
            parameters={"ignore_errors": "true"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    # Should have two workflow entries
    assert len(workflows_df) == 2

    # First workflow should succeed
    assert workflows_df.iloc[0]["phase"] == "Succeeded"

    # Second workflow should fail
    assert workflows_df.iloc[1]["phase"] == "Errored"

    # Should have nodes from both workflows
    assert len(nodes_df) == 2

    # Valid workflow node
    valid_node = nodes_df[nodes_df["workflowName"] == "valid_workflow"].iloc[0]
    assert valid_node["phase"] == NODE_STATUS.DONE.value

    # Invalid workflow error node
    error_node = nodes_df[nodes_df["workflowName"] == "invalid_workflow"].iloc[0]
    assert error_node["name"] == "workflow-validation-error"
    assert error_node["phase"] == NODE_STATUS.ERROR.value


def test_execute_workflow_file_not_found_with_ignore_errors(tmp_path):
    """Test handling of non-existent workflow file with ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Use a non-existent file path
    non_existent_file = "non_existent_workflow.yaml"

    # Execute with ignore_errors=True
    execute_workflow_file_resp: ServiceMessage = tools["execute_workflow_file"](
        msg=ServiceMessage(data={}),
        config=ServiceConfig(
            parameters={
                "workflow_file_path": non_existent_file,
                "ignore_errors": "true",
            },
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # Should have nodes data with error node
    assert "nodes" in execute_workflow_file_resp.data
    nodes_df = execute_workflow_file_resp.data["nodes"].dataframe

    assert len(nodes_df) == 1
    error_node = nodes_df.iloc[0]
    assert error_node["name"] == "workflow-file-not-found"
    assert error_node["nodeType"] == "error"
    assert error_node["phase"] == NODE_STATUS.ERROR.value
    assert "Workflow file not found" in error_node["execution_log"]
    assert non_existent_file in error_node["execution_log"]


def test_execute_workflow_file_not_found_without_ignore_errors(tmp_path):
    """Test handling of non-existent workflow file with ignore_errors=False."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Use a non-existent file path
    non_existent_file = "non_existent_workflow.yaml"

    # Execute with ignore_errors=False explicitly (should raise exception)
    with pytest.raises(FileNotFoundError):
        tools["execute_workflow_file"](
            msg=ServiceMessage(data={}),
            config=ServiceConfig(
                parameters={
                    "workflow_file_path": non_existent_file,
                    "ignore_errors": "false",
                },
                execution_config={"local_object_store_dir": str(local_dir)},
            ),
        )


def test_execute_workflow_file_invalid_yaml_with_ignore_errors(tmp_path):
    """Test handling of invalid workflow YAML file with ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Create a temporary file with invalid YAML
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("invalid yaml { not valid: }")
        invalid_file_path = f.name

    try:
        # Create a relative path from the workflow directory
        from common_core.global_config.settings import get_settings_value

        workflow_dir = Path(get_settings_value("workflow_file_dir"))

        # Copy the invalid file to the workflow directory
        workflow_dir.mkdir(exist_ok=True, parents=True)
        invalid_workflow_path = workflow_dir / "test_invalid.yaml"
        invalid_workflow_path.write_text("invalid yaml { not valid: }")

        # Execute with ignore_errors=True
        execute_workflow_file_resp: ServiceMessage = tools["execute_workflow_file"](
            msg=ServiceMessage(data={}),
            config=ServiceConfig(
                parameters={
                    "workflow_file_path": "test_invalid.yaml",
                    "workflow_format": "yaml",
                    "ignore_errors": "true",
                },
                execution_config={"local_object_store_dir": str(local_dir)},
            ),
        )

        # Should have nodes data with error node
        assert "nodes" in execute_workflow_file_resp.data
        nodes_df = execute_workflow_file_resp.data["nodes"].dataframe

        assert len(nodes_df) == 1
        error_node = nodes_df.iloc[0]
        assert error_node["name"] == "workflow-validation-error"
        assert error_node["nodeType"] == "error"
        assert error_node["phase"] == NODE_STATUS.ERROR.value
        assert "Error" in error_node["execution_log"]
        # Verify log contains stack trace beyond just the error message
        assert "Stack trace:" in error_node["execution_log"]

    finally:
        # Clean up
        Path(invalid_file_path).unlink(missing_ok=True)
        if "invalid_workflow_path" in locals():
            invalid_workflow_path.unlink(missing_ok=True)


def test_execute_workflow_file_invalid_yaml_without_ignore_errors(tmp_path):
    """Test handling of invalid workflow YAML file with ignore_errors=False."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Create a temporary file with invalid YAML
    from common_core.global_config.settings import get_settings_value

    workflow_dir = Path(get_settings_value("workflow_file_dir"))
    workflow_dir.mkdir(exist_ok=True, parents=True)
    invalid_workflow_path = workflow_dir / "test_invalid2.yaml"
    invalid_workflow_path.write_text("invalid yaml { not valid: }")

    try:
        # Execute with ignore_errors=False explicitly (should raise exception)
        with pytest.raises(Exception):
            tools["execute_workflow_file"](
                msg=ServiceMessage(data={}),
                config=ServiceConfig(
                    parameters={
                        "workflow_file_path": "test_invalid2.yaml",
                        "workflow_format": "yaml",
                        "ignore_errors": "false",
                    },
                    execution_config={"local_object_store_dir": str(local_dir)},
                ),
            )
    finally:
        # Clean up
        invalid_workflow_path.unlink(missing_ok=True)


def test_execute_local_workflow_with_validation_error_ignore_errors(tmp_path):
    """Test handling of workflow with validation error with ignore_errors=True."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Create a workflow with a validation error (missing required templateRef)
    failing_workflow = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: failing-workflow-
spec:
  arguments:
    parameters:
      - name: param1
        value: "test"
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: failing-node
            template: failing-template
    - name: failing-template
      inputs:
        parameters:
          - name: required_param  # This will not be provided, causing failure
      container:
        image: python:3.9
        command: [python]
        args: ["This will fail"]
"""

    input_df = pd.DataFrame(
        {"workflowName": ["failing_workflow"], "workflowYaml": [failing_workflow]}
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Execute with ignore_errors=True
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            parameters={"ignore_errors": "true"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    # Should have workflow entry with Errored status
    assert len(workflows_df) == 1
    assert workflows_df.iloc[0]["phase"] == "Errored"

    # Should have error node for validation failure
    assert len(nodes_df) == 1
    error_node = nodes_df.iloc[0]
    assert error_node["name"] == "workflow-validation-error"
    assert error_node["nodeType"] == "error"
    assert error_node["phase"] == NODE_STATUS.ERROR.value


def test_ignore_errors_parameter_parsing():
    """Test that various forms of the ignore_errors parameter are parsed correctly."""
    local_dir = Path("/tmp/.local_object_store")

    # Create invalid YAML workflow
    invalid_yaml = "invalid yaml { not valid: }"

    input_df = pd.DataFrame({"workflowName": ["test"], "workflowYaml": [invalid_yaml]})
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Test various forms of truthy values
    for ignore_errors_value in ["true", "True", "TRUE", "1", True, 1]:
        execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
            msg=ServiceMessage(
                data={
                    "workflow_input": input_data,
                }
            ),
            config=ServiceConfig(
                input_sources={"workflow_input": "workflow_input"},
                parameters={"ignore_errors": ignore_errors_value},
                execution_config={"local_object_store_dir": str(local_dir)},
            ),
        )

        # Should succeed with error node
        nodes_df = execute_local_workflows_resp.data["nodes"].dataframe
        assert len(nodes_df) == 1
        assert nodes_df.iloc[0]["name"] == "workflow-validation-error"

    # Test various forms of falsy values
    for ignore_errors_value in ["false", "False", "FALSE", "0", False, 0]:
        with pytest.raises(Exception):
            tools["execute_local_workflows"](
                msg=ServiceMessage(
                    data={
                        "workflow_input": input_data,
                    }
                ),
                config=ServiceConfig(
                    input_sources={"workflow_input": "workflow_input"},
                    parameters={"ignore_errors": ignore_errors_value},
                    execution_config={"local_object_store_dir": str(local_dir)},
                ),
            )

    # Test that None (omitted) now defaults to True (no exception)
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            parameters={},  # ignore_errors not specified, should default to True
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )
    # Should succeed with error node because default is now True
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "workflow-validation-error"
