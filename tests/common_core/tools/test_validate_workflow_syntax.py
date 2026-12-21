"""Tests for the validate_workflow_syntax tool."""

# standard library
import pytest
import json

# 3rd party
import pandas as pd

# Local
from common_core.tools import tools
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)


def test_validate_workflow_syntax_node_red():
    """Test verification of Node-RED workflows through the tool."""
    workflow_json = json.dumps(
        [
            {
                "id": "tab123",
                "type": "tab",
                "label": "Test Workflow",
            },
            {
                "id": "node1",
                "type": "subflow:abc123",
                "name": "Transform Node",
                "z": "tab123",
                "wires": [],
                "env": [],
            },
        ]
    )

    df_test = pd.DataFrame({"workflow_id": ["test1"], "workflow_json": [workflow_json]})

    msg = ServiceMessage(
        data={"workflows": ServiceData(uri="about:blank", dataframe=df_test)}
    )

    config = ServiceConfig(
        input_sources={"input": "workflows"},
        parameters={
            "workflow_column": "workflow_json",
            "workflow_format": "node-red",
            "result_column": "validation_result",
            "include_node_details": False,
        },
    )

    result = tools["validate_workflow_syntax"](msg, config)

    output_df = result.data["output"].dataframe
    assert "validation_result" in output_df.columns

    # Parse the validation result
    validation = json.loads(output_df["validation_result"].iloc[0])
    assert "valid" in validation
    assert "errors" in validation
    assert "warnings" in validation
    assert "nodes_count" in validation


def test_validate_workflow_syntax_argo():
    """Test verification of Argo workflows through the tool."""
    workflow_json = json.dumps(
        {
            "apiVersion": "argoproj.io/v1alpha1",
            "kind": "Workflow",
            "metadata": {"generateName": "test-"},
            "spec": {
                "entrypoint": "main",
                "templates": [{"name": "main", "dag": {"tasks": []}}],
            },
        }
    )

    df_test = pd.DataFrame({"workflow_id": ["test1"], "workflow_yaml": [workflow_json]})

    msg = ServiceMessage(
        data={"workflows": ServiceData(uri="about:blank", dataframe=df_test)}
    )

    config = ServiceConfig(
        input_sources={"input": "workflows"},
        parameters={
            "workflow_column": "workflow_yaml",
            "workflow_format": "argo",
            "result_column": "validation_result",
        },
    )

    result = tools["validate_workflow_syntax"](msg, config)

    output_df = result.data["output"].dataframe
    validation = json.loads(output_df["validation_result"].iloc[0])

    assert validation["format"] == "argo"
    assert validation["valid"] is True


def test_validate_workflow_syntax_with_node_details():
    """Test verification with node details included."""
    workflow_json = json.dumps(
        [
            {
                "id": "tab123",
                "type": "tab",
                "label": "Test Workflow",
            },
            {
                "id": "node1",
                "type": "subflow:abc123",
                "name": "Test Node",
                "z": "tab123",
                "wires": [],
                "env": [
                    {"name": "input_sources", "value": '{"input": "data"}'},
                ],
            },
        ]
    )

    df_test = pd.DataFrame({"workflow_id": ["test1"], "workflow_json": [workflow_json]})

    msg = ServiceMessage(
        data={"workflows": ServiceData(uri="about:blank", dataframe=df_test)}
    )

    config = ServiceConfig(
        input_sources={"input": "workflows"},
        parameters={
            "workflow_column": "workflow_json",
            "workflow_format": "node-red",
            "include_node_details": True,
        },
    )

    result = tools["validate_workflow_syntax"](msg, config)

    output_df = result.data["output"].dataframe
    validation = json.loads(output_df["verification_result"].iloc[0])

    # When include_node_details is True, node_validations should be present
    assert "node_validations" in validation


def test_validate_workflow_syntax_invalid_json():
    """Test handling of invalid JSON."""
    df_test = pd.DataFrame(
        {"workflow_id": ["test1"], "workflow_json": ["invalid json {"]}
    )

    msg = ServiceMessage(
        data={"workflows": ServiceData(uri="about:blank", dataframe=df_test)}
    )

    config = ServiceConfig(
        input_sources={"input": "workflows"},
        parameters={
            "workflow_column": "workflow_json",
            "workflow_format": "node-red",
        },
    )

    result = tools["validate_workflow_syntax"](msg, config)

    output_df = result.data["output"].dataframe
    validation = json.loads(output_df["verification_result"].iloc[0])

    assert validation["valid"] is False
    assert len(validation["errors"]) > 0
    assert any("Invalid JSON" in error["message"] for error in validation["errors"])


def test_validate_workflow_syntax_column_validation():
    """Test column validation in the tool."""
    df_test = pd.DataFrame({"workflow_id": ["test1"], "other_column": ["data"]})

    msg = ServiceMessage(
        data={"workflows": ServiceData(uri="about:blank", dataframe=df_test)}
    )

    config = ServiceConfig(
        input_sources={"input": "workflows"},
        parameters={
            "workflow_column": "nonexistent_column",
            "workflow_format": "node-red",
        },
    )

    with pytest.raises(ValueError, match="does not exist in the dataframe"):
        tools["validate_workflow_syntax"](msg, config)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
