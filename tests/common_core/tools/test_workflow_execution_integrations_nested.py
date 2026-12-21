"""Test nested workflow execution using execute_workflow_file."""

import json

import pandas as pd
import pytest

from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.tools import tools


@pytest.fixture
def workflow_file_dir(tmp_path, monkeypatch):
    """Set the WORKFLOW_FILE_DIR to a temporary directory."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()

    # Set the environment variable that get_settings_value() will read
    monkeypatch.setenv("WORKFLOW_FILE_DIR", str(workflow_dir))

    yield workflow_dir


@pytest.fixture
def workflow_1():
    """Define workflow_1: Takes input with colA, multiplies by 10 to create colA_times_10."""
    return {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {"generateName": "workflow-1-"},
        "spec": {
            "entrypoint": "main",
            "onExit": "display-debug",
            "imagePullSecrets": [{"name": "github-argo"}],
            "arguments": {
                "parameters": [
                    {"name": "config", "value": "{}"},
                    {"name": "metadata", "value": "{}"},
                ]
            },
            "volumeClaimTemplates": [
                {
                    "metadata": {"name": "workdir"},
                    "spec": {
                        "accessModes": ["ReadWriteMany"],
                        "resources": {"requests": {"storage": "1Gi"}},
                    },
                }
            ],
            "templates": [
                {
                    "name": "main",
                    "dag": {
                        "tasks": [
                            {
                                "name": "workflow_1_multiply_10x",
                                "templateRef": {
                                    "name": "eai-tools",
                                    "template": "eai-tools",
                                },
                                "arguments": {
                                    "parameters": [
                                        {
                                            "name": "node_type",
                                            "value": "transform_apply_formula",
                                        },
                                        {
                                            "name": "config",
                                            "value": json.dumps(
                                                {
                                                    "input_sources": {"input": "input"},
                                                    "parameters": {
                                                        "dataframe_column_name": "colA_times_10",
                                                        "dataframe_formula": "colA * 10",
                                                    },
                                                }
                                            ),
                                        },
                                    ]
                                },
                            }
                        ]
                    },
                },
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
            ],
        },
    }


def test_nested_workflow_execution_2_levels(workflow_file_dir, tmp_path, workflow_1):
    """Test executing a workflow directly using execute_workflow_file (2 levels).

    This test executes a single workflow that contains a transform_apply_formula node.
    This avoids the nested asyncio.run() issue that occurs with 3-level nesting.
    """
    # Create local object store directory
    local_dir = tmp_path / ".local_object_store"
    local_dir.mkdir()

    # Write workflow_1 to file
    workflow_1_path = workflow_file_dir / "workflow_1.json"
    workflow_1_path.write_text(json.dumps(workflow_1, indent=2))

    # Create input dataframe
    input_df = pd.DataFrame({"colA": [1, 2, 3]})

    # Execute workflow_1 directly using execute_workflow_file
    msg = ServiceMessage(
        data={"input_data": ServiceData(uri="input", dataframe=input_df)}
    )
    config = ServiceConfig(
        parameters={"workflow_file_path": "workflow_1.json", "workflow_format": "json"},
        input_sources={"input": "input_data"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    result_msg = tools["execute_workflow_file"](msg, config)

    # Verify the response structure
    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe

    # Should have 1 node: workflow_1_multiply_10x
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "workflow_1_multiply_10x"

    # Node should have succeeded
    assert nodes_df.iloc[0]["phase"] == "done"

    # Check the output
    output_key = "workflow_1_multiply_10x.workflow_1_multiply_10x.output.parquet"
    assert (
        output_key in result_msg.data
    ), f"Missing output key. Available keys: {list(result_msg.data.keys())}"

    output_df = result_msg.data[output_key].dataframe

    # Verify the dataframe has the expected columns
    expected_columns = {"colA", "colA_times_10"}
    assert (
        set(output_df.columns) == expected_columns
    ), f"Unexpected columns: {list(output_df.columns)}"

    # Verify the values
    assert list(output_df["colA"]) == [1, 2, 3]
    assert list(output_df["colA_times_10"]) == [10, 20, 30]


def test_nested_workflow_execution_3_levels(workflow_file_dir, tmp_path, workflow_1):
    """Test executing a workflow that calls another workflow using execute_workflow_file.

    NOTE: This test currently fails due to a limitation in the execute_workflow_file
    implementation. When called from within a workflow execution, it attempts to create
    a new event loop with asyncio.run(), which fails because there's already an event
    loop running. This is a known issue that needs to be addressed in the implementation.
    """
    # Create local object store directory
    local_dir = tmp_path / ".local_object_store"
    local_dir.mkdir()

    # Write workflow_1 to file
    workflow_1_path = workflow_file_dir / "workflow_1.json"
    workflow_1_path.write_text(json.dumps(workflow_1, indent=2))

    # Define workflow_2: Executes workflow_1, then multiplies colA_times_10 by 10 to create colA_times_100
    workflow_2 = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {"generateName": "workflow-2-"},
        "spec": {
            "entrypoint": "main",
            "onExit": "display-debug",
            "imagePullSecrets": [{"name": "github-argo"}],
            "arguments": {
                "parameters": [
                    {"name": "config", "value": "{}"},
                    {"name": "metadata", "value": "{}"},
                ]
            },
            "volumeClaimTemplates": [
                {
                    "metadata": {"name": "workdir"},
                    "spec": {
                        "accessModes": ["ReadWriteMany"],
                        "resources": {"requests": {"storage": "1Gi"}},
                    },
                }
            ],
            "templates": [
                {
                    "name": "main",
                    "dag": {
                        "tasks": [
                            {
                                "name": "run_workflow_1",
                                "templateRef": {
                                    "name": "eai-tools",
                                    "template": "eai-tools",
                                },
                                "arguments": {
                                    "parameters": [
                                        {
                                            "name": "node_type",
                                            "value": "execute_workflow_file",
                                        },
                                        {
                                            "name": "config",
                                            "value": json.dumps(
                                                {
                                                    "input_sources": {"input": "input"},
                                                    "parameters": {
                                                        "workflow_file_path": "workflow_1.json",
                                                        "workflow_format": "json",
                                                    },
                                                }
                                            ),
                                        },
                                    ]
                                },
                            },
                            {
                                "name": "workflow_2_multiply_10x",
                                "templateRef": {
                                    "name": "eai-tools",
                                    "template": "eai-tools",
                                },
                                "arguments": {
                                    "parameters": [
                                        {
                                            "name": "node_type",
                                            "value": "transform_apply_formula",
                                        },
                                        {
                                            "name": "config",
                                            "value": json.dumps(
                                                {
                                                    "input_sources": {
                                                        "input": "run_workflow_1.workflow_1_multiply_10x.workflow_1_multiply_10x.output.parquet"  # noqa: E501
                                                    },
                                                    "parameters": {
                                                        "dataframe_column_name": "colA_times_100",
                                                        "dataframe_formula": "colA_times_10 * 10",
                                                    },
                                                }
                                            ),  # noqa: E501
                                        },
                                    ]
                                },
                                "dependencies": ["run_workflow_1"],
                            },
                        ]
                    },
                },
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
            ],
        },
    }

    # Write workflow_2 to file
    workflow_2_path = workflow_file_dir / "workflow_2.json"
    workflow_2_path.write_text(json.dumps(workflow_2, indent=2))

    # Create input dataframe
    input_df = pd.DataFrame({"colA": [1, 2, 3]})

    # Execute workflow_2
    msg = ServiceMessage(
        data={"input_data": ServiceData(uri="input", dataframe=input_df)}
    )
    config = ServiceConfig(
        parameters={"workflow_file_path": "workflow_2.json", "workflow_format": "json"},
        input_sources={"input": "input_data"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    result_msg = tools["execute_workflow_file"](msg, config)

    # Verify the response structure
    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe

    # Should have 2 nodes: run_workflow_1 and workflow_2_multiply_10x
    assert len(nodes_df) == 2
    assert set(nodes_df["name"]) == {"run_workflow_1", "workflow_2_multiply_10x"}

    # Both nodes should have succeeded
    for _, row in nodes_df.iterrows():
        assert (
            row["phase"] == "done"
        ), f"Node {row['name']} failed with phase {row['phase']}"

    # Check the final output
    final_output_key = "workflow_2_multiply_10x.workflow_2_multiply_10x.output.parquet"
    assert (
        final_output_key in result_msg.data
    ), f"Missing final output key. Available keys: {list(result_msg.data.keys())}"

    final_output_df = result_msg.data[final_output_key].dataframe

    # Verify the dataframe has the expected columns
    expected_columns = {"colA", "colA_times_10", "colA_times_100"}
    assert (
        set(final_output_df.columns) == expected_columns
    ), f"Unexpected columns: {list(final_output_df.columns)}"

    # Verify the values
    assert list(final_output_df["colA"]) == [1, 2, 3]
    assert list(final_output_df["colA_times_10"]) == [10, 20, 30]
    assert list(final_output_df["colA_times_100"]) == [100, 200, 300]

    # Also check intermediate output from run_workflow_1 if available
    intermediate_key = (
        "run_workflow_1.workflow_1_multiply_10x.workflow_1_multiply_10x.output.parquet"
    )
    if intermediate_key in result_msg.data:
        intermediate_df = result_msg.data[intermediate_key].dataframe
        assert set(intermediate_df.columns) == {"colA", "colA_times_10"}
        assert list(intermediate_df["colA"]) == [1, 2, 3]
        assert list(intermediate_df["colA_times_10"]) == [10, 20, 30]
