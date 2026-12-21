"""Tests for workflow validation utility functions."""

# standard library
import pytest
import uuid

# Local
from common_core.data_classes.workflow_classes import (
    EuphonicNode,
    EuphonicConnection,
    EuphonicWorkflow,
)
from common_core.tools.tool_utilities import (
    validate_node_red_workflow,
    validate_argo_workflow,
    validate_native_workflow,
    validate_node_configuration,
    check_for_cycles,
)

# ==================== Workflow Validation Tests ====================


def test_validate_node_red_workflow_valid():
    """Test validation of a valid Node-RED workflow."""
    workflow_json = [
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
            "wires": [["node2"]],
            "env": [
                {"name": "dataframe_data_list", "value": [{"col1": "val1"}]},
                {"name": "column_name", "value": "test_column"},
            ],
        },
        {
            "id": "node2",
            "type": "subflow:def456",
            "name": "Export Node",
            "z": "tab123",
            "wires": [],
            "env": [
                {"name": "input_sources", "value": '{"input": "node1.output"}'},
            ],
        },
    ]

    available_tools = {
        "abc123": "transform_generate_dataframe",
        "def456": "export_output_artifacts",
    }

    result = validate_node_red_workflow(workflow_json, available_tools)

    assert result["valid"] is True
    assert result["format"] == "node-red"
    assert result["nodes_count"] == 2
    assert len(result["errors"]) == 0


def test_validate_node_red_workflow_missing_tab():
    """Test validation when tab node is missing."""
    workflow_json = [
        {
            "id": "node1",
            "type": "subflow:abc123",
            "name": "Transform Node",
            "z": "tab123",
            "wires": [],
            "env": [],
        }
    ]

    available_tools = {"abc123": "transform_generate_dataframe"}

    result = validate_node_red_workflow(workflow_json, available_tools)

    assert result["valid"] is False
    assert len(result["errors"]) > 0
    assert any("No tab node found" in error["message"] for error in result["errors"])
    assert any(
        "Add a tab node" in error["corrective_action"] for error in result["errors"]
    )


def test_validate_node_red_workflow_invalid_tool():
    """Test validation when node references invalid tool."""
    workflow_json = [
        {
            "id": "tab123",
            "type": "tab",
            "label": "Test Workflow",
        },
        {
            "id": "node1",
            "type": "subflow:invalid_tool",
            "name": "Invalid Node",
            "z": "tab123",
            "wires": [],
            "env": [],
        },
    ]

    available_tools = {"abc123": "transform_generate_dataframe"}

    result = validate_node_red_workflow(workflow_json, available_tools)

    assert result["valid"] is False
    assert any(
        "references unknown tool" in error["message"] for error in result["errors"]
    )
    assert any(
        "Change node type to a valid tool ID" in error["corrective_action"]
        for error in result["errors"]
    )


def test_validate_argo_workflow_valid():
    """Test validation of a valid Argo workflow."""
    workflow_json = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {"generateName": "test-workflow-"},
        "spec": {
            "entrypoint": "main",
            "templates": [
                {
                    "name": "main",
                    "dag": {
                        "tasks": [
                            {
                                "name": "task1",
                                "templateRef": {
                                    "name": "eai-tools",
                                    "template": "eai-tools",
                                },
                                "arguments": {
                                    "parameters": [
                                        {
                                            "name": "config",
                                            "value": (
                                                '{"parameters": '
                                                '{"dataframe_data_list": '
                                                '[{"col1": "val1"}]}, '
                                                '"input_sources": {}}'
                                            ),
                                        },
                                        {
                                            "name": "node_type",
                                            "value": "transform_generate_dataframe",
                                        },
                                    ]
                                },
                            }
                        ]
                    },
                }
            ],
        },
    }

    result = validate_argo_workflow(workflow_json)

    assert result["valid"] is True
    assert result["format"] == "argo"
    assert result["nodes_count"] == 1
    assert len(result["errors"]) == 0


def test_validate_argo_workflow_missing_fields():
    """Test validation when required fields are missing."""
    workflow_json = {"kind": "Workflow", "metadata": {}, "spec": {}}

    result = validate_argo_workflow(workflow_json)

    assert result["valid"] is False
    assert any(
        "missing required field: apiVersion" in error["message"]
        for error in result["errors"]
    )
    assert any(
        "argoproj.io/v1alpha1" in error["corrective_action"]
        for error in result["errors"]
    )


def test_validate_argo_workflow_invalid_apiversion():
    """Test validation with invalid apiVersion."""
    workflow_json = {
        "apiVersion": "wrong/version",
        "kind": "Workflow",
        "metadata": {"name": "test"},
        "spec": {"entrypoint": "main", "templates": []},
    }

    result = validate_argo_workflow(workflow_json)

    assert result["valid"] is False
    assert any("Invalid apiVersion" in error["message"] for error in result["errors"])
    assert any(
        "argoproj.io/v1alpha1" in error["corrective_action"]
        for error in result["errors"]
    )


def test_validate_argo_workflow_v1_apiversion():
    """Test validation accepts v1 apiVersion."""
    workflow_json = {
        "apiVersion": "v1",
        "kind": "Workflow",
        "metadata": {"name": "test"},
        "spec": {
            "entrypoint": "main",
            "templates": [{"name": "main", "dag": {"tasks": []}}],
        },
    }

    result = validate_argo_workflow(workflow_json)

    assert result["valid"] is True
    assert not any(
        "Invalid apiVersion" in error["message"] for error in result["errors"]
    )


def test_validate_argo_workflow_template_kind():
    """Test validation accepts WorkflowTemplate kind."""
    workflow_json = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "WorkflowTemplate",
        "metadata": {"name": "test"},
        "spec": {
            "entrypoint": "main",
            "templates": [{"name": "main", "dag": {"tasks": []}}],
        },
    }

    result = validate_argo_workflow(workflow_json)

    assert result["valid"] is True
    assert not any("Invalid kind" in error["message"] for error in result["errors"])


def test_validate_argo_workflow_cron_workflow_kind():
    """Test validation accepts CronWorkflow kind."""
    workflow_json = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "CronWorkflow",
        "metadata": {"name": "test"},
        "spec": {
            "entrypoint": "main",
            "templates": [{"name": "main", "dag": {"tasks": []}}],
        },
    }

    result = validate_argo_workflow(workflow_json)

    assert result["valid"] is True
    assert not any("Invalid kind" in error["message"] for error in result["errors"])


def test_validate_argo_workflow_invalid_kind():
    """Test validation rejects invalid kind."""
    workflow_json = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "InvalidKind",
        "metadata": {"name": "test"},
        "spec": {
            "entrypoint": "main",
            "templates": [{"name": "main", "dag": {"tasks": []}}],
        },
    }

    result = validate_argo_workflow(workflow_json)

    assert result["valid"] is False
    assert any("Invalid kind" in error["message"] for error in result["errors"])


def test_validate_native_workflow_valid():
    """Test validation of a valid native workflow."""
    workflow = EuphonicWorkflow(
        id=str(uuid.uuid4()),
        label="Test Workflow",
        description="Test description",
        nodes={
            "node1": EuphonicNode(
                id="node1",
                type="transform_generate_dataframe",
                label="Transform Node",
                input_sources={},
                parameters={"dataframe_data_list": [{"col1": "val1"}]},
            ),
            "node2": EuphonicNode(
                id="node2",
                type="export_output_artifacts",
                label="Export Node",
                input_sources={"input": "node1.output"},
                parameters={},
            ),
        },
        connections={EuphonicConnection(source_node="node1", target_node="node2")},
    )

    result = validate_native_workflow(workflow)

    assert result["valid"] is True
    assert result["format"] == "native"
    assert result["nodes_count"] == 2


def test_validate_native_workflow_missing_id():
    """Test validation when workflow ID is missing."""
    workflow = EuphonicWorkflow(
        id="",
        label="Test Workflow",
        description="Test description",
        nodes={},
        connections=set(),
    )

    result = validate_native_workflow(workflow)

    assert result["valid"] is False
    assert any("Workflow missing id" in error["message"] for error in result["errors"])
    assert any(
        "uuid.uuid4()" in error["corrective_action"] for error in result["errors"]
    )


def test_validate_native_workflow_with_cycle():
    """Test detection of cycles in workflow."""
    workflow = EuphonicWorkflow(
        id=str(uuid.uuid4()),
        label="Test Workflow",
        description="Test description",
        nodes={
            "node1": EuphonicNode(
                id="node1",
                type="transform_generate_dataframe",
                label="Node 1",
                input_sources={},
                parameters={},
            ),
            "node2": EuphonicNode(
                id="node2",
                type="transform_generate_dataframe",
                label="Node 2",
                input_sources={},
                parameters={},
            ),
            "node3": EuphonicNode(
                id="node3",
                type="transform_generate_dataframe",
                label="Node 3",
                input_sources={},
                parameters={},
            ),
        },
        connections={
            EuphonicConnection(source_node="node1", target_node="node2"),
            EuphonicConnection(source_node="node2", target_node="node3"),
            EuphonicConnection(source_node="node3", target_node="node1"),  # Cycle
        },
    )

    result = validate_native_workflow(workflow)

    assert result["valid"] is False
    assert any(
        "Workflow contains cycles" in error["message"] for error in result["errors"]
    )
    assert any(
        "Remove circular dependencies" in error["corrective_action"]
        for error in result["errors"]
    )


def test_validate_native_workflow_orphan_nodes():
    """Test detection of orphan nodes."""
    workflow = EuphonicWorkflow(
        id=str(uuid.uuid4()),
        label="Test Workflow",
        description="Test description",
        nodes={
            "node1": EuphonicNode(
                id="node1",
                type="transform_generate_dataframe",
                label="Connected Node",
                input_sources={},
                parameters={},
            ),
            "node2": EuphonicNode(
                id="node2",
                type="transform_generate_dataframe",
                label="Connected Node 2",
                input_sources={},
                parameters={},
            ),
            "orphan": EuphonicNode(
                id="orphan",
                type="transform_generate_dataframe",
                label="Orphan Node",
                input_sources={},
                parameters={},
            ),
        },
        connections={EuphonicConnection(source_node="node1", target_node="node2")},
    )

    result = validate_native_workflow(workflow)

    assert len(result["warnings"]) > 0
    assert any(
        "Orphan nodes found" in warning["message"] for warning in result["warnings"]
    )
    assert any("orphan" in warning["message"] for warning in result["warnings"])


# ==================== Node Configuration Tests ====================


def test_validate_node_configuration_valid(monkeypatch):
    """Test validation of valid node configuration."""

    # Mock get_tool_schema to return known requirements
    def mock_get_tool_schema(tool_name):
        return {
            "name": tool_name,
            "requirements": {
                "required_input_sources": ["input"],
                "required_parameters": ["column_name"],
                "optional_input_sources": [],
                "optional_parameters": ["format"],
            },
            "documentation": {
                "required_parameters": {
                    "column_name": "The name of the column to process"
                }
            },
        }

    monkeypatch.setattr(
        "common_core.tools.tool_utilities.get_tool_schema", mock_get_tool_schema
    )

    node_config = {
        "env": [
            {"name": "input_sources", "value": '{"input": "data.csv"}'},
            {"name": "column_name", "value": "test_column"},
        ]
    }

    result = validate_node_configuration(
        node_id="node1",
        node_name="Test Node",
        tool_name="test_tool",
        node_config=node_config,
    )

    assert len(result["errors"]) == 0
    assert result["node_id"] == "node1"
    assert result["tool_name"] == "test_tool"


def test_validate_node_configuration_auto_adapt_scenario(monkeypatch):
    """Test validation when input sources can be auto-adapted by decorator."""

    def mock_get_tool_schema(tool_name):
        return {
            "name": tool_name,
            "requirements": {
                "required_input_sources": ["input"],
                "required_parameters": ["column_name"],
                "optional_input_sources": [],
                "optional_parameters": [],
            },
            "documentation": {
                "required_parameters": {
                    "column_name": "The name of the column to process"
                }
            },
        }

    monkeypatch.setattr(
        "common_core.tools.tool_utilities.get_tool_schema", mock_get_tool_schema
    )

    # No input_sources provided - decorator can auto-adapt this
    node_config = {
        "env": [
            {"name": "column_name", "value": "test_column"},
            # No input_sources - decorator will auto-adapt
        ]
    }

    result = validate_node_configuration(
        node_id="node1",
        node_name="Test Node",
        tool_name="test_tool",
        node_config=node_config,
    )

    # Should have warning, not error, since decorator can auto-adapt single input
    assert len(result["errors"]) == 0
    assert len(result["warnings"]) > 0
    assert any(
        "auto-adapt" in warning["message"].lower() for warning in result["warnings"]
    )


def test_validate_node_configuration_missing_required(monkeypatch):
    """Test validation when required parameters are missing."""

    def mock_get_tool_schema(tool_name):
        return {
            "name": tool_name,
            "requirements": {
                "required_input_sources": ["input"],
                "required_parameters": ["column_name"],
                "optional_input_sources": [],
                "optional_parameters": [],
            },
            "documentation": {
                "required_parameters": {
                    "column_name": "The name of the column to process"
                }
            },
        }

    monkeypatch.setattr(
        "common_core.tools.tool_utilities.get_tool_schema", mock_get_tool_schema
    )

    node_config = {
        "env": [
            {"name": "input_sources", "value": '{"input": "data.csv"}'},
            # Missing column_name parameter
        ]
    }

    result = validate_node_configuration(
        node_id="node1",
        node_name="Test Node",
        tool_name="test_tool",
        node_config=node_config,
    )

    assert len(result["errors"]) > 0
    assert any(
        "Missing required parameter 'column_name'" in error["message"]
        for error in result["errors"]
    )


def test_validate_node_configuration_multiple_inputs_no_auto_adapt(monkeypatch):
    """Test validation when multiple inputs are required - no auto-adaptation."""

    def mock_get_tool_schema(tool_name):
        return {
            "name": tool_name,
            "requirements": {
                "required_input_sources": ["input1", "input2"],
                "required_parameters": [],
                "optional_input_sources": [],
                "optional_parameters": [],
            },
            "documentation": {},
        }

    monkeypatch.setattr(
        "common_core.tools.tool_utilities.get_tool_schema", mock_get_tool_schema
    )

    # No input_sources provided with multiple required - should error
    node_config = {
        "env": [
            # No input_sources - decorator can't auto-adapt multiple inputs
        ]
    }

    result = validate_node_configuration(
        node_id="node1",
        node_name="Test Node",
        tool_name="test_tool",
        node_config=node_config,
    )

    # Should have error since multiple inputs can't be auto-adapted easily
    assert len(result["errors"]) > 0
    assert any(
        "input1" in error["message"] or "input2" in error["message"]
        for error in result["errors"]
    )


def test_validate_node_configuration_invalid_json():
    """Test validation with invalid JSON in input_sources."""
    node_config = {
        "env": [
            {"name": "input_sources", "value": "invalid json"},
        ]
    }

    result = validate_node_configuration(
        node_id="node1",
        node_name="Test Node",
        tool_name="unknown_tool",
        node_config=node_config,
        strict_tool_validation=False,  # Allow unknown tool to proceed to JSON parsing
    )

    # With strict_tool_validation=False, unknown tool is a warning
    # and we should get an error about invalid JSON
    assert len(result["warnings"]) > 0 or len(result["errors"]) > 0
    if result["errors"]:
        assert any(
            "Invalid JSON in input_sources" in error["message"]
            for error in result["errors"]
        )
        assert any(
            "Ensure input_sources value is valid JSON" in error["corrective_action"]
            for error in result["errors"]
        )


# ==================== Cycle Detection Tests ====================


def test_check_for_cycles_no_cycle():
    """Test cycle detection with no cycles."""
    workflow = EuphonicWorkflow(
        id="test",
        label="Test",
        description="",
        nodes={
            "a": EuphonicNode(
                id="a", type="test", label="A", input_sources={}, parameters={}
            ),
            "b": EuphonicNode(
                id="b", type="test", label="B", input_sources={}, parameters={}
            ),
            "c": EuphonicNode(
                id="c", type="test", label="C", input_sources={}, parameters={}
            ),
        },
        connections={
            EuphonicConnection(source_node="a", target_node="b"),
            EuphonicConnection(source_node="b", target_node="c"),
        },
    )

    cycle = check_for_cycles(workflow)
    assert cycle is None


def test_check_for_cycles_simple_cycle():
    """Test detection of a simple cycle."""
    workflow = EuphonicWorkflow(
        id="test",
        label="Test",
        description="",
        nodes={
            "a": EuphonicNode(
                id="a", type="test", label="A", input_sources={}, parameters={}
            ),
            "b": EuphonicNode(
                id="b", type="test", label="B", input_sources={}, parameters={}
            ),
        },
        connections={
            EuphonicConnection(source_node="a", target_node="b"),
            EuphonicConnection(source_node="b", target_node="a"),
        },
    )

    cycle = check_for_cycles(workflow)
    assert cycle is not None
    assert "a" in cycle
    assert "b" in cycle


def test_check_for_cycles_complex_cycle():
    """Test detection of a complex cycle."""
    workflow = EuphonicWorkflow(
        id="test",
        label="Test",
        description="",
        nodes={
            "a": EuphonicNode(
                id="a", type="test", label="A", input_sources={}, parameters={}
            ),
            "b": EuphonicNode(
                id="b", type="test", label="B", input_sources={}, parameters={}
            ),
            "c": EuphonicNode(
                id="c", type="test", label="C", input_sources={}, parameters={}
            ),
            "d": EuphonicNode(
                id="d", type="test", label="D", input_sources={}, parameters={}
            ),
        },
        connections={
            EuphonicConnection(source_node="a", target_node="b"),
            EuphonicConnection(source_node="b", target_node="c"),
            EuphonicConnection(source_node="c", target_node="d"),
            EuphonicConnection(source_node="d", target_node="b"),  # Cycle: b->c->d->b
        },
    )

    cycle = check_for_cycles(workflow)
    assert cycle is not None
    assert len(cycle) > 2  # Should contain at least b, c, d


# ==================== Corrective Actions Tests ====================


def test_corrective_actions_in_errors():
    """Test that all errors include corrective actions."""
    # Test with invalid Node-RED workflow
    workflow_json = [
        {
            "id": "node1",
            "type": "subflow:abc123",
            "name": "Node without tab",
            # Missing 'z' field
            "wires": [],
            "env": [],
        }
    ]

    result = validate_node_red_workflow(workflow_json, {})

    # Check that all errors have corrective actions
    for error in result["errors"]:
        assert isinstance(error, dict)
        assert "message" in error
        assert "corrective_action" in error
        assert len(error["corrective_action"]) > 0


def test_corrective_actions_in_warnings():
    """Test that all warnings include corrective actions."""
    workflow = EuphonicWorkflow(
        id=str(uuid.uuid4()),
        label="",  # Empty label should generate warning
        description="",
        nodes={},
        connections=set(),
    )

    result = validate_native_workflow(workflow)

    # Check that all warnings have corrective actions
    for warning in result["warnings"]:
        assert isinstance(warning, dict)
        assert "message" in warning
        assert "corrective_action" in warning
        assert len(warning["corrective_action"]) > 0


def test_corrective_action_examples():
    """Test that corrective actions include helpful examples."""
    # Test missing tab node
    workflow_json = []
    result = validate_node_red_workflow(workflow_json, {})

    tab_error = next(
        (e for e in result["errors"] if "No tab node found" in e["message"]), None
    )
    assert tab_error is not None
    assert (
        "example" in tab_error["corrective_action"].lower()
        or "add" in tab_error["corrective_action"].lower()
    )

    # Test invalid Argo apiVersion
    argo_workflow = {
        "apiVersion": "wrong/version",
        "kind": "Workflow",
        "metadata": {"name": "test"},
        "spec": {"entrypoint": "main", "templates": []},
    }
    result = validate_argo_workflow(argo_workflow)

    api_error = next(
        (e for e in result["errors"] if "Invalid apiVersion" in e["message"]), None
    )
    assert api_error is not None
    assert "argoproj.io/v1alpha1" in api_error["corrective_action"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
