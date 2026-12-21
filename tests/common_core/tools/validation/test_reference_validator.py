"""Tests for input reference validation."""

import pytest

from common_core.tools.validation.reference_validator import (
    validate_input_references,
    find_orphan_nodes,
    _is_valid_reference,
    _extract_node_name,
    _extract_node_name_with_context,
)


class TestValidReferences:
    """Tests for valid input references."""

    def test_standard_output_reference(self):
        """Standard output.parquet reference should pass."""
        available = {"node1", "node2"}
        errors = validate_input_references(
            node_id="test-node",
            input_sources={"input": "node1.output.parquet"},
            available_node_names=available,
        )
        assert errors == []

    def test_custom_output_key(self):
        """Custom output key should pass."""
        available = {"data-source"}
        errors = validate_input_references(
            node_id="test-node",
            input_sources={"input": "data-source.report.parquet"},
            available_node_names=available,
        )
        assert errors == []

    def test_multiple_valid_inputs(self):
        """Multiple valid inputs should all pass."""
        available = {"node1", "node2", "node3"}
        errors = validate_input_references(
            node_id="test-node",
            input_sources={
                "input1": "node1.output.parquet",
                "input2": "node2.output.parquet",
            },
            available_node_names=available,
        )
        assert errors == []

    def test_empty_input_sources(self):
        """Empty input sources should pass."""
        errors = validate_input_references(
            node_id="test-node",
            input_sources={},
            available_node_names={"node1"},
        )
        assert errors == []


class TestInvalidReferences:
    """Tests for invalid input references."""

    def test_nonexistent_node(self):
        """Reference to nonexistent node should error."""
        available = {"node1", "node2"}
        errors = validate_input_references(
            node_id="test-node",
            input_sources={"input": "nonexistent.output.parquet"},
            available_node_names=available,
        )
        assert len(errors) == 1
        assert "nonexistent" in errors[0]["message"]

    def test_typo_in_node_name(self):
        """Typo in node name should error."""
        available = {"get-data"}
        errors = validate_input_references(
            node_id="test-node",
            input_sources={"input": "get-dta.output.parquet"},  # typo
            available_node_names=available,
        )
        assert len(errors) == 1

    def test_multiple_invalid(self):
        """Multiple invalid references should all error."""
        available = {"node1"}
        errors = validate_input_references(
            node_id="test-node",
            input_sources={
                "input1": "bad1.output.parquet",
                "input2": "bad2.output.parquet",
            },
            available_node_names=available,
        )
        assert len(errors) == 2

    def test_mixed_valid_invalid(self):
        """Mix of valid and invalid should only error on invalid."""
        available = {"node1"}
        errors = validate_input_references(
            node_id="test-node",
            input_sources={
                "valid": "node1.output.parquet",
                "invalid": "nonexistent.output.parquet",
            },
            available_node_names=available,
        )
        assert len(errors) == 1
        assert "nonexistent" in errors[0]["message"]


class TestExtractNodeName:
    """Tests for node name extraction."""

    def test_standard_format(self):
        """Standard format should extract node name."""
        assert _extract_node_name("node1.output.parquet") == "node1"

    def test_hyphenated_name(self):
        """Hyphenated names should work."""
        assert _extract_node_name("get-data-source.output.parquet") == "get-data-source"

    def test_custom_output_key(self):
        """Custom output keys should still extract node name."""
        assert _extract_node_name("transform.report.parquet") == "transform"

    def test_empty_string(self):
        """Empty string should return None."""
        assert _extract_node_name("") is None

    def test_no_dots(self):
        """String without dots should return None."""
        assert _extract_node_name("nodename") is None

    def test_single_dot(self):
        """Single dot should extract first part."""
        assert _extract_node_name("node.parquet") == "node"


class TestIsValidReference:
    """Tests for reference validation helper."""

    def test_valid_reference(self):
        """Valid reference should return True."""
        assert _is_valid_reference("node1.output.parquet", {"node1", "node2"})

    def test_invalid_reference(self):
        """Invalid reference should return False."""
        assert not _is_valid_reference("bad.output.parquet", {"node1", "node2"})

    def test_empty_available(self):
        """Empty available set should return False."""
        assert not _is_valid_reference("node1.output.parquet", set())

    def test_dotted_node_name(self):
        """Node names containing dots should be matched correctly."""
        available = {"node.name", "node.name.nested", "other"}
        assert _is_valid_reference("node.name.output.parquet", available)
        assert _is_valid_reference("node.name.nested.output.parquet", available)
        assert _is_valid_reference("node.name.nested.output", available)

    def test_longest_match_wins(self):
        """When multiple nodes match as prefix, longest should win."""
        available = {"node", "node.name"}
        # "node.name.output" should match "node.name", not "node"
        assert _is_valid_reference("node.name.output.parquet", available)


class TestExtractNodeNameWithContext:
    """Tests for context-aware node name extraction."""

    def test_simple_node_name(self):
        """Simple node name should be extracted."""
        available = {"node1", "node2"}
        assert (
            _extract_node_name_with_context("node1.output.parquet", available)
            == "node1"
        )

    def test_dotted_node_name(self):
        """Node name with dots should be extracted correctly."""
        available = {"node.name", "other"}
        assert (
            _extract_node_name_with_context("node.name.output.parquet", available)
            == "node.name"
        )

    def test_deeply_nested_node_name(self):
        """Deeply nested node name should be extracted."""
        available = {"a.b.c.d", "a", "a.b"}
        assert (
            _extract_node_name_with_context("a.b.c.d.output.parquet", available)
            == "a.b.c.d"
        )

    def test_longest_match(self):
        """Should return longest matching node name."""
        available = {"node", "node.name", "node.name.deep"}
        assert (
            _extract_node_name_with_context("node.name.deep.output", available)
            == "node.name.deep"
        )
        assert (
            _extract_node_name_with_context("node.name.output", available)
            == "node.name"
        )
        assert _extract_node_name_with_context("node.output", available) == "node"

    def test_no_match(self):
        """Non-matching reference should return None."""
        available = {"node1", "node2"}
        assert (
            _extract_node_name_with_context("unknown.output.parquet", available) is None
        )

    def test_empty_available(self):
        """Empty available set should return None."""
        assert _extract_node_name_with_context("node.output.parquet", set()) is None

    def test_empty_source_ref(self):
        """Empty source ref should return None."""
        assert _extract_node_name_with_context("", {"node"}) is None

    def test_without_parquet_extension(self):
        """References without .parquet should still work."""
        available = {"node.name"}
        assert (
            _extract_node_name_with_context("node.name.output", available)
            == "node.name"
        )

    def test_custom_output_key(self):
        """Custom output keys should work."""
        available = {"transform"}
        assert (
            _extract_node_name_with_context("transform.report.parquet", available)
            == "transform"
        )


class TestErrorMessages:
    """Tests for error message quality."""

    def test_error_contains_node_id(self):
        """Error should mention the node being validated."""
        errors = validate_input_references(
            node_id="my-node",
            input_sources={"input": "bad.output.parquet"},
            available_node_names=set(),
        )
        assert "my-node" in errors[0]["message"]

    def test_error_contains_input_key(self):
        """Error should mention which input is invalid."""
        errors = validate_input_references(
            node_id="test",
            input_sources={"my-input": "bad.output.parquet"},
            available_node_names=set(),
        )
        assert "my-input" in errors[0]["message"]

    def test_error_contains_source_ref(self):
        """Error should mention the invalid reference."""
        errors = validate_input_references(
            node_id="test",
            input_sources={"input": "bad-ref.output.parquet"},
            available_node_names=set(),
        )
        assert "bad-ref" in errors[0]["message"]

    def test_error_has_corrective_action(self):
        """Error should have corrective action."""
        errors = validate_input_references(
            node_id="test",
            input_sources={"input": "bad.output.parquet"},
            available_node_names=set(),
        )
        assert errors[0]["corrective_action"]
        assert len(errors[0]["corrective_action"]) > 0


class TestFindOrphanNodes:
    """Tests for orphan node detection."""

    def test_no_orphans_simple_chain(self):
        """Linear workflow with no orphans."""
        # input_node -> transform -> output
        nodes = {
            "input_node": {"input_sources": {}, "dependencies": []},
            "transform": {
                "input_sources": {"input": "input_node.output.parquet"},
                "dependencies": [],
            },
            "output": {
                "input_sources": {"input": "transform.output.parquet"},
                "dependencies": [],
            },
        }
        input_nodes = {"input_node"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == []

    def test_no_orphans_with_dependencies(self):
        """Workflow using explicit dependencies."""
        nodes = {
            "input_node": {"input_sources": {}, "dependencies": []},
            "transform": {"input_sources": {}, "dependencies": ["input_node"]},
        }
        input_nodes = {"input_node"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == []

    def test_orphan_no_connection(self):
        """Node with no connection to input is orphaned."""
        nodes = {
            "input_node": {"input_sources": {}, "dependencies": []},
            "connected": {
                "input_sources": {"input": "input_node.output.parquet"},
                "dependencies": [],
            },
            "orphan": {
                "input_sources": {"input": "nonexistent.output.parquet"},
                "dependencies": [],
            },
        }
        input_nodes = {"input_node"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == ["orphan"]

    def test_orphan_island(self):
        """Group of nodes disconnected from input forms an island."""
        nodes = {
            "input_node": {"input_sources": {}, "dependencies": []},
            "connected": {
                "input_sources": {"input": "input_node.output.parquet"},
                "dependencies": [],
            },
            # Island - these reference each other but not input_node
            "island1": {
                "input_sources": {"input": "island2.output.parquet"},
                "dependencies": [],
            },
            "island2": {
                "input_sources": {"input": "island1.output.parquet"},
                "dependencies": [],
            },
        }
        input_nodes = {"input_node"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert set(orphans) == {"island1", "island2"}

    def test_multiple_input_nodes(self):
        """Multiple input nodes should all be valid roots."""
        nodes = {
            "db_source": {"input_sources": {}, "dependencies": []},
            "api_source": {"input_sources": {}, "dependencies": []},
            "merge": {
                "input_sources": {
                    "db": "db_source.output.parquet",
                    "api": "api_source.output.parquet",
                },
                "dependencies": [],
            },
        }
        input_nodes = {"db_source", "api_source"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == []

    def test_empty_nodes(self):
        """Empty nodes dict should return empty list."""
        orphans = find_orphan_nodes({}, set())
        assert orphans == []

    def test_single_input_node(self):
        """Single input node alone should not be orphaned."""
        nodes = {"input_node": {"input_sources": {}, "dependencies": []}}
        input_nodes = {"input_node"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == []

    def test_diamond_dependency(self):
        """Diamond pattern should have no orphans."""
        #       input
        #      /     \
        #    left   right
        #      \     /
        #       merge
        nodes = {
            "input": {"input_sources": {}, "dependencies": []},
            "left": {
                "input_sources": {"input": "input.output.parquet"},
                "dependencies": [],
            },
            "right": {
                "input_sources": {"input": "input.output.parquet"},
                "dependencies": [],
            },
            "merge": {
                "input_sources": {
                    "left": "left.output.parquet",
                    "right": "right.output.parquet",
                },
                "dependencies": [],
            },
        }
        input_nodes = {"input"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == []

    def test_mixed_dependencies_and_input_sources(self):
        """Nodes can be connected via either mechanism."""
        nodes = {
            "input": {"input_sources": {}, "dependencies": []},
            "via_input_source": {
                "input_sources": {"input": "input.output.parquet"},
                "dependencies": [],
            },
            "via_dependency": {"input_sources": {}, "dependencies": ["input"]},
            "mixed": {
                "input_sources": {"data": "via_input_source.output.parquet"},
                "dependencies": ["via_dependency"],
            },
        }
        input_nodes = {"input"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == []

    def test_dotted_node_names(self):
        """Node names with dots should be handled correctly."""
        nodes = {
            "input.source": {"input_sources": {}, "dependencies": []},
            "transform.step": {
                "input_sources": {"input": "input.source.output.parquet"},
                "dependencies": [],
            },
            "output.final": {
                "input_sources": {"input": "transform.step.output.parquet"},
                "dependencies": [],
            },
        }
        input_nodes = {"input.source"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == []

    def test_dotted_node_names_orphan_detection(self):
        """Orphan detection should work with dotted node names."""
        nodes = {
            "input.source": {"input_sources": {}, "dependencies": []},
            "connected.node": {
                "input_sources": {"input": "input.source.output.parquet"},
                "dependencies": [],
            },
            "orphan.node": {
                "input_sources": {"input": "nonexistent.output.parquet"},
                "dependencies": [],
            },
        }
        input_nodes = {"input.source"}
        orphans = find_orphan_nodes(nodes, input_nodes)
        assert orphans == ["orphan.node"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
