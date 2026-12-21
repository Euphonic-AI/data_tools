"""Input source reference validation."""

from typing import Dict, List, Set, Optional

import networkx as nx


def validate_input_references(
    node_id: str,
    input_sources: Dict[str, str],
    available_node_names: Set[str],
) -> List[Dict[str, str]]:
    """
    Validate that input sources reference valid upstream nodes.

    Args:
        node_id: The node being validated
        input_sources: Map of input key to source reference (e.g., {"input": "node1.output.parquet"})
        available_node_names: Set of valid upstream node names

    Returns:
        List of error dicts (empty if all references are valid)
    """
    errors: List[Dict[str, str]] = []

    for input_key, source_ref in input_sources.items():
        if not _is_valid_reference(source_ref, available_node_names):
            errors.append(_reference_error(node_id, input_key, source_ref))

    return errors


def _is_valid_reference(source_ref: str, available_node_names: Set[str]) -> bool:
    """
    Check if source_ref references a valid upstream node.

    Accepts patterns like:
    - node-name.output.parquet (standard)
    - node-name.custom-key.parquet (custom output key)
    - node.with.dots.output.parquet (node names containing dots)

    Args:
        source_ref: The source reference string
        available_node_names: Set of valid upstream node names

    Returns:
        True if the reference is valid
    """
    node_name = _extract_node_name_with_context(source_ref, available_node_names)
    return node_name is not None


def _extract_node_name_with_context(
    source_ref: str,
    available_node_names: Set[str],
) -> Optional[str]:
    """
    Extract node name from reference using known node names.

    Matches the longest known node name that is a prefix of source_ref.
    This handles node names that contain dots (e.g., "node.name.output.parquet").

    Args:
        source_ref: The source reference (e.g., "node.name.output.parquet")
        available_node_names: Set of valid node names to match against

    Returns:
        The matched node name, or None if no match
    """
    if not source_ref or not available_node_names:
        return None

    # Find all node names that are prefixes of source_ref (followed by '.')
    matches = [
        name for name in available_node_names if source_ref.startswith(name + ".")
    ]

    if not matches:
        return None

    # Return the longest match (handles nested names like "a.b" vs "a")
    return max(matches, key=len)


def _extract_node_name(source_ref: str) -> Optional[str]:
    """
    Extract node name from reference (fallback without context).

    This is a best-effort extraction when node names are unknown.
    For accurate extraction with dotted node names, use _extract_node_name_with_context().

    Args:
        source_ref: The source reference string

    Returns:
        The node name, or None if pattern doesn't match
    """
    if not source_ref:
        return None

    parts = source_ref.split(".")
    # Expect at least: node-name.output.parquet (3 parts)
    # or node-name.key.parquet (3 parts)
    if len(parts) >= 2:
        return parts[0]

    return None


def _reference_error(node_id: str, input_key: str, source_ref: str) -> Dict[str, str]:
    """Create an error dict for an invalid reference."""
    node_name = _extract_node_name(source_ref) or source_ref
    return {
        "message": (
            f"Node '{node_id}': Input '{input_key}' references "
            f"invalid output '{source_ref}'"
        ),
        "corrective_action": (
            f"Ensure '{node_name}' is a valid upstream node in the workflow. "
            f"Check for typos in the node name or verify the node exists."
        ),
    }


def find_orphan_nodes(
    nodes: Dict[str, Dict],
    input_nodes: Set[str],
) -> List[str]:
    """
    Find nodes that are not connected to any input node using networkx.

    A node is orphaned if it requires inputs but has no path back to an input node
    (a node with no required inputs, like a data source).

    Args:
        nodes: Dict mapping node_name to node info with keys:
               - 'input_sources': Dict[str, str] of input references
               - 'dependencies': List[str] of explicit dependencies
        input_nodes: Set of node names that have no required inputs (data sources)

    Returns:
        List of orphaned node names
    """
    if not nodes:
        return []

    # Build directed graph using networkx
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes.keys())

    for node_name, node_info in nodes.items():
        # Add edges from dependencies to this node
        for dep in node_info.get("dependencies", []):
            if dep in nodes:
                graph.add_edge(dep, node_name)

        # Add edges from input source nodes to this node
        for source_ref in node_info.get("input_sources", {}).values():
            source_node = _extract_node_name_with_context(source_ref, set(nodes.keys()))
            if source_node:
                graph.add_edge(source_node, node_name)

    # Find all nodes reachable from input nodes
    reachable: Set[str] = set()
    for input_node in input_nodes:
        if input_node in graph:
            reachable.add(input_node)
            reachable.update(nx.descendants(graph, input_node))

    # Orphans are non-input nodes not reachable from any input
    orphans = [n for n in nodes if n not in reachable and n not in input_nodes]

    return sorted(orphans)
