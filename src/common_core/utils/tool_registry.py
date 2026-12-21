"""Tool registry for common_core tools.

This module provides a centralized registry for all tools, avoiding circular imports
by keeping the registry separate from tool implementations.
"""

from typing import Callable, Dict

_tools_registry: Dict[str, Callable] = {}


def register_tool(name: str, func: Callable) -> None:
    """Register a tool function with the given name."""
    _tools_registry[name] = func


def get_tool(name: str) -> Callable:
    """Get a tool function by name."""
    # Ensure all tools are imported to populate the registry, by importing
    # all tools.
    # This runs the tool decorators, which calls `register_tool`
    # to add them to the global registry. We do this in here so you can
    # import individual common_core tools without having to import all the
    # others.
    # TODO: instead of having global tool registry, could we get an instance of a registry?
    from common_core.tools import tools  # noqa: F401

    if name not in _tools_registry:
        raise KeyError(f"Tool '{name}' not found in registry")
    return _tools_registry[name]


def get_all_tools() -> Dict[str, Callable]:
    """Get all registered tools."""
    return _tools_registry.copy()


def tool_exists(name: str) -> bool:
    """Check if a tool is registered."""
    return name in _tools_registry


def unregister_tool(name: str) -> None:
    """Unregister a tool from the registry.

    Args:
        name: The name of the tool to unregister

    Note:
        This is primarily intended for testing purposes to clean up
        after dynamically registered test tools.
    """
    if name in _tools_registry:
        del _tools_registry[name]
