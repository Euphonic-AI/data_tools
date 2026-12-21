"""Test that all tools using @define_tool decorator are registered."""

import ast
import os
from pathlib import Path
import warnings

import pytest

from common_core.tools import tools
from common_core.utils.logger_utils import get_logger

logger = get_logger(__name__)


def get_decorator_name(decorator):
    """Extract the decorator name from an AST node."""
    if isinstance(decorator, ast.Name):
        return decorator.id
    elif isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name):
        return decorator.func.id
    return None


def get_custom_name(decorator):
    """Extract custom name parameter from @define_tool(name='custom') if present."""
    if isinstance(decorator, ast.Call):
        for keyword in decorator.keywords:
            if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                return keyword.value.value
    return None


def extract_decorated_functions(tree):
    """Extract all functions decorated with @define_tool from an AST tree."""
    decorated_functions = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                decorator_name = get_decorator_name(decorator)
                if decorator_name == "define_tool":
                    # Check if a custom name is provided
                    custom_name = get_custom_name(decorator)
                    tool_name = custom_name if custom_name else node.name
                    decorated_functions.append(
                        {
                            "function_name": node.name,
                            "tool_name": tool_name,
                            "line": node.lineno,
                        }
                    )

    return decorated_functions


def find_tools_in_file(filepath):
    """Find all functions decorated with @define_tool in a Python file."""
    with open(filepath, "r") as f:
        content = f.read()

    try:
        tree = ast.parse(content)
        return extract_decorated_functions(tree)
    except SyntaxError as e:
        # Skip files with syntax errors
        logger.error(f"Syntax error in {filepath}: {e}")
        return []


def test_all_tools_are_registered():
    """Test that all functions with @define_tool decorator are in the tools registry."""
    common_core_dir = Path(__file__).parent.parent.parent.parent / "src" / "common_core"

    # Find all Python files recursively in the common_core module
    python_files = []
    for root, _, files in os.walk(common_core_dir):
        for file in files:
            if file.endswith(".py"):
                # Get relative path from common_core_dir
                full_path = Path(root) / file
                relative_path = full_path.relative_to(common_core_dir)
                python_files.append(relative_path)

    # Collect all tools that should be registered
    expected_tools = {}

    for relative_path in python_files:
        filepath = common_core_dir / relative_path
        tools_in_file = find_tools_in_file(filepath)

        for tool_info in tools_in_file:
            tool_name = tool_info["tool_name"]
            if tool_name in expected_tools:
                # Duplicate tool name - this would be a problem
                raise AssertionError(
                    f"Duplicate tool name '{tool_name}' found in:\n"
                    f"  - {expected_tools[tool_name]['file']} (line {expected_tools[tool_name]['line']})\n"
                    f"  - {relative_path} (line {tool_info['line']})"
                )
            expected_tools[tool_name] = {
                "file": str(relative_path),
                "function": tool_info["function_name"],
                "line": tool_info["line"],
            }

    # Check that all expected tools are in the registry
    missing_tools = []
    for tool_name, tool_info in expected_tools.items():
        if tool_name not in tools:
            missing_tools.append((tool_name, tool_info))

    # Fail with helpful message if any tools are missing
    if missing_tools:
        error_lines = ["The following tools are not in the registry:"]
        error_lines.append(
            "(This usually means the module has not been imported in __init__.py)"
        )
        error_lines.append("")

        for tool_name, tool_info in sorted(missing_tools):
            error_lines.append(
                f"  - {tool_name} (function '{tool_info['function']}' in {tool_info['file']}:{tool_info['line']})"
            )

        error_lines.append("")
        error_lines.append(
            "To fix this, ensure these modules are imported in src/common_core/tools/__init__.py"
        )

        raise AssertionError("\n".join(error_lines))

    # Also check for extra tools in registry (optional sanity check)
    # This helps identify if tools are registered but their files were deleted
    registry_tools = set(tools.keys())
    expected_tool_names = set(expected_tools.keys())
    logger.debug(f"Registered tools: {registry_tools}")
    logger.debug(f"Expected tools: {expected_tool_names}")

    # Note: There might be legitimate extra tools (like those registered manually),
    # so this is just a warning, not a failure
    extra_tools = registry_tools - expected_tool_names

    if extra_tools:
        warnings.warn(
            f"The following tools are in the registry but were not found in scanned files: "
            f"{extra_tools}. This might be expected if they're registered by external packages or manually.",
            UserWarning,
            stacklevel=2,
        )


def test_no_unimported_tool_modules():
    """Test that all modules with @define_tool are imported in __init__.py."""
    # This is a simpler test that just checks if modules are imported
    tools_dir = (
        Path(__file__).parent.parent.parent.parent / "src" / "common_core" / "tools"
    )
    init_file = tools_dir / "__init__.py"

    # Read __init__.py to find imported modules
    with open(init_file, "r") as f:
        init_content = f.read()

    # Files to exclude
    exclude_files = {
        "__init__.py",
        "registry.py",
        "tool_decorator.py",
        "tool_utilities.py",
    }

    # Find all Python files that might have tools
    python_files = [
        f for f in os.listdir(tools_dir) if f.endswith(".py") and f not in exclude_files
    ]

    # Check each file for @define_tool usage
    unimported_modules = []
    for filename in python_files:
        filepath = tools_dir / filename
        module_name = filename[:-3]  # Remove .py extension

        # Check if module has any @define_tool decorators
        tools_in_file = find_tools_in_file(filepath)

        if tools_in_file:
            # Check if module is imported in __init__.py
            import_patterns = [
                f"from . import {module_name}",
                f"from .{module_name} import",
                f"import {module_name}",
            ]

            is_imported = any(pattern in init_content for pattern in import_patterns)

            if not is_imported:
                unimported_modules.append((module_name, len(tools_in_file)))

    if unimported_modules:
        error_lines = [
            "The following modules contain tools but are not imported in __init__.py:"
        ]
        for module_name, tool_count in sorted(unimported_modules):
            error_lines.append(
                f"  - {module_name}.py ({tool_count} tool{'s' if tool_count > 1 else ''})"
            )
        error_lines.append("")
        error_lines.append("Add these imports to src/common_core/tools/__init__.py:")
        for module_name, _ in sorted(unimported_modules):
            error_lines.append(f"  from . import {module_name}")

        raise AssertionError("\n".join(error_lines))


def test_unregister_tool():
    """Test that unregister_tool properly removes tools from the registry."""
    from common_core.utils.tool_registry import (
        register_tool,
        unregister_tool,
        tool_exists,
        get_tool,
    )
    from common_core.data_classes.base_classes import ServiceMessage, ServiceConfig
    from logging import Logger

    # Define a simple test tool function
    def test_dummy_tool(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("test_dummy_tool"),
    ) -> ServiceMessage:
        """A dummy tool for testing unregister functionality."""
        return msg

    # Test tool name
    tool_name = "test_unregister_dummy_tool"

    # Initially, tool should not exist
    assert not tool_exists(tool_name), f"Tool '{tool_name}' should not exist initially"

    # Register the tool
    register_tool(tool_name, test_dummy_tool)

    # Verify tool is registered
    assert tool_exists(tool_name), f"Tool '{tool_name}' should exist after registration"

    # Verify we can get the tool
    retrieved_tool = get_tool(tool_name)
    assert (
        retrieved_tool == test_dummy_tool
    ), "Retrieved tool should match registered tool"

    # Unregister the tool
    unregister_tool(tool_name)

    # Verify tool is no longer registered
    assert not tool_exists(
        tool_name
    ), f"Tool '{tool_name}' should not exist after unregistration"

    # Verify get_tool raises KeyError for unregistered tool
    with pytest.raises(KeyError, match=f"Tool '{tool_name}' not found"):
        get_tool(tool_name)

    # Test unregistering a non-existent tool (should not raise error)
    unregister_tool("non_existent_tool")  # Should complete without error

    # Test double unregister (should be idempotent)
    unregister_tool(tool_name)  # Should complete without error


def test_get_tool_resolves_known_tool():
    """get_tool should return a callable for a known registered tool."""
    from common_core.utils.tool_registry import get_tool

    tool = get_tool("transform_filter_dataframe")
    assert callable(tool)


def test_get_tool_raises_for_unknown_tool():
    """get_tool should raise KeyError for a tool name that was never registered."""
    from common_core.utils.tool_registry import get_tool

    with pytest.raises(KeyError, match="nonexistent_tool_xyz"):
        get_tool("nonexistent_tool_xyz")


def test_tool_type_detection_consistency():
    """Repeated calls to iscoroutinefunction return the same result for every tool."""
    import asyncio
    from common_core.utils.tool_registry import get_all_tools

    all_tools = get_all_tools()
    assert len(all_tools) > 0, "No tools found in registry"

    for name, tool in all_tools.items():
        first = asyncio.iscoroutinefunction(tool)
        second = asyncio.iscoroutinefunction(tool)
        assert (
            first == second
        ), f"Tool {name} type detection inconsistent: {first} vs {second}"


def test_basic_import_does_not_load_all_tool_modules():
    """Importing common_core should not eagerly load all tool modules."""
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import common_core; "
                "tool_modules = [k for k in sys.modules "
                "    if k.startswith('common_core.tools.') "
                "    and k != 'common_core.tools']; "
                "print(','.join(tool_modules) if tool_modules else '')"
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Subprocess failed: {result.stderr}"
    loaded = result.stdout.strip()
    assert (
        loaded == ""
    ), f"Tool modules were loaded eagerly on 'import common_core': {loaded}"
