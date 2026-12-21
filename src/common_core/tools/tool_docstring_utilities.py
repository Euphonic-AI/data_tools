"""Utilities for working with tool docstrings and documentation."""

# Standard Libraries
import re
from typing import Dict, Any, List, Optional
import logging
from pathlib import Path

# Local imports
from common_core.utils.logger_utils import get_logger

logger: logging.Logger = get_logger(__name__)

# Category prefix mappings for fallback inference
CATEGORY_PREFIXES = {
    "transform_": "transform",
    "calculate_": "calculate",
    "join_": "join",
    "retrieve_": "retrieve",
    "store_": "export",
    "export_": "export",
    "execute_": "execute",
    "inspect_": "inspect",
    "publish_": "export",
    "validate_": "inspect",
    "make_": "retrieve",
    "intersect_": "set_operations",
    "except_": "set_operations",
}

# Special category assignments
SPECIAL_CATEGORIES = {
    "eai_view": "render",
}

# Default icons per category
CATEGORY_ICONS = {
    "transform": "/icons/transform.svg",
    "calculate": "/icons/calculate.svg",
    "join": "/icons/join.svg",
    "retrieve": "/icons/retrieve.svg",
    "export": "/icons/export.svg",
    "execute": "/icons/execute.svg",
    "inspect": "/icons/inspect.svg",
    "render": "/icons/render.svg",
    "set_operations": "/icons/set_operations.svg",
    "event": "/icons/event.svg",
}

# Type suffix patterns for fallback inference
TYPE_SUFFIXES = {
    "_list": "list",
    "_dict": "dict",
    "_bool": "bool",
    "_int": "int",
    "_float": "float",
}


def get_docstrings(func_list: list) -> dict:
    """Collect the docstrings of a list of functions and return them as a dictionary."""
    logger.debug(f"Collecting docstrings for functions: {func_list}")

    doc_dict = {}
    for func in func_list:
        doc_dict[func.__name__] = func.__doc__
    return doc_dict


def generate_docstrings_file(output_path: str):
    """Generate a markdown file containing all tool docstrings.

    Args:
        output_path: Path to write the markdown file.
    """
    import common_core
    from common_core.tools import tools

    path = Path(output_path)
    if not path.parent.exists():
        raise FileNotFoundError(f"Directory {path.parent} does not exist")
    docstrings = get_docstrings(list(tools.values()))
    with path.open("w") as f:
        f.write("# Common Core Tools Documentation\n")
        f.write(f"## Generated For Common Core version: {common_core.__version__}\n")
        for tool_name in tools.keys():
            f.write(f"# {tool_name}\n")
            f.write(f"{docstrings[tool_name]}\n\n")
    logger.info(f"Generated docstrings file at {path}")


def parse_tool_docstring(docstring: str) -> Dict[str, Any]:
    """Parse tool docstring to extract parameter information."""
    if not docstring:
        return {}

    info = {
        "description": "",
        "required_input_sources": {},
        "optional_input_sources": {},
        "required_parameters": {},
        "optional_parameters": {},
    }

    required_input_pattern = r"### Required Input Sources:\s*(.*?)(?=###|\Z)"
    optional_input_pattern = r"### Optional Input Sources:\s*(.*?)(?=###|\Z)"
    required_param_pattern = r"### Required Parameters:\s*(.*?)(?=###|\Z)"
    optional_param_pattern = r"### Optional Parameters:\s*(.*?)(?=###|\Z)"

    for pattern, key in [
        (required_input_pattern, "required_input_sources"),
        (optional_input_pattern, "optional_input_sources"),
        (required_param_pattern, "required_parameters"),
        (optional_param_pattern, "optional_parameters"),
    ]:
        match = re.search(pattern, docstring, re.DOTALL)
        if match:
            content = match.group(1).strip()
            items = {}
            for line in content.split("\n"):
                if line.strip().startswith("-"):
                    parts = line.strip("- ").split(":", 1)
                    if len(parts) == 2:
                        param_name = parts[0].strip()
                        param_desc = parts[1].strip()
                        items[param_name] = param_desc
            info[key] = items

    return info


def infer_category(tool_name: str) -> str:
    """Infer tool category from name prefix (fallback when not specified in decorator).

    Args:
        tool_name: The tool function name

    Returns:
        Category string, defaults to "transform" if not matched
    """
    # Check special cases first
    if tool_name in SPECIAL_CATEGORIES:
        return SPECIAL_CATEGORIES[tool_name]

    # Check prefix patterns
    for prefix, category in CATEGORY_PREFIXES.items():
        if tool_name.startswith(prefix):
            return category

    return "transform"  # Default category


def infer_parameter_type(param_name: str) -> str:
    """Infer parameter type from naming convention (fallback when not specified).

    Args:
        param_name: Parameter name (e.g., "dataframe_formula_list")

    Returns:
        Type string (e.g., "list"), defaults to "str"
    """
    for suffix, param_type in TYPE_SUFFIXES.items():
        if param_name.endswith(suffix):
            return param_type
    return "str"


def get_icon_for_category(category: str) -> str:
    """Get default icon path for a category.

    Args:
        category: Category name

    Returns:
        Icon path string
    """
    return CATEGORY_ICONS.get(category, "/icons/default.svg")


def format_display_name(tool_name: str) -> str:
    """Convert tool_name to human-readable display name.

    Args:
        tool_name: Tool function name (e.g., "transform_filter_dataframe")

    Returns:
        Display name (e.g., "Filter Dataframe")
    """
    # Remove common prefixes
    name = tool_name
    for prefix in CATEGORY_PREFIXES.keys():
        if name.startswith(prefix):
            name = name.removeprefix(prefix)
            break

    # Convert underscores to spaces and title case
    return name.replace("_", " ").title()


def build_tool_palette_definition(
    tool_name: str,
    schema: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a tool palette definition from a tool schema.

    Args:
        tool_name: Tool function name
        schema: Schema dict from get_tool_schema()

    Returns:
        Tool palette definition dict
    """
    requirements = schema.get("requirements", {})
    documentation = schema.get("documentation", {})

    # Get category (prefer explicit, fall back to inference)
    category = requirements.get("category") or infer_category(tool_name)

    # Get display name (prefer explicit, fall back to inference)
    display_name = requirements.get("display_name") or format_display_name(tool_name)

    # Build input_sources list
    input_sources: List[Dict[str, Any]] = []
    req_inputs = requirements.get("required_input_sources", [])
    opt_inputs = requirements.get("optional_input_sources", [])
    doc_req_inputs = documentation.get("required_input_sources", {})
    doc_opt_inputs = documentation.get("optional_input_sources", {})

    for input_name in req_inputs:
        input_sources.append(
            {
                "name": input_name,
                "description": doc_req_inputs.get(input_name, ""),
                "required": True,
            }
        )

    for input_name in opt_inputs:
        input_sources.append(
            {
                "name": input_name,
                "description": doc_opt_inputs.get(input_name, ""),
                "required": False,
            }
        )

    # Build parameters list
    parameters: List[Dict[str, Any]] = []
    req_params = requirements.get("required_parameters", [])
    opt_params = requirements.get("optional_parameters", [])
    param_types = requirements.get("parameter_types", {})
    param_enums = requirements.get("parameter_enums", {})
    doc_req_params = documentation.get("required_parameters", {})
    doc_opt_params = documentation.get("optional_parameters", {})

    for param_name in req_params:
        param_def: Dict[str, Any] = {
            "name": param_name,
            "type": param_types.get(param_name) or infer_parameter_type(param_name),
            "description": doc_req_params.get(param_name, ""),
            "required": True,
        }
        if param_name in param_enums:
            param_def["enum"] = param_enums[param_name]
        parameters.append(param_def)

    for param_name in opt_params:
        param_def = {
            "name": param_name,
            "type": param_types.get(param_name) or infer_parameter_type(param_name),
            "description": doc_opt_params.get(param_name, ""),
            "required": False,
        }
        if param_name in param_enums:
            param_def["enum"] = param_enums[param_name]
        parameters.append(param_def)

    # Extract description from docstring
    description = ""
    doc_str = documentation.get("description", "")
    if not doc_str:
        # Try to get first line from raw schema
        raw_doc = schema.get("documentation", {})
        if isinstance(raw_doc, dict):
            description = raw_doc.get("description", "")

    return {
        "id": tool_name,
        "name": display_name,
        "description": description,
        "category": category,
        "icon": get_icon_for_category(category),
        "input_sources": input_sources,
        "parameters": parameters,
    }
