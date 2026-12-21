"""This module contains functions that will be shared across the common_core tools."""

# Standard Libraries
import ast
import base64
from base64 import b64decode
import datetime
import hashlib
import json
import logging
import math
import os
import random
import re
from typing import Optional, Union, Dict, Any, List, Callable, Mapping, Set
import urllib.parse
import uuid

# Third Party Libraries
import dateutil.parser
from dotenv import load_dotenv
import markdown2
import pandas as pd
import pystache

# Local imports
from common_core.utils.logger_utils import get_logger
from common_core.global_config.settings import get_settings_value
from common_core.clients.gcp_secret_store_client import GCPSecretStoreClient
from common_core.data_classes.workflow_classes import EuphonicWorkflow
from common_core.tools.tool_docstring_utilities import parse_tool_docstring
from common_core.tools.validation.node_validator import (
    extract_config,
    validate_required_inputs,
    validate_required_params,
    validate_formulas,
    validate_references,
    validate_parameter_types,
    validate_parameter_enums,
    validate_unknown_parameters,
)
from common_core.tools.validation.reference_validator import find_orphan_nodes
from common_core.tools.validation.types import (
    merge_results,
    prefix_messages,
    ValidationResult,
    ValidationMessage,
)

load_dotenv()


logger: logging.Logger = get_logger(__name__)


def strip_special_characters_from_string(input_string: str) -> str:
    """Strip special characters from a string."""
    # This regex will remove all non-alphanumeric characters and replace them with underscores
    stripped_string = "".join(char if char.isalnum() else "_" for char in input_string)
    return stripped_string


# Allowlisted builtins for user-supplied formula strings passed to eval().
# Excludes code-exec (eval/exec/compile), I/O (open/input/print), and
# attribute/namespace gadgets (getattr/setattr/globals/locals/vars/dir).
# Defense-in-depth against the lazy one-liner attacks; not a hermetic sandbox.
#
# ``__import__`` is included because Python's eval machinery resolves it on
# ``__builtins__`` for several legitimate stdlib operations — e.g.
# ``datetime`` strftime triggers a lazy ``_strptime`` import. Without it,
# formulas that format dates fail with an opaque AttributeError. With it,
# callers could in principle do ``__import__('os').system(...)``, but the
# formula library bindings already expose plenty of stdlib (datetime,
# urllib, hashlib, json, base64) and the rest of the gadget blocks are
# still in place — formulas live in workflow JSON files reviewed via PR,
# so the threat model is "discourage casual misuse," not hermetic sandbox.
#
# Note: previously wrapped in ``MappingProxyType`` for runtime
# immutability (so a formula couldn't ``__builtins__.clear()`` and DoS
# subsequent evals). Switched to a plain dict because Python's eval
# accesses ``__builtins__`` via attribute lookup for some operations
# (specifically ``__import__``), and ``MappingProxyType`` does not expose
# its dict keys as attributes — even with ``__import__`` as a key, the
# attribute lookup raised ``AttributeError`` and broke strftime.
_SAFE_BUILTINS: Dict[str, Any] = {
    # Numerics
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "round": round,
    "pow": pow,
    "divmod": divmod,
    # Type constructors / coercion
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "bytes": bytes,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "frozenset": frozenset,
    # Sequence helpers
    "len": len,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "reversed": reversed,
    "map": map,
    "filter": filter,
    "iter": iter,
    "next": next,
    # Predicates
    "any": any,
    "all": all,
    # Type introspection
    "isinstance": isinstance,
    "type": type,
    # Low-cost conversions / formatting (no side effects)
    "chr": chr,
    "ord": ord,
    "bin": bin,
    "hex": hex,
    "oct": oct,
    "format": format,
    "repr": repr,
    "hash": hash,
    # Required for eval to handle stdlib lazy imports (e.g. strftime).
    "__import__": __import__,
}


def safe_eval_globals(available_libraries: Mapping[str, Any]) -> Dict[str, Any]:
    """Build a restricted globals dict for evaluating user-supplied formulas.

    The ``__builtins__`` key is applied last so the safe allowlist always
    wins, even if a caller's ``available_libraries`` dict contains a
    conflicting ``"__builtins__"`` entry.

    Returns a fresh ``dict(_SAFE_BUILTINS)`` per call so that a formula
    cannot DoS subsequent evals in the same worker by mutating the shared
    allowlist (e.g. ``__builtins__.clear()``). Each invocation gets its
    own copy; mutations affect only that one eval.
    """
    return {**available_libraries, "__builtins__": dict(_SAFE_BUILTINS)}


def formula_available_libraries() -> Dict[str, Any]:
    """Shared set of library bindings exposed to user formula ``eval`` calls.

    Used by ``transform_apply_formula`` and ``transform_filter_dataframe``.
    Any formula referencing these names (e.g. ``pd.isna``, ``math.ceil``,
    ``re.match``, ``pystache.render``) relies on this mapping.

    Returns a fresh dict each call so callers can safely extend it without
    affecting siblings.
    """
    return {
        "random": random,
        "math": math,
        "datetime": datetime,
        "uuid": uuid,
        "re": re,
        "json": json,
        "pystache": pystache,
        "markdown2": markdown2,
        "parser": dateutil.parser,
        "hashlib": hashlib,
        "urllib": urllib.parse,
        "ast": ast,
        "base64": base64,
        "pd": pd,
        "pandas": pd,
    }


def get_secret_local_env(secret_name: str) -> Optional[str]:
    """Fetch a secret from environment variables.

    Args:
        secret_name: The name of the environment variable to fetch.

    Returns:
        The secret value if found, None otherwise.
    """
    return os.getenv(secret_name, None)


def get_secret_gcp_secret_manager(secret_name: str) -> str:
    """Fetch a secret from GCP Secret Manager.

    Args:
        secret_name: The name of the secret to fetch.

    Returns:
        The secret value.

    Raises:
        ValueError: If GOOGLE_PROJECT is not configured.
        SecretFetchException: If the secret is not found or cannot be accessed.
    """
    google_project = get_settings_value("GOOGLE_PROJECT")

    if not google_project:
        raise ValueError(
            "GOOGLE_PROJECT setting is required when using GCP secret source"
        )

    logger.debug(f"Fetching secret: {secret_name} from GCP Secret Manager")
    client = GCPSecretStoreClient(project_id=google_project)
    secret_detail = client.get_secret(secret_name)

    logger.debug(f"Secret {secret_name} successfully fetched from GCP Secret Manager.")
    return secret_detail.value


# Execution map for secret sources
SECRET_SOURCE_HANDLERS: Dict[str, Callable[[str], Optional[str]]] = {
    "local": get_secret_local_env,
    "gcp": get_secret_gcp_secret_manager,
}


def secret_fetcher(secret_name: str) -> str:
    """Fetch a secret from the configured secret source.

    The secret source is determined by the SECRET_SOURCE setting:
    - "local": Fetches from environment variables
    - "gcp": Fetches from GCP Secret Manager

    Args:
        secret_name: The name of the secret to fetch.

    Returns:
        The secret value.

    Raises:
        ValueError: If the secret is not found or the secret source is invalid.
    """
    secret_source = get_settings_value("SECRET_SOURCE")

    handler = SECRET_SOURCE_HANDLERS.get(secret_source)
    if handler is None:
        raise ValueError(
            f"Invalid secret_source: {secret_source}. "
            f"Valid options are: {list(SECRET_SOURCE_HANDLERS.keys())}"
        )

    logger.debug(f"Fetching secret: {secret_name} using source: {secret_source}")
    result = handler(secret_name)

    if result is None:
        raise ValueError(f"Secret {secret_name} not found.")

    return result


def secret_fetcher_base64decode(secret_name: str) -> str:
    """Fetch a secret from the secret manager and decode it from base64."""
    secret = secret_fetcher(secret_name)
    try:
        logger.debug(f"Base64-decoding secret: {secret_name}")
        decoded_secret = b64decode(secret).decode("utf-8")
        logger.debug(
            f"Secret {secret_name} successfully fetched and decoded from secret manager."
        )
        return decoded_secret
    except Exception as e:
        logger.error(f"Error base64-decoding secret {secret_name}: {e}")
        raise e


# search dataframe for duplicate column names and reassign duplicates with a suffix
def check_column_name(df: pd.DataFrame, column_name: str) -> str:
    """Check for duplicate column names in a dataframe and rename them if necessary."""
    logger.debug(f"Checking column name: {column_name}")

    if column_name in df.columns:
        logger.debug(f"Column name {column_name} already exists in dataframe.")
        column_name = f"{column_name}_1"

        # recursive call to check the new column name
        return check_column_name(df, column_name)

    logger.debug(f"Column name {column_name} is unique.")
    return column_name


def column_exists(df: pd.DataFrame, column_name: str) -> bool:
    """Check if a column exists in a dataframe."""
    logger.debug(f"Checking if column exists: {column_name}")
    return column_name in df.columns


def str_to_bool(value: Union[str, bool, None], default: bool = False) -> bool:
    """Convert string values to boolean.

    Handles common string representations of boolean values:
    - True: "Y", "YES", "TRUE", "1", "T", "ON"
    - False: "N", "NO", "FALSE", "0", "F", "OFF"

    Args:
        value: The value to convert (string, bool, or None)
        default: Default value if input is None

    Returns:
        bool: The converted boolean value
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.upper() in ["Y", "YES", "TRUE", "1", "T", "ON"]
    return bool(value)


def validate_single_statement_sql(sql: str) -> None:
    """Validate that a SQL query contains only a single statement.

    This function detects multiple SQL statements separated by semicolons,
    which may not be executed correctly by ODBC drivers that only execute
    the first statement in a multi-statement query.

    The validation:
    - Removes string literals (single and double quoted)
    - Removes SQL comments (-- and /* */)
    - Removes dollar-quoted strings (PostgreSQL $$...$$)
    - Counts remaining semicolons
    - Allows a single trailing semicolon

    Args:
        sql: SQL query string to validate

    Raises:
        ValueError: If multiple SQL statements are detected with clear guidance

    Examples:
        >>> validate_single_statement_sql("SELECT * FROM users")  # OK
        >>> validate_single_statement_sql("SELECT * FROM users;")  # OK
        >>> validate_single_statement_sql("DROP TABLE a; DROP TABLE b")  # Raises
        >>> validate_single_statement_sql("SELECT * FROM users WHERE name = 'a;b'")  # OK
    """
    if not sql or not sql.strip():
        return

    # Remove single-line comments (-- ...)
    sql_no_line_comments = re.sub(r"--[^\n]*", "", sql)

    # Remove multi-line comments (/* ... */)
    sql_no_comments = re.sub(r"/\*.*?\*/", "", sql_no_line_comments, flags=re.DOTALL)

    # Remove string literals with single quotes (including escaped quotes)
    # Handles: 'text' and 'text''with''escaped''quotes'
    sql_no_single_quotes = re.sub(r"'(?:''|[^'])*'", "", sql_no_comments)

    # Remove string literals with double quotes
    sql_no_quotes = re.sub(r'"(?:""|[^"])*"', "", sql_no_single_quotes)

    # Remove dollar-quoted strings (PostgreSQL: $$text$$, $tag$text$tag$)
    sql_no_dollar_quotes = re.sub(
        r"\$[^$]*\$.*?\$[^$]*\$", "", sql_no_quotes, flags=re.DOTALL
    )

    # Count remaining semicolons
    semicolons = sql_no_dollar_quotes.count(";")

    # A single statement can end with a semicolon
    cleaned = sql_no_dollar_quotes.strip()
    if cleaned.endswith(";"):
        semicolons -= 1

    if semicolons > 0:
        raise ValueError(
            "Multiple SQL statements detected in query. "
            "ODBC drivers typically execute only the first statement when multiple statements "
            "are separated by semicolons. Please execute statements individually using separate "
            "tool calls, or use the dataframe_sql_query_column_name parameter with one statement "
            "per DataFrame row."
        )


# Workflow validation functions


def extract_tool_requirements(tool_func: Callable) -> Dict[str, Any]:
    """Extract requirements from a tool function's decorator metadata."""
    requirements: Dict[str, Any] = {
        "required_input_sources": [],
        "optional_input_sources": [],
        "required_parameters": [],
        "optional_parameters": [],
        "required_execution_config": [],
        "optional_execution_config": [],
        # Tool palette metadata
        "category": None,
        "display_name": None,
        "parameter_types": {},
        "parameter_enums": {},
        "internal": False,
    }

    # Extract from closure (existing behavior)
    closure = tool_func.__closure__
    if closure:
        for cell in closure:
            try:
                cell_contents = cell.cell_contents
                if isinstance(cell_contents, list):
                    for req_type in requirements:
                        if req_type in tool_func.__code__.co_freevars:
                            idx = tool_func.__code__.co_freevars.index(req_type)
                            if closure[idx].cell_contents == cell_contents:
                                requirements[req_type] = cell_contents
            except (AttributeError, TypeError):
                logger.debug("Skipping non-list closure cell.")
                continue

    # Extract palette metadata from _tool_metadata attribute if available
    if hasattr(tool_func, "_tool_metadata"):
        meta = tool_func._tool_metadata
        requirements["category"] = meta.get("category")
        requirements["display_name"] = meta.get("display_name")
        requirements["parameter_types"] = meta.get("parameter_types", {})
        requirements["parameter_enums"] = meta.get("parameter_enums", {})
        requirements["internal"] = meta.get("internal", False)
        # Optional parameters are stored in _tool_metadata for documentation
        if meta.get("optional_parameters"):
            requirements["optional_parameters"] = meta["optional_parameters"]
        if meta.get("optional_execution_config"):
            requirements["optional_execution_config"] = meta[
                "optional_execution_config"
            ]

    return requirements


def get_tool_schema(tool_name: str) -> Optional[Dict[str, Any]]:
    """Get the schema for a specific tool including requirements."""
    from common_core.utils.tool_registry import get_all_tools

    tools = get_all_tools()

    if tool_name not in tools:
        return None

    tool_func = tools[tool_name]
    requirements = extract_tool_requirements(tool_func)
    doc_info = parse_tool_docstring(tool_func.__doc__ or "")

    return {
        "name": tool_name,
        "requirements": requirements,
        "documentation": doc_info,
    }


def validate_node_configuration(
    node_id: str,
    node_name: str,
    tool_name: str,
    node_config: dict,
    strict_tool_validation: bool = True,
    available_node_names: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Validate a node's configuration against its tool's requirements.

    Args:
        node_id: Unique identifier for the node
        node_name: Human-readable name of the node
        tool_name: Name of the tool this node uses
        node_config: Configuration dictionary for the node
        strict_tool_validation: If True, unknown tools are errors; if False, warnings
        available_node_names: Set of valid upstream node names for reference validation

    Returns:
        Dict with node_id, node_name, tool_name, errors, warnings, parameters, input_sources
    """
    # TODO: Add parameter type validation based on naming conventions
    # (_dict, _list, _bool, _int suffixes) or decorator metadata

    tool_schema = get_tool_schema(tool_name)

    # Handle unknown tool
    if not tool_schema:
        result = _handle_unknown_tool(tool_name, strict_tool_validation)
        return _build_node_result(node_id, node_name, tool_name, result)

    # Extract config from node
    config = extract_config(node_config)

    # Build validation result from JSON errors
    json_result = _json_errors_to_result(config.json_errors)

    # Get requirements and docs from schema
    requirements = tool_schema["requirements"]
    doc_info = tool_schema.get("documentation", {})
    param_docs = doc_info.get("required_parameters", {})

    # Run all validations
    input_result = validate_required_inputs(
        required_inputs=requirements.get("required_input_sources", []),
        input_sources=config.input_sources,
    )

    param_result = validate_required_params(
        required_params=requirements.get("required_parameters", []),
        env_params=config.env_params,
        param_docs=param_docs,
    )

    # Validate parameter types using decorator metadata
    type_result = validate_parameter_types(
        env_params=config.env_params,
        parameter_types=requirements.get("parameter_types", {}),
    )

    # Validate enum parameters using decorator metadata
    enum_result = validate_parameter_enums(
        env_params=config.env_params,
        parameter_enums=requirements.get("parameter_enums", {}),
    )

    ref_result = validate_references(
        node_name=node_name,
        input_sources=config.input_sources,
        available_node_names=available_node_names,
    )

    formula_result = validate_formulas(env_params=config.env_params)

    # Warn about unknown parameters (helps catch typos)
    unknown_result = validate_unknown_parameters(
        env_params=config.env_params,
        required_params=requirements.get("required_parameters", []),
        optional_params=requirements.get("optional_parameters", []),
    )

    # Merge all results and prefix with node name
    combined = merge_results(
        json_result,
        input_result,
        param_result,
        type_result,
        enum_result,
        ref_result,
        formula_result,
        unknown_result,
    )
    prefixed = prefix_messages(combined, f"Node {node_name}: ")

    return _build_node_result(
        node_id, node_name, tool_name, prefixed, config.env_params, config.input_sources
    )


def _handle_unknown_tool(tool_name: str, strict: bool) -> ValidationResult:
    """Create validation result for unknown tool."""
    msg = ValidationMessage(
        message=f"Could not find schema for tool: {tool_name}",
        corrective_action=(
            f"Verify that '{tool_name}' is a valid tool name. "
            "Check available tools with 'retrieve_eai_tool_docstrings' tool."
        ),
    )
    if strict:
        return ValidationResult(valid=False, errors=[msg], warnings=[])
    return ValidationResult(valid=True, errors=[], warnings=[msg])


def _json_errors_to_result(json_errors: List[str]) -> ValidationResult:
    """Convert JSON parsing errors to ValidationResult."""
    if not json_errors:
        return ValidationResult.create_valid()

    errors = [
        ValidationMessage(
            message=error,
            corrective_action=(
                "Ensure input_sources value is valid JSON. "
                'Example: {"input": "previous_node.output"}'
            ),
        )
        for error in json_errors
    ]
    return ValidationResult(valid=False, errors=errors, warnings=[])


def _build_node_result(
    node_id: str,
    node_name: str,
    tool_name: str,
    result: ValidationResult,
    env_params: Optional[Dict] = None,
    input_sources: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Build the final node validation result dict."""
    return {
        "node_id": node_id,
        "node_name": node_name,
        "tool_name": tool_name,
        "errors": [
            {"message": e.message, "corrective_action": e.corrective_action}
            for e in result.errors
        ],
        "warnings": [
            {"message": w.message, "corrective_action": w.corrective_action}
            for w in result.warnings
        ],
        "parameters": env_params or {},
        "input_sources": input_sources or {},
    }


def validate_node_red_workflow(
    workflow_json: list,
    available_tools: dict,
) -> Dict[str, Any]:
    """Validate Node-RED workflow with JSON schema approach."""
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    node_validations: List[Dict[str, Any]] = []

    node_red_schema = {
        "tab": {
            "required": ["id", "type", "label"],
            "properties": {
                "id": {"type": "string"},
                "type": {"const": "tab"},
                "label": {"type": "string"},
            },
        },
        "node": {
            "required": ["id", "type", "name", "z"],
            "properties": {
                "id": {"type": "string"},
                "type": {"type": "string", "pattern": "^subflow:.*"},
                "name": {"type": "string"},
                "z": {"type": "string"},
                "wires": {"type": "array"},
                "env": {"type": "array"},
            },
        },
    }

    has_tab = False
    tab_id = None
    nodes_count = 0

    for item in workflow_json:
        if item.get("type") == "tab":
            if has_tab:
                errors.append(
                    {
                        "message": "Multiple tab nodes found. Workflow should have exactly one tab.",
                        "corrective_action": "Remove duplicate tab nodes. Keep only one tab node with type='tab'.",
                    }
                )
            has_tab = True
            tab_id = item.get("id")

            for field in node_red_schema["tab"]["required"]:
                if field not in item:
                    errors.append(
                        {
                            "message": f"Tab node missing required field: {field}",
                            "corrective_action": f'Add \'{field}\' field to the tab node. Example: "{field}": "value"',
                        }
                    )

            if not item.get("label"):
                warnings.append(
                    {
                        "message": "Tab node has empty label.",
                        "corrective_action": (
                            "Add a descriptive label to the tab node for better workflow identification."
                        ),
                    }
                )

    if not has_tab:
        errors.append(
            {
                "message": "No tab node found. Workflow must have a tab node.",
                "corrective_action": 'Add a tab node: {"id": "unique_id", "type": "tab", "label": "Workflow Name"}',
            }
        )

    for item in workflow_json:
        if item.get("z") == tab_id and "subflow:" in item.get("type", ""):
            nodes_count += 1
            node_id = item.get("id", "unknown")
            node_name = item.get("name", "unnamed")

            for field in node_red_schema["node"]["required"]:
                if field not in item:
                    errors.append(
                        {
                            "message": f"Node {node_id} missing required field: {field}",
                            "corrective_action": f"Add '{field}' to node {node_id}. Required fields: id, type, name, z",
                        }
                    )

            node_type_full = item.get("type", "")
            if ":" in node_type_full:
                subflow_id = node_type_full.split(":")[1]
                if subflow_id in available_tools:
                    tool_name = available_tools[subflow_id]

                    node_validation = validate_node_configuration(
                        node_id=node_id,
                        node_name=node_name,
                        tool_name=tool_name,
                        node_config=item,
                    )
                    node_validations.append(node_validation)

                    if node_validation["errors"]:
                        errors.extend(node_validation["errors"])
                    if node_validation["warnings"]:
                        warnings.extend(node_validation["warnings"])
                else:
                    errors.append(
                        {
                            "message": f"Node {node_id} references unknown tool: {subflow_id}",
                            "corrective_action": (
                                f"Change node type to a valid tool ID or ensure "
                                f"the tool '{subflow_id}' is registered."
                            ),
                        }
                    )

            if not isinstance(item.get("wires", []), list):
                errors.append(
                    {
                        "message": f"Node {node_id} has invalid wires format.",
                        "corrective_action": 'Set \'wires\' to an array. Example: "wires": [["target_node_id"]]',
                    }
                )

    if nodes_count == 0:
        warnings.append(
            {
                "message": "No tool nodes found in workflow.",
                "corrective_action": "Add at least one tool node with type starting with 'subflow:'",
            }
        )

    return {
        "format": "node-red",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "nodes_count": nodes_count,
        "node_validations": node_validations,
    }


def validate_argo_workflow(
    workflow_json: dict,
    strict_tool_validation: bool = True,
) -> Dict[str, Any]:
    """Validate Argo workflow using Pydantic models.

    Args:
        workflow_json: The Argo workflow JSON to validate
        strict_tool_validation: If True, unknown tools are errors; if False, warnings

    Returns:
        Dict with format, valid, errors, warnings, nodes_count, node_validations
    """
    from pydantic import ValidationError
    from common_core.utils.workflow_utils import Workflow

    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    node_validations: List[Dict[str, Any]] = []

    if not isinstance(workflow_json, dict):
        errors.append(
            {
                "message": "Argo workflow must be a JSON object.",
                "corrective_action": (
                    "Ensure the workflow is a valid JSON object starting with '{' and ending with '}'."
                ),
            }
        )
        return {
            "format": "argo",
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "nodes_count": 0,
            "node_validations": [],
        }

    # Try to validate using Pydantic model
    try:
        workflow = Workflow(**workflow_json)
    except ValidationError as e:
        # Convert Pydantic validation errors to our error format
        for error in e.errors():
            field_path = ".".join(str(loc) for loc in error["loc"])
            error_type = error["type"]

            # Map common Pydantic errors to user-friendly messages
            if error_type == "missing":
                field_examples = {
                    "apiVersion": '"apiVersion": "argoproj.io/v1alpha1"',
                    "kind": '"kind": "Workflow"',
                    "metadata": '"metadata": {"generateName": "my-workflow-"}',
                    "spec": '"spec": {"entrypoint": "main", "templates": [...]}',
                }
                field = str(error["loc"][-1]) if error["loc"] else "unknown"
                errors.append(
                    {
                        "message": f"Workflow missing required field: {field_path}",
                        "corrective_action": f"Add {field_examples.get(field, field)} to the workflow.",
                    }
                )
            elif error_type == "value_error":
                errors.append(
                    {
                        "message": f"Invalid value at {field_path}: {error['msg']}",
                        "corrective_action": "Ensure the value meets the validation requirements.",
                    }
                )
            else:
                errors.append(
                    {
                        "message": f"Validation error at {field_path}: {error['msg']}",
                        "corrective_action": "Check the field value and ensure it meets requirements.",
                    }
                )

        # Even if Pydantic validation fails, try to extract what we can for additional validation
        workflow = None

    # Additional custom validations beyond Pydantic

    # Check API version and kind explicitly for better error messages
    valid_api_versions = {"argoproj.io/v1alpha1", "v1"}
    valid_kinds = {
        "Workflow",
        "WorkflowTemplate",
        "CronWorkflow",
        "ClusterWorkflowTemplate",
    }

    api_version = workflow_json.get("apiVersion")
    if api_version not in valid_api_versions:
        errors.append(
            {
                "message": (
                    f"Invalid apiVersion: {api_version}. "
                    f"Expected one of: {', '.join(sorted(valid_api_versions))}"
                ),
                "corrective_action": "Change apiVersion to 'argoproj.io/v1alpha1' or 'v1'.",
            }
        )

    kind = workflow_json.get("kind")
    if kind not in valid_kinds:
        errors.append(
            {
                "message": f"Invalid kind: {kind}. Expected one of: {', '.join(sorted(valid_kinds))}",
                "corrective_action": f"Change kind to one of: {', '.join(sorted(valid_kinds))}.",
            }
        )

    # Check metadata
    metadata = workflow_json.get("metadata", {})
    if not metadata.get("name") and not metadata.get("generateName"):
        errors.append(
            {
                "message": "Workflow metadata must have either 'name' or 'generateName'.",
                "corrective_action": (
                    "Add 'name' or 'generateName' to metadata. "
                    'Example: "metadata": {"generateName": "my-workflow-"}'
                ),
            }
        )

    spec = workflow_json.get("spec", {})
    if not spec:
        errors.append(
            {
                "message": "Workflow missing 'spec' field.",
                "corrective_action": (
                    "Add 'spec' field with entrypoint and templates. "
                    'Example: "spec": {"entrypoint": "main", "templates": [...]}'
                ),
            }
        )
        return {
            "format": "argo",
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "nodes_count": 0,
            "node_validations": [],
        }

    # Validate templates and tasks
    templates = spec.get("templates", [])
    main_template = None
    nodes_count = 0

    # If we have a valid workflow object, use it for better validation
    if workflow:
        # Find the entrypoint template
        entrypoint_name = workflow.spec.entrypoint
        for template in workflow.spec.templates:
            if template.name == entrypoint_name:
                main_template = template
                break
    else:
        # Fallback to manual search
        for template in templates:
            if template.get("name") == "main":
                main_template = template
                break

    if not main_template:
        errors.append(
            {
                "message": "No 'main' template found in workflow.",
                "corrective_action": "Add a template with name='main' containing a DAG definition.",
            }
        )
    else:
        # Use Pydantic model if available, otherwise fall back to dict
        if workflow and main_template:
            dag = main_template.dag
            if not dag:
                errors.append(
                    {
                        "message": "Main template missing 'dag' field.",
                        "corrective_action": (
                            "Add 'dag' field to main template with 'tasks' array. "
                            'Example: "dag": {"tasks": [...]}'
                        ),
                    }
                )
            else:
                tasks = dag.tasks
                nodes_count = len(tasks)

                # Build available node names for reference validation
                task_names = {task.name for task in tasks}
                available_node_names = task_names

                for task in tasks:
                    task_name = task.name

                    if not task_name:
                        errors.append(
                            {
                                "message": "Task missing 'name' field.",
                                "corrective_action": "Add unique 'name' to each task in the DAG.",
                            }
                        )

                    if not task.templateRef:
                        errors.append(
                            {
                                "message": f"Task {task_name} missing 'templateRef'.",
                                "corrective_action": (
                                    "Add templateRef. Example: "
                                    '"templateRef": {"name": "eai-tools", "template": "eai-tools"}'
                                ),
                            }
                        )

                    # Check parameters for node configuration
                    config_param = None
                    node_type_param = None

                    if task.arguments and task.arguments.parameters:
                        for param in task.arguments.parameters:
                            if param.name == "config":
                                try:
                                    config_param = (
                                        json.loads(param.value)
                                        if isinstance(param.value, str)
                                        else param.value
                                    )
                                except json.JSONDecodeError:
                                    errors.append(
                                        {
                                            "message": f"Task {task_name} has invalid config JSON.",
                                            "corrective_action": (
                                                "Ensure 'config' parameter value is valid JSON string."
                                            ),
                                        }
                                    )
                            elif param.name == "node_type":
                                node_type_param = param.value

                    if not node_type_param:
                        errors.append(
                            {
                                "message": f"Task '{task_name}' missing 'node_type' parameter.",
                                "corrective_action": (
                                    "Add 'node_type' parameter specifying the tool to use. "
                                    'Example: {"name": "node_type", "value": "transform_filter_dataframe"}'
                                ),
                            }
                        )
                    elif config_param:
                        node_validation = validate_node_configuration(
                            node_id=task_name,
                            node_name=task_name,
                            tool_name=node_type_param,
                            node_config={"parameters": config_param},
                            strict_tool_validation=strict_tool_validation,
                            available_node_names=available_node_names,
                        )
                        node_validations.append(node_validation)

                        if node_validation["errors"]:
                            errors.extend(node_validation["errors"])
                        if node_validation["warnings"]:
                            warnings.extend(node_validation["warnings"])

                    # Check dependencies
                    if task.dependencies:
                        for dep in task.dependencies:
                            if dep not in task_names:
                                errors.append(
                                    {
                                        "message": f"Task {task_name} references unknown dependency: {dep}",
                                        "corrective_action": (
                                            f"Either remove '{dep}' from dependencies or "
                                            f"add a task named '{dep}' to the DAG."
                                        ),
                                    }
                                )
        else:
            # Fallback to dict-based validation
            dag_dict: Dict[str, Any] = (
                main_template.get("dag", {}) if isinstance(main_template, dict) else {}
            )
            if not dag_dict:
                errors.append(
                    {
                        "message": "Main template missing 'dag' field.",
                        "corrective_action": (
                            "Add 'dag' field to main template with 'tasks' array. "
                            'Example: "dag": {"tasks": [...]}'
                        ),
                    }
                )
            else:
                tasks = dag_dict.get("tasks", [])
                nodes_count = len(tasks)

                # Build available node names for reference validation
                available_node_names = {t.get("name") for t in tasks if t.get("name")}

                for task in tasks:
                    task_name = task.get("name", "unknown")

                    if not task.get("name"):
                        errors.append(
                            {
                                "message": "Task missing 'name' field.",
                                "corrective_action": "Add unique 'name' to each task in the DAG.",
                            }
                        )

                    if not task.get("templateRef"):
                        errors.append(
                            {
                                "message": f"Task {task_name} missing 'templateRef'.",
                                "corrective_action": (
                                    "Add templateRef. Example: "
                                    '"templateRef": {"name": "eai-tools", "template": "eai-tools"}'
                                ),
                            }
                        )

                    parameters = task.get("arguments", {}).get("parameters", [])
                    config_param = None
                    node_type_param = None

                    for param in parameters:
                        if param.get("name") == "config":
                            try:
                                config_param = json.loads(param.get("value", "{}"))
                            except json.JSONDecodeError:
                                errors.append(
                                    {
                                        "message": f"Task {task_name} has invalid config JSON.",
                                        "corrective_action": "Ensure 'config' parameter value is valid JSON string.",
                                    }
                                )
                        elif param.get("name") == "node_type":
                            node_type_param = param.get("value")

                    if not node_type_param:
                        errors.append(
                            {
                                "message": f"Task '{task_name}' missing 'node_type' parameter.",
                                "corrective_action": (
                                    "Add 'node_type' parameter specifying the tool to use. "
                                    'Example: {"name": "node_type", "value": "transform_filter_dataframe"}'
                                ),
                            }
                        )
                    elif config_param:
                        node_validation = validate_node_configuration(
                            node_id=task_name,
                            node_name=task_name,
                            tool_name=node_type_param,
                            node_config={"parameters": config_param},
                            strict_tool_validation=strict_tool_validation,
                            available_node_names=available_node_names,
                        )
                        node_validations.append(node_validation)

                        if node_validation["errors"]:
                            errors.extend(node_validation["errors"])
                        if node_validation["warnings"]:
                            warnings.extend(node_validation["warnings"])

                    for dep in task.get("dependencies", []):
                        dep_found = any(t.get("name") == dep for t in tasks)
                        if not dep_found:
                            errors.append(
                                {
                                    "message": f"Task {task_name} references unknown dependency: {dep}",
                                    "corrective_action": (
                                        f"Either remove '{dep}' from dependencies or "
                                        f"add a task named '{dep}' to the DAG."
                                    ),
                                }
                            )

    # Check for orphan nodes (nodes not connected to any input node)
    if node_validations:
        nodes_info: Dict[str, Dict] = {}
        input_nodes: set = set()

        for nv in node_validations:
            node_name = nv["node_name"]
            nodes_info[node_name] = {
                "input_sources": nv.get("input_sources", {}),
                "dependencies": [],  # Will be populated below
            }

            # Check if this tool has no required inputs (making it an input node)
            tool_schema = get_tool_schema(nv["tool_name"])
            if tool_schema:
                required_inputs = tool_schema["requirements"].get(
                    "required_input_sources", []
                )
                if not required_inputs:
                    input_nodes.add(node_name)

        # Add dependencies from tasks (need to re-extract from workflow)
        if workflow and main_template and main_template.dag:
            for task in main_template.dag.tasks:
                if task.name in nodes_info and task.dependencies:
                    nodes_info[task.name]["dependencies"] = list(task.dependencies)
        elif (
            main_template
            and isinstance(main_template, dict)
            and "dag" in main_template
            and "tasks" in main_template["dag"]
        ):
            # Fallback: extract dependencies from dict structure
            for task in main_template["dag"]["tasks"]:
                task_name = task.get("name")
                dependencies = task.get("dependencies", [])
                if task_name in nodes_info and dependencies:
                    nodes_info[task_name]["dependencies"] = list(dependencies)

        orphans = find_orphan_nodes(nodes_info, input_nodes)
        if orphans:
            warnings.append(
                {
                    "message": f"Orphan nodes found (not connected to any data source): {orphans}",
                    "corrective_action": (
                        "Connect orphan nodes to a data source via input_sources or dependencies, "
                        "or remove them if not needed."
                    ),
                }
            )

    return {
        "format": "argo",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "nodes_count": nodes_count,
        "node_validations": node_validations,
    }


def check_for_cycles(workflow: EuphonicWorkflow) -> Optional[List[str]]:
    """Check if the workflow DAG contains cycles.

    Args:
        workflow: An EuphonicWorkflow object with nodes and connections.

    Returns:
        List of node IDs forming a cycle if found, None otherwise.
    """
    adjacency: Dict[str, List[str]] = {}
    for node_id in workflow.nodes.keys():
        adjacency[node_id] = []

    for connection in workflow.connections:
        if connection.source_node in adjacency:
            adjacency[connection.source_node].append(connection.target_node)

    visited = set()
    rec_stack = set()

    def has_cycle(node, path=[]):
        visited.add(node)
        rec_stack.add(node)
        path = path + [node]

        for neighbor in adjacency.get(node, []):
            if neighbor not in visited:
                cycle = has_cycle(neighbor, path)
                if cycle:
                    return cycle
            elif neighbor in rec_stack:
                cycle_start = path.index(neighbor)
                return path[cycle_start:] + [neighbor]

        rec_stack.remove(node)
        return None

    for node in workflow.nodes.keys():
        if node not in visited:
            cycle = has_cycle(node)
            if cycle:
                return cycle

    return None


def validate_native_workflow(
    workflow,
    strict_tool_validation: bool = True,
) -> Dict[str, Any]:
    """Validate native EuphonicWorkflow structure.

    Args:
        workflow: An EuphonicWorkflow object to validate.
        strict_tool_validation: If True, unknown tools are errors; if False, warnings

    Returns:
        Dictionary with validation results including errors, warnings, and node validations.
    """
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    node_validations: List[Dict[str, Any]] = []

    if not workflow.id:
        errors.append(
            {
                "message": "Workflow missing id.",
                "corrective_action": (
                    "Add a unique identifier to the workflow. "
                    "Example: workflow.id = str(uuid.uuid4())"
                ),
            }
        )

    if not workflow.label:
        warnings.append(
            {
                "message": "Workflow missing label.",
                "corrective_action": "Add a descriptive label to the workflow for better identification.",
            }
        )

    if not workflow.nodes:
        warnings.append(
            {
                "message": "Workflow has no nodes.",
                "corrective_action": (
                    "Add at least one node to the workflow using EuphonicNode objects."
                ),
            }
        )

    node_ids = set(workflow.nodes.keys())

    # Build available node names from node IDs for reference validation
    # Input sources reference nodes by their IDs, not labels
    available_node_names = node_ids

    for node_id, node in workflow.nodes.items():
        if not node.id:
            errors.append(
                {
                    "message": f"Node missing id: {node.label or 'unnamed'}",
                    "corrective_action": (
                        "Add unique id to each node. Example: node.id = str(uuid.uuid4())"
                    ),
                }
            )

        if not node.type:
            errors.append(
                {
                    "message": f"Node {node_id} missing type.",
                    "corrective_action": (
                        "Set node.type to a valid tool name. "
                        "Check available tools with 'retrieve_eai_tool_docstrings'."
                    ),
                }
            )

        if not node.label:
            warnings.append(
                {
                    "message": f"Node {node_id} missing label.",
                    "corrective_action": (
                        "Add a descriptive label to the node for better workflow visualization."
                    ),
                }
            )

        node_validation = validate_node_configuration(
            node_id=node_id,
            node_name=node.label,
            tool_name=node.type,
            node_config={
                "parameters": {
                    "parameters": node.parameters,
                    "input_sources": node.input_sources,
                }
            },
            strict_tool_validation=strict_tool_validation,
            available_node_names=available_node_names,
        )
        node_validations.append(node_validation)

        if node_validation["errors"]:
            errors.extend(node_validation["errors"])
        if node_validation["warnings"]:
            warnings.extend(node_validation["warnings"])

    for connection in workflow.connections:
        if connection.source_node not in node_ids:
            errors.append(
                {
                    "message": f"Connection references unknown source node: {connection.source_node}",
                    "corrective_action": (
                        f"Either remove this connection or add a node with id='{connection.source_node}'.'"
                    ),
                }
            )

        if connection.target_node not in node_ids:
            errors.append(
                {
                    "message": f"Connection references unknown target node: {connection.target_node}",
                    "corrective_action": (
                        f"Either remove this connection or add a node with id='{connection.target_node}'.'"
                    ),
                }
            )

    root_nodes = [
        node_id
        for node_id in node_ids
        if node_id not in [conn.target_node for conn in workflow.connections]
    ]

    if not root_nodes and workflow.nodes:
        warnings.append(
            {
                "message": "No root nodes found (nodes with no incoming connections).",
                "corrective_action": (
                    "Ensure at least one node has no incoming connections to serve as workflow entry point."
                ),
            }
        )

    cycle_check = check_for_cycles(workflow)
    if cycle_check:
        errors.append(
            {
                "message": f"Workflow contains cycles: {cycle_check}",
                "corrective_action": (
                    f"Remove circular dependencies. Break the cycle by removing one of "
                    f"the connections in: {' -> '.join(cycle_check)}"
                ),
            }
        )

    orphan_nodes = []
    for node_id in node_ids:
        has_connection = False
        for conn in workflow.connections:
            if conn.source_node == node_id or conn.target_node == node_id:
                has_connection = True
                break
        if not has_connection and len(node_ids) > 1:
            orphan_nodes.append(node_id)

    if orphan_nodes:
        warnings.append(
            {
                "message": f"Orphan nodes found (not connected to workflow): {orphan_nodes}",
                "corrective_action": "Connect orphan nodes to the workflow or remove them if not needed.",
            }
        )

    return {
        "format": "native",
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "nodes_count": len(workflow.nodes),
        "node_validations": node_validations,
    }
