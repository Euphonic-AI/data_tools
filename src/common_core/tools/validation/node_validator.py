"""Node configuration validation functions."""

import json
from typing import Any, Dict, List, Optional, Set

from .constants import (
    CONFIG_KEY_ENV,
    CONFIG_KEY_PARAMETERS,
    CONFIG_KEY_INPUT_SOURCES,
    CONFIG_KEY_NAME,
    CONFIG_KEY_VALUE,
    IGNORED_ENV_PARAMS,
    FORMULA_PARAMETERS,
    PARAM_DATAFRAME_FORMULA_LIST,
)
from .formula_validator import validate_formula
from .reference_validator import validate_input_references
from .types import (
    ExtractedConfig,
    ValidationResult,
    ValidationMessage,
    prefix_messages,
)


def extract_config(node_config: dict) -> ExtractedConfig:
    """
    Extract parameters and input_sources from node config.

    Handles both Argo-style (env list) and native-style (nested dict) formats.
    """
    json_errors: List[str] = []

    if CONFIG_KEY_ENV in node_config:
        env_params: Dict[str, Any] = {}
        input_sources: Dict[str, str] = {}

        for env_item in node_config.get(CONFIG_KEY_ENV, []):
            param_name = env_item.get(CONFIG_KEY_NAME)
            param_value = env_item.get(CONFIG_KEY_VALUE)

            if param_name == CONFIG_KEY_INPUT_SOURCES:
                try:
                    input_sources = (
                        json.loads(param_value)
                        if isinstance(param_value, str)
                        else param_value
                    )
                except json.JSONDecodeError:
                    json_errors.append("Invalid JSON in input_sources")
            elif param_name not in IGNORED_ENV_PARAMS:
                env_params[param_name] = param_value

        return ExtractedConfig(env_params, input_sources, json_errors)

    # Native format
    params_section = node_config.get(CONFIG_KEY_PARAMETERS, {})
    env_params = params_section.get(CONFIG_KEY_PARAMETERS, {})
    input_sources = params_section.get(CONFIG_KEY_INPUT_SOURCES, {})

    return ExtractedConfig(env_params, input_sources, json_errors)


def validate_required_inputs(
    required_inputs: List[str],
    input_sources: Dict[str, str],
) -> ValidationResult:
    """Validate that required input sources are present."""
    if not required_inputs:
        return ValidationResult.create_valid()

    errors: List[ValidationMessage] = []
    warnings: List[ValidationMessage] = []

    if input_sources:
        # Explicitly provided - check all required are present
        for required_input in required_inputs:
            if required_input not in input_sources:
                errors.append(
                    ValidationMessage(
                        message=f"Missing required input source '{required_input}'",
                        corrective_action=(
                            f"Add '{required_input}' to input_sources. "
                            f'Example: "{required_input}": "source_node.output"'
                        ),
                    )
                )
    else:
        # No input_sources provided
        if len(required_inputs) == 1:
            warnings.append(
                ValidationMessage(
                    message=(
                        "No input_sources configured. "
                        "The decorator will auto-adapt if exactly one data source is available."
                    ),
                    corrective_action=(
                        f"Either rely on auto-adaptation or explicitly add "
                        f"input_sources with '{required_inputs[0]}' key."
                    ),
                )
            )
        else:
            errors.append(
                ValidationMessage(
                    message=f"Missing input_sources configuration with required: {required_inputs}",
                    corrective_action=(
                        f"Add input_sources configuration with required keys: "
                        f"{', '.join(required_inputs)}"
                    ),
                )
            )

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_required_params(
    required_params: List[str],
    env_params: Dict[str, Any],
    param_docs: Dict[str, str],
) -> ValidationResult:
    """Validate that required parameters are present."""
    errors: List[ValidationMessage] = []

    for required_param in required_params:
        if required_param not in env_params:
            param_desc = param_docs.get(required_param, "")
            errors.append(
                ValidationMessage(
                    message=f"Missing required parameter '{required_param}'",
                    corrective_action=f"Add '{required_param}' to parameters. {param_desc}",
                )
            )

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=[])


# Valid string representations of booleans (matches str_to_bool in tool_utilities.py)
BOOL_TRUE_STRINGS = {"Y", "YES", "TRUE", "1", "T", "ON"}
BOOL_FALSE_STRINGS = {"N", "NO", "FALSE", "0", "F", "OFF"}
BOOL_STRINGS = BOOL_TRUE_STRINGS | BOOL_FALSE_STRINGS


def _is_bool_like(v: Any) -> bool:
    """Check if value is a bool or a valid string representation of a bool."""
    if isinstance(v, bool):
        return True
    if isinstance(v, str):
        return v.upper() in BOOL_STRINGS
    return False


# Type mapping for validation
TYPE_VALIDATORS = {
    "str": lambda v: isinstance(v, str),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "bool": _is_bool_like,
    "list": lambda v: isinstance(v, list),
    "dict": lambda v: isinstance(v, dict),
    "str_or_list": lambda v: isinstance(v, (str, list)),
}


def validate_formulas(
    env_params: Dict[str, Any],
) -> ValidationResult:
    """Validate all formula parameters."""
    errors: List[ValidationMessage] = []
    warnings: List[ValidationMessage] = []

    for param_name in FORMULA_PARAMETERS:
        if param_name not in env_params:
            continue

        param_value = env_params[param_name]

        if param_name == PARAM_DATAFRAME_FORMULA_LIST and isinstance(param_value, list):
            for i, formula_item in enumerate(param_value):
                if isinstance(formula_item, dict) and "formula" in formula_item:
                    result = validate_formula(formula_item["formula"])
                    prefixed = prefix_messages(result, f"Formula {i} - ")
                    errors.extend(prefixed.errors)
                    warnings.extend(prefixed.warnings)

        elif isinstance(param_value, str):
            result = validate_formula(param_value)
            prefixed = prefix_messages(result, f"{param_name} - ")
            errors.extend(prefixed.errors)
            warnings.extend(prefixed.warnings)

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_references(
    node_name: str,
    input_sources: Dict[str, str],
    available_node_names: Optional[Set[str]],
) -> ValidationResult:
    """Validate input source references."""
    if available_node_names is None or not input_sources:
        return ValidationResult.create_valid()

    ref_errors = validate_input_references(
        node_id=node_name,
        input_sources=input_sources,
        available_node_names=available_node_names,
    )

    errors = [
        ValidationMessage(e["message"], e["corrective_action"]) for e in ref_errors
    ]

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=[])


def validate_parameter_types(
    env_params: Dict[str, Any],
    parameter_types: Dict[str, str],
) -> ValidationResult:
    """Validate parameter values match their expected types.

    Args:
        env_params: Dictionary of parameter name to value
        parameter_types: Dictionary of parameter name to expected type
            (e.g., {"limit": "int", "names": "list"})

    Returns:
        ValidationResult with any type mismatch errors
    """
    if not parameter_types:
        return ValidationResult.create_valid()

    errors: List[ValidationMessage] = []

    for param_name, expected_type in parameter_types.items():
        if param_name not in env_params:
            continue  # Missing params handled by validate_required_params

        value = env_params[param_name]

        # Skip None values (allow null for optional params)
        if value is None:
            continue

        validator = TYPE_VALIDATORS.get(expected_type)
        if validator and not validator(value):
            actual_type = type(value).__name__
            errors.append(
                ValidationMessage(
                    message=(
                        f"Parameter '{param_name}' has wrong type: "
                        f"expected {expected_type}, got {actual_type}"
                    ),
                    corrective_action=(
                        f"Change '{param_name}' value to be of type {expected_type}. "
                        f"Current value: {repr(value)[:50]}"
                    ),
                )
            )

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=[])


def validate_parameter_enums(
    env_params: Dict[str, Any],
    parameter_enums: Dict[str, List[str]],
) -> ValidationResult:
    """Validate enum parameters have valid values.

    Args:
        env_params: Dictionary of parameter name to value
        parameter_enums: Dictionary of parameter name to list of valid values
            (e.g., {"api_method": ["GET", "POST", "PUT"]})

    Returns:
        ValidationResult with any invalid enum value errors
    """
    if not parameter_enums:
        return ValidationResult.create_valid()

    errors: List[ValidationMessage] = []

    for param_name, valid_values in parameter_enums.items():
        if param_name not in env_params:
            continue  # Missing params handled by validate_required_params

        value = env_params[param_name]

        # Skip None values
        if value is None:
            continue

        if value not in valid_values:
            errors.append(
                ValidationMessage(
                    message=(
                        f"Parameter '{param_name}' has invalid value: '{value}'. "
                        f"Valid values are: {valid_values}"
                    ),
                    corrective_action=(
                        f"Change '{param_name}' to one of: {', '.join(valid_values)}"
                    ),
                )
            )

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=[])


def validate_unknown_parameters(
    env_params: Dict[str, Any],
    required_params: List[str],
    optional_params: List[str],
) -> ValidationResult:
    """Warn about parameters not defined in the tool spec.

    Helps catch typos in parameter names that would be silently ignored at runtime.

    Args:
        env_params: Dictionary of parameter name to value from node config
        required_params: List of required parameter names from tool spec
        optional_params: List of optional parameter names from tool spec

    Returns:
        ValidationResult with warnings for any unknown parameters
    """
    warnings: List[ValidationMessage] = []
    known_params = set(required_params) | set(optional_params)

    # If no params are defined for the tool, skip validation
    if not known_params:
        return ValidationResult.create_valid()

    for param_name in env_params:
        if param_name not in known_params:
            warnings.append(
                ValidationMessage(
                    message=f"Unknown parameter '{param_name}' not in tool spec",
                    corrective_action=(
                        f"Check for typos. Known parameters: {sorted(known_params)}"
                    ),
                )
            )

    return ValidationResult(valid=True, errors=[], warnings=warnings)
