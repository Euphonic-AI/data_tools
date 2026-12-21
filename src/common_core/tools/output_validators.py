"""Built-in output validators for LLM response validation."""

from enum import Enum
import json
from typing import Callable

from common_core.tools.validation_types import OutputValidationResult


class OutputValidatorType(Enum):
    """Built-in output validators."""

    VALID_WORKFLOW = "valid_workflow"
    VALID_SCORE = "valid_score"
    VALID_STARS = "valid_stars"
    VALID_PRIORITY = "valid_priority"


def valid_workflow(response: str) -> OutputValidationResult:
    """Validate Argo workflow JSON structure.

    Args:
        response: JSON string to validate as an Argo workflow

    Returns:
        OutputValidationResult with validation status and any errors/warnings
    """
    from common_core.tools.tool_utilities import validate_argo_workflow

    try:
        workflow_json = json.loads(response)
        result = validate_argo_workflow(workflow_json, strict_tool_validation=False)
        return OutputValidationResult(
            valid=result["valid"],
            errors=result["errors"],
            warnings=result["warnings"],
        )
    except json.JSONDecodeError as e:
        return OutputValidationResult.failure(
            [
                {
                    "message": f"Invalid JSON: {e}",
                    "corrective_action": "Ensure response is valid JSON.",
                }
            ]
        )
    except (TypeError, KeyError, AttributeError) as e:
        return OutputValidationResult.failure(
            [
                {
                    "message": f"Invalid workflow structure: {e}",
                    "corrective_action": "Ensure response is a valid Argo workflow JSON.",
                }
            ]
        )


def valid_score(response: str) -> OutputValidationResult:
    """Validate score is a float between 0.0 and 1.0.

    Args:
        response: String to validate as a score

    Returns:
        OutputValidationResult with validation status
    """
    try:
        value = float(response.strip())
        if 0.0 <= value <= 1.0:
            return OutputValidationResult.success()
        return OutputValidationResult.failure(
            [
                {
                    "message": f"Score {value} out of range [0.0, 1.0]",
                    "corrective_action": "Return a decimal number between 0.0 and 1.0.",
                }
            ]
        )
    except ValueError:
        return OutputValidationResult.failure(
            [
                {
                    "message": f"Cannot parse '{response}' as a number",
                    "corrective_action": "Return a decimal number between 0.0 and 1.0.",
                }
            ]
        )


def valid_stars(response: str) -> OutputValidationResult:
    """Validate stars is an integer between 1 and 5.

    Args:
        response: String to validate as a star rating

    Returns:
        OutputValidationResult with validation status
    """
    try:
        value = int(response.strip())
        if 1 <= value <= 5:
            return OutputValidationResult.success()
        return OutputValidationResult.failure(
            [
                {
                    "message": f"Stars {value} out of range [1, 5]",
                    "corrective_action": "Return an integer from 1 to 5.",
                }
            ]
        )
    except ValueError:
        return OutputValidationResult.failure(
            [
                {
                    "message": f"Cannot parse '{response}' as an integer",
                    "corrective_action": "Return an integer from 1 to 5.",
                }
            ]
        )


def valid_priority(response: str) -> OutputValidationResult:
    """Validate priority is one of: low, medium, high, critical.

    Args:
        response: String to validate as a priority level

    Returns:
        OutputValidationResult with validation status
    """
    valid_values = {"low", "medium", "high", "critical"}
    value = response.strip().lower()
    if value in valid_values:
        return OutputValidationResult.success()
    return OutputValidationResult.failure(
        [
            {
                "message": f"Invalid priority '{response}'",
                "corrective_action": f"Return one of: {', '.join(sorted(valid_values))}.",
            }
        ]
    )


# Mapping from enum to validator function
VALIDATORS: dict[OutputValidatorType, Callable[[str], OutputValidationResult]] = {
    OutputValidatorType.VALID_WORKFLOW: valid_workflow,
    OutputValidatorType.VALID_SCORE: valid_score,
    OutputValidatorType.VALID_STARS: valid_stars,
    OutputValidatorType.VALID_PRIORITY: valid_priority,
}


def get_validator(
    validator_type: OutputValidatorType,
) -> Callable[[str], OutputValidationResult]:
    """Get validator function by enum type.

    Args:
        validator_type: The type of validator to retrieve

    Returns:
        The validator function

    Raises:
        KeyError: If validator_type is not found in VALIDATORS
    """
    return VALIDATORS[validator_type]
