"""Validation data types."""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class ExtractedConfig:
    """Configuration extracted from a node config."""

    env_params: Dict[str, Any]
    input_sources: Dict[str, str]
    json_errors: List[str]


@dataclass(frozen=True)
class ValidationMessage:
    """A single validation error or warning."""

    message: str
    corrective_action: str


@dataclass
class ValidationResult:
    """Result of a validation operation."""

    valid: bool = True
    errors: List[ValidationMessage] = field(default_factory=list)
    warnings: List[ValidationMessage] = field(default_factory=list)

    @staticmethod
    def create_valid() -> "ValidationResult":
        """Create an empty valid result."""
        return ValidationResult(valid=True, errors=[], warnings=[])

    @staticmethod
    def create_error(message: str, corrective_action: str) -> "ValidationResult":
        """Create a ValidationResult with a single error."""
        return ValidationResult(
            valid=False,
            errors=[ValidationMessage(message, corrective_action)],
            warnings=[],
        )

    @staticmethod
    def create_warning(message: str, corrective_action: str) -> "ValidationResult":
        """Create a ValidationResult with a single warning (still valid)."""
        return ValidationResult(
            valid=True,
            errors=[],
            warnings=[ValidationMessage(message, corrective_action)],
        )


# --- Pure functions for working with ValidationResult ---


def merge_results(*results: ValidationResult) -> ValidationResult:
    """Merge multiple ValidationResults into one."""
    all_errors: List[ValidationMessage] = []
    all_warnings: List[ValidationMessage] = []

    for result in results:
        all_errors.extend(result.errors)
        all_warnings.extend(result.warnings)

    return ValidationResult(
        valid=len(all_errors) == 0,
        errors=all_errors,
        warnings=all_warnings,
    )


def add_error(
    result: ValidationResult, message: str, corrective_action: str
) -> ValidationResult:
    """Return a new ValidationResult with an additional error."""
    return ValidationResult(
        valid=False,
        errors=result.errors + [ValidationMessage(message, corrective_action)],
        warnings=result.warnings,
    )


def add_warning(
    result: ValidationResult, message: str, corrective_action: str
) -> ValidationResult:
    """Return a new ValidationResult with an additional warning."""
    return ValidationResult(
        valid=result.valid,
        errors=result.errors,
        warnings=result.warnings + [ValidationMessage(message, corrective_action)],
    )


def prefix_messages(result: ValidationResult, prefix: str) -> ValidationResult:
    """Return a new ValidationResult with prefixed messages."""
    return ValidationResult(
        valid=result.valid,
        errors=[
            ValidationMessage(f"{prefix}{e.message}", e.corrective_action)
            for e in result.errors
        ],
        warnings=[
            ValidationMessage(f"{prefix}{w.message}", w.corrective_action)
            for w in result.warnings
        ],
    )


def to_dict(result: ValidationResult) -> dict:
    """Convert ValidationResult to dict format for backward compatibility."""
    return {
        "valid": result.valid,
        "errors": [
            {"message": e.message, "corrective_action": e.corrective_action}
            for e in result.errors
        ],
        "warnings": [
            {"message": w.message, "corrective_action": w.corrective_action}
            for w in result.warnings
        ],
    }


def from_dict(data: dict) -> ValidationResult:
    """Create ValidationResult from dict format."""
    return ValidationResult(
        valid=data.get("valid", True),
        errors=[
            ValidationMessage(e["message"], e["corrective_action"])
            for e in data.get("errors", [])
        ],
        warnings=[
            ValidationMessage(w["message"], w["corrective_action"])
            for w in data.get("warnings", [])
        ],
    )
