"""Shared validation types for LLM output validation.

This module contains validation-related dataclasses that are shared between
calculate_llm_predictions and output_validators to avoid circular imports.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Callable


@dataclass(frozen=True)
class OutputValidationResult:
    """Result from output validation - immutable."""

    valid: bool
    errors: list[dict[str, str]]  # [{"message": str, "corrective_action": str}]
    warnings: list[dict[str, str]]

    @staticmethod
    def success() -> "OutputValidationResult":
        """Create a successful validation result."""
        return OutputValidationResult(valid=True, errors=[], warnings=[])

    @staticmethod
    def failure(
        errors: list[dict[str, str]],
        warnings: Optional[list[dict[str, str]]] = None,
    ) -> "OutputValidationResult":
        """Create a failed validation result."""
        return OutputValidationResult(
            valid=False, errors=errors, warnings=warnings or []
        )


class ValidationMode(Enum):
    """When to run validation."""

    FINAL_ONLY = (
        "final_only"  # Validate only the final response (after consensus selection)
    )
    CANDIDATES_ONLY = (
        "candidates_only"  # Validate each candidate before consensus selection
    )
    BOTH = "both"  # Validate candidates AND final selection


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration for output validation - immutable."""

    validator: Optional[Callable[[str], OutputValidationResult]] = None
    max_retries: int = 3
    mode: ValidationMode = ValidationMode.FINAL_ONLY
