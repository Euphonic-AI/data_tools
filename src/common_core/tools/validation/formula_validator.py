"""Formula syntax and safety validation."""

import ast
import re
from typing import List

from .constants import DISALLOWED_FORMULA_PATTERNS, TEMPLATE_VAR_PATTERN
from .types import ValidationResult, ValidationMessage


def validate_formula(formula: str) -> ValidationResult:
    """
    Validate a Python formula for syntax and safety.

    Args:
        formula: The Python expression to validate

    Returns:
        ValidationResult with errors and/or warnings
    """
    if not formula or not formula.strip():
        return ValidationResult.create_error(
            "Empty formula", "Provide a valid Python expression."
        )

    # Skip validation if formula contains template variables
    if _contains_template_vars(formula):
        return ValidationResult.create_warning(
            "Formula contains template variables and cannot be fully validated",
            "Template variables will be substituted at runtime.",
        )

    syntax_result = _check_syntax(formula)
    if not syntax_result.valid:
        return syntax_result

    return _check_safety(formula)


def _contains_template_vars(formula: str) -> bool:
    """Check if formula contains template variables like {{metadata.global.x}}."""
    return bool(re.search(TEMPLATE_VAR_PATTERN, formula))


def _check_syntax(formula: str) -> ValidationResult:
    """Check if formula is valid Python syntax."""
    try:
        ast.parse(formula, mode="eval")
        return ValidationResult.create_valid()
    except SyntaxError as e:
        line_info = f" at line {e.lineno}" if e.lineno else ""
        col_info = f", column {e.offset}" if e.offset else ""
        return ValidationResult.create_error(
            f"Invalid syntax: {e.msg}{line_info}{col_info}",
            "Fix the Python expression syntax. Ensure balanced parentheses, "
            "quotes, and valid operators.",
        )


def _check_safety(formula: str) -> ValidationResult:
    """Check formula for disallowed/unsafe patterns."""
    errors: List[ValidationMessage] = []

    for pattern, description in DISALLOWED_FORMULA_PATTERNS:
        if re.search(pattern, formula):
            errors.append(
                ValidationMessage(
                    message=f"Formula contains disallowed pattern: {description}",
                    corrective_action=(
                        "Remove unsafe code from the formula. "
                        "Only use safe operations like comparisons, arithmetic, "
                        "string methods, and allowed library functions."
                    ),
                )
            )

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=[])
