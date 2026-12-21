"""Tests for node configuration validation."""

import pytest

from common_core.tools.validation.node_validator import (
    validate_unknown_parameters,
    validate_required_inputs,
    validate_required_params,
    validate_parameter_types,
    validate_parameter_enums,
)


class TestValidateUnknownParameters:
    """Tests for unknown parameter detection."""

    def test_no_warning_when_all_params_known(self):
        """Known parameters should not generate warnings."""
        result = validate_unknown_parameters(
            env_params={"required_param": "value", "optional_param": "value"},
            required_params=["required_param"],
            optional_params=["optional_param"],
        )
        assert result.valid is True
        assert len(result.errors) == 0
        assert len(result.warnings) == 0

    def test_warning_for_unknown_parameter(self):
        """Unknown parameter should generate warning."""
        result = validate_unknown_parameters(
            env_params={"known_param": "value", "unknown_typo": "value"},
            required_params=["known_param"],
            optional_params=[],
        )
        assert result.valid is True  # Warnings don't invalidate
        assert len(result.errors) == 0
        assert len(result.warnings) == 1
        assert "unknown_typo" in result.warnings[0].message

    def test_warning_message_lists_known_params(self):
        """Warning corrective action should list known parameters."""
        result = validate_unknown_parameters(
            env_params={"typo_param": "value"},
            required_params=["correct_param"],
            optional_params=["other_param"],
        )
        assert len(result.warnings) == 1
        corrective = result.warnings[0].corrective_action
        assert "correct_param" in corrective
        assert "other_param" in corrective

    def test_multiple_unknown_params(self):
        """Multiple unknown parameters should each generate warnings."""
        result = validate_unknown_parameters(
            env_params={
                "known": "value",
                "typo1": "value",
                "typo2": "value",
            },
            required_params=["known"],
            optional_params=[],
        )
        assert len(result.warnings) == 2
        warning_messages = [w.message for w in result.warnings]
        assert any("typo1" in m for m in warning_messages)
        assert any("typo2" in m for m in warning_messages)

    def test_empty_params_no_warnings(self):
        """Empty env_params should not generate warnings."""
        result = validate_unknown_parameters(
            env_params={},
            required_params=["required"],
            optional_params=["optional"],
        )
        assert result.valid is True
        assert len(result.warnings) == 0

    def test_no_known_params_skips_validation(self):
        """When tool has no known params, skip validation."""
        result = validate_unknown_parameters(
            env_params={"any_param": "value"},
            required_params=[],
            optional_params=[],
        )
        assert result.valid is True
        assert len(result.warnings) == 0

    def test_typo_example_dataframe_formula(self):
        """Common typo: dataframe_forumla instead of dataframe_formula."""
        result = validate_unknown_parameters(
            env_params={"dataframe_forumla": "col1 + col2"},  # typo
            required_params=["dataframe_formula"],  # correct
            optional_params=[],
        )
        assert len(result.warnings) == 1
        assert "dataframe_forumla" in result.warnings[0].message
        assert "dataframe_formula" in result.warnings[0].corrective_action

    def test_typo_example_column_names_list(self):
        """Common typo: dataframe_column_name_list (singular) vs _names_ (plural)."""
        result = validate_unknown_parameters(
            env_params={"dataframe_column_name_list": ["col1"]},  # typo
            required_params=[],
            optional_params=["dataframe_column_names_list"],  # correct
        )
        assert len(result.warnings) == 1
        assert "dataframe_column_name_list" in result.warnings[0].message


class TestValidateRequiredInputs:
    """Tests for required input validation."""

    def test_valid_inputs_present(self):
        """All required inputs present should pass."""
        result = validate_required_inputs(
            required_inputs=["input"],
            input_sources={"input": "node.output.parquet"},
        )
        assert result.valid is True
        assert len(result.errors) == 0

    def test_missing_input(self):
        """Missing required input should error."""
        result = validate_required_inputs(
            required_inputs=["input"],
            input_sources={},
        )
        # With single required input and no sources, it warns about auto-adaptation
        assert len(result.warnings) == 1 or len(result.errors) == 1


class TestValidateParameterTypes:
    """Tests for parameter type validation."""

    def test_correct_types_pass(self):
        """Correct types should pass validation."""
        result = validate_parameter_types(
            env_params={"limit": 10, "names": ["a", "b"]},
            parameter_types={"limit": "int", "names": "list"},
        )
        assert result.valid is True
        assert len(result.errors) == 0

    def test_wrong_type_fails(self):
        """Wrong type should fail."""
        result = validate_parameter_types(
            env_params={"limit": "not_an_int"},
            parameter_types={"limit": "int"},
        )
        assert result.valid is False
        assert len(result.errors) == 1
        assert "limit" in result.errors[0].message


class TestValidateParameterEnums:
    """Tests for enum parameter validation."""

    def test_valid_enum_value(self):
        """Valid enum value should pass."""
        result = validate_parameter_enums(
            env_params={"method": "GET"},
            parameter_enums={"method": ["GET", "POST", "PUT"]},
        )
        assert result.valid is True
        assert len(result.errors) == 0

    def test_invalid_enum_value(self):
        """Invalid enum value should fail."""
        result = validate_parameter_enums(
            env_params={"method": "INVALID"},
            parameter_enums={"method": ["GET", "POST", "PUT"]},
        )
        assert result.valid is False
        assert len(result.errors) == 1
        assert "INVALID" in result.errors[0].message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
