"""Tests for formula validation."""

import pytest

from common_core.tools.validation.formula_validator import validate_formula


class TestValidFormulas:
    """Tests for valid formula expressions."""

    def test_simple_comparison(self):
        """Simple comparison should pass."""
        result = validate_formula("x > 5")
        assert result.valid is True
        assert result.errors == []

    def test_string_method(self):
        """String method calls should pass."""
        result = validate_formula("email.find('@gmail.com') != -1")
        assert result.valid is True

    def test_boolean_expression(self):
        """Boolean expressions should pass."""
        result = validate_formula("age > 18 and status == 'active'")
        assert result.valid is True

    def test_arithmetic(self):
        """Arithmetic expressions should pass."""
        result = validate_formula("price * quantity - discount")
        assert result.valid is True

    def test_list_operations(self):
        """List operations should pass."""
        result = validate_formula("len(items) > 0")
        assert result.valid is True

    def test_multiline_formula(self):
        """Multiline formulas should pass."""
        formula = """(
            x > 5 and
            y < 10
        )"""
        result = validate_formula(formula)
        assert result.valid is True


class TestInvalidSyntax:
    """Tests for syntax errors."""

    def test_unbalanced_parentheses(self):
        """Unbalanced parentheses should error."""
        result = validate_formula("(x > 5")
        assert result.valid is False
        assert len(result.errors) > 0
        assert "syntax" in result.errors[0].message.lower()

    def test_invalid_operator(self):
        """Invalid operators should error."""
        result = validate_formula("x >>> 5")
        assert result.valid is False

    def test_unclosed_string(self):
        """Unclosed strings should error."""
        result = validate_formula("name == 'test")
        assert result.valid is False

    def test_missing_operand(self):
        """Missing operands should error."""
        result = validate_formula("x +")
        assert result.valid is False


class TestEmptyFormula:
    """Tests for empty formulas."""

    def test_empty_string(self):
        """Empty string should error."""
        result = validate_formula("")
        assert result.valid is False
        assert "Empty formula" in result.errors[0].message

    def test_whitespace_only(self):
        """Whitespace-only should error."""
        result = validate_formula("   ")
        assert result.valid is False

    def test_none_formula(self):
        """None should error."""
        result = validate_formula(None)
        assert result.valid is False


class TestDisallowedPatterns:
    """Tests for disallowed/unsafe patterns."""

    def test_import_blocked(self):
        """Import statements should be blocked."""
        # Note: "import os" is invalid syntax as an expression
        # Test with __import__ which is valid expression syntax
        result = validate_formula("__import__('os')")
        assert result.valid is False
        # Should be blocked by dunder pattern
        assert any("dunder" in e.message for e in result.errors)

    def test_dunder_blocked(self):
        """Dunder attributes should be blocked."""
        result = validate_formula("x.__class__")
        assert result.valid is False
        assert any("dunder" in e.message for e in result.errors)

    def test_column_name_with_underscores_allowed(self):
        """Column names with double underscores should be allowed."""
        # This is a common pattern in Salesforce/CRM column names
        result = validate_formula("ia_crm__Intacct_Sync_Status__c == 'Error'")
        assert result.valid is True
        assert result.errors == []

    def test_exec_blocked(self):
        """exec() should be blocked."""
        result = validate_formula("exec('print(1)')")
        assert result.valid is False

    def test_eval_blocked(self):
        """eval() should be blocked."""
        result = validate_formula("eval('1+1')")
        assert result.valid is False

    def test_open_blocked(self):
        """open() should be blocked."""
        result = validate_formula("open('/etc/passwd')")
        assert result.valid is False

    def test_os_module_blocked(self):
        """os module should be blocked."""
        result = validate_formula("os.system('ls')")
        assert result.valid is False

    def test_subprocess_blocked(self):
        """subprocess should be blocked."""
        result = validate_formula("subprocess.run(['ls'])")
        assert result.valid is False

    def test_getattr_blocked(self):
        """getattr() should be blocked."""
        result = validate_formula("getattr(obj, 'secret')")
        assert result.valid is False

    def test_globals_blocked(self):
        """globals() should be blocked."""
        result = validate_formula("globals()['__builtins__']")
        assert result.valid is False


class TestTemplateVariables:
    """Tests for template variable handling."""

    def test_template_var_warning(self):
        """Formulas with template vars should warn but pass."""
        result = validate_formula("x > {{metadata.global.threshold}}")
        assert result.valid is True
        assert len(result.warnings) > 0
        assert "template" in result.warnings[0].message.lower()

    def test_multiple_template_vars(self):
        """Multiple template vars should still pass."""
        result = validate_formula("{{a}} > {{b}}")
        assert result.valid is True


class TestCorrectiveActions:
    """Tests that corrective actions are provided."""

    def test_syntax_error_has_action(self):
        """Syntax errors should have corrective action."""
        result = validate_formula("(x > 5")
        assert result.errors[0].corrective_action
        assert len(result.errors[0].corrective_action) > 0

    def test_safety_error_has_action(self):
        """Safety errors should have corrective action."""
        result = validate_formula("x.__class__")  # Valid syntax, blocked by safety
        assert result.valid is False
        assert result.errors[0].corrective_action
        assert "safe" in result.errors[0].corrective_action.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
