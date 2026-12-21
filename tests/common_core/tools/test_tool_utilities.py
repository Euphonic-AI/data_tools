from base64 import b64encode
import json
import os
import pandas as pd
import pytest


from common_core.tools.tool_utilities import (
    secret_fetcher,
    check_column_name,
    secret_fetcher_base64decode,
    get_secret_local_env,
    str_to_bool,
    extract_tool_requirements,
    get_tool_schema,
)


def test_secret_fetcher_from_env(monkeypatch):
    monkeypatch.setenv("TEST_SECRET", "env_secret_value")
    result = secret_fetcher("TEST_SECRET")
    assert result == "env_secret_value"


def test_secret_fetcher_base64_from_env(monkeypatch):
    value = '{"key": "value", "key2": "This is a value!\r\nIt has %%$P3C14L \\ CH4R4CT3R$%%"}'
    value_b64 = b64encode(value.encode("utf-8")).decode("utf-8")
    monkeypatch.setenv("TEST_SECRET", value_b64)
    result = secret_fetcher_base64decode("TEST_SECRET")
    assert result == value


def test_secret_fetcher_negative():
    with pytest.raises(ValueError):
        secret_fetcher("TEST")


def test_secret_fetcher_invalid_secret_source(monkeypatch):
    monkeypatch.setenv("TEST_SECRET", "env_secret_value")
    monkeypatch.setenv("SECRET_SOURCE", "INVALID_SOURCE")
    with pytest.raises(Exception):
        secret_fetcher("TEST_SECRET")


def test_secret_fetcher_no_google_project(monkeypatch):
    monkeypatch.setenv("TEST_SECRET", "env_secret_value")
    monkeypatch.setenv("SECRET_SOURCE", "gcp")
    monkeypatch.setenv("GOOGLE_PROJECT", "INVALID_PROJECT")
    with pytest.raises(Exception):
        secret_fetcher("TEST_SECRET")


def test_secret_fetcher_os_env():
    # export an environment variable
    os.environ["TEST_KEY"] = "TEST_KEY"
    assert secret_fetcher("TEST_KEY") == "TEST_KEY"


# ============================================================================
# get_secret_local_env tests
# ============================================================================


def test_get_secret_local_env_returns_value(monkeypatch):
    """Test get_secret_local_env returns env var value."""
    monkeypatch.setenv("MY_SECRET", "my_value")
    assert get_secret_local_env("MY_SECRET") == "my_value"


def test_get_secret_local_env_returns_none_when_missing():
    """Test get_secret_local_env returns None for missing env var."""
    assert get_secret_local_env("NONEXISTENT_SECRET_XYZ_123") is None


def test_get_secret_local_env_empty_string(monkeypatch):
    """Test get_secret_local_env with empty string value."""
    monkeypatch.setenv("EMPTY_SECRET", "")
    assert get_secret_local_env("EMPTY_SECRET") == ""


# ============================================================================
# secret_fetcher edge cases
# ============================================================================


def test_secret_fetcher_explicit_local_source(monkeypatch):
    """Test secret_fetcher works with explicit SECRET_SOURCE=local."""
    monkeypatch.setenv("SECRET_SOURCE", "local")
    monkeypatch.setenv("MY_API_KEY", "key123")
    result = secret_fetcher("MY_API_KEY")
    assert result == "key123"


def test_secret_fetcher_defaults_to_local(monkeypatch):
    """Test secret_fetcher defaults to local when SECRET_SOURCE not set."""
    monkeypatch.delenv("SECRET_SOURCE", raising=False)
    monkeypatch.setenv("TEST_DEFAULT_SECRET", "default_value")
    result = secret_fetcher("TEST_DEFAULT_SECRET")
    assert result == "default_value"


def test_secret_fetcher_secret_not_found_raises_valueerror(monkeypatch):
    """Test secret_fetcher raises ValueError when secret doesn't exist."""
    monkeypatch.setenv("SECRET_SOURCE", "local")
    monkeypatch.delenv("NONEXISTENT_SECRET", raising=False)
    with pytest.raises(ValueError, match="not found"):
        secret_fetcher("NONEXISTENT_SECRET")


def test_secret_fetcher_whitespace_only_value(monkeypatch):
    """Test secret with only whitespace is returned as-is."""
    monkeypatch.setenv("WHITESPACE_SECRET", "   ")
    result = secret_fetcher("WHITESPACE_SECRET")
    assert result == "   "


def test_secret_fetcher_special_characters_in_value(monkeypatch):
    """Test secret with special characters is preserved."""
    special_value = "pass@word!#$%^&*()_+-=[]{}|;':\",./<>?"
    monkeypatch.setenv("SPECIAL_SECRET", special_value)
    result = secret_fetcher("SPECIAL_SECRET")
    assert result == special_value


def test_secret_fetcher_multiline_value(monkeypatch):
    """Test secret with newlines is preserved."""
    multiline = "line1\nline2\r\nline3"
    monkeypatch.setenv("MULTILINE_SECRET", multiline)
    result = secret_fetcher("MULTILINE_SECRET")
    assert result == multiline


def test_secret_fetcher_unicode_value(monkeypatch):
    """Test secret with unicode characters."""
    unicode_value = "密码🔐émoji"
    monkeypatch.setenv("UNICODE_SECRET", unicode_value)
    result = secret_fetcher("UNICODE_SECRET")
    assert result == unicode_value


def test_secret_fetcher_does_not_leak_between_calls(monkeypatch):
    """Test secrets don't persist between calls."""
    monkeypatch.setenv("TEMP_SECRET", "first_value")
    assert secret_fetcher("TEMP_SECRET") == "first_value"

    monkeypatch.setenv("TEMP_SECRET", "second_value")
    assert secret_fetcher("TEMP_SECRET") == "second_value"


def test_secret_fetcher_after_deleting_env_var(monkeypatch):
    """Test fetcher fails after env var is deleted."""
    monkeypatch.setenv("DELETEME", "value")
    assert secret_fetcher("DELETEME") == "value"

    monkeypatch.delenv("DELETEME")
    with pytest.raises(ValueError, match="not found"):
        secret_fetcher("DELETEME")


# ============================================================================
# secret_fetcher_base64decode edge cases
# ============================================================================


def test_secret_fetcher_base64decode_simple_string(monkeypatch):
    """Test base64 decode of simple ASCII string."""
    original = "hello world"
    encoded = b64encode(original.encode("utf-8")).decode("utf-8")
    monkeypatch.setenv("B64_SECRET", encoded)
    result = secret_fetcher_base64decode("B64_SECRET")
    assert result == original


def test_secret_fetcher_base64decode_json_object(monkeypatch):
    """Test base64 decode of JSON object."""
    original = {"api_key": "secret123", "endpoint": "https://api.example.com"}
    encoded = b64encode(json.dumps(original).encode("utf-8")).decode("utf-8")
    monkeypatch.setenv("B64_JSON_SECRET", encoded)
    result = secret_fetcher_base64decode("B64_JSON_SECRET")
    assert json.loads(result) == original


def test_secret_fetcher_base64decode_invalid_base64_raises(monkeypatch):
    """Test base64 decode raises on invalid base64."""
    monkeypatch.setenv("INVALID_B64", "not-valid-base64!!!")
    with pytest.raises(Exception):
        secret_fetcher_base64decode("INVALID_B64")


def test_secret_fetcher_base64decode_empty_string(monkeypatch):
    """Test base64 decode of empty string."""
    encoded = b64encode(b"").decode("utf-8")
    monkeypatch.setenv("EMPTY_B64", encoded)
    result = secret_fetcher_base64decode("EMPTY_B64")
    assert result == ""


def test_secret_fetcher_base64decode_utf8_content(monkeypatch):
    """Test base64 decode with UTF-8 content."""
    original = "日本語テスト"
    encoded = b64encode(original.encode("utf-8")).decode("utf-8")
    monkeypatch.setenv("UTF8_B64", encoded)
    result = secret_fetcher_base64decode("UTF8_B64")
    assert result == original


def test_secret_fetcher_base64decode_secret_not_found(monkeypatch):
    """Test base64 decode raises when underlying secret not found."""
    monkeypatch.setenv("SECRET_SOURCE", "local")
    monkeypatch.delenv("MISSING_B64", raising=False)
    with pytest.raises(ValueError, match="not found"):
        secret_fetcher_base64decode("MISSING_B64")


# ============================================================================
# Invalid secret source tests
# ============================================================================


def test_secret_source_case_sensitive_uppercase_local(monkeypatch):
    """Test SECRET_SOURCE is case sensitive - 'LOCAL' should fail."""
    monkeypatch.setenv("SECRET_SOURCE", "LOCAL")
    monkeypatch.setenv("TEST_SECRET", "value")
    with pytest.raises(ValueError, match="Invalid secret_source"):
        secret_fetcher("TEST_SECRET")


def test_secret_source_case_sensitive_uppercase_gcp(monkeypatch):
    """Test SECRET_SOURCE is case sensitive - 'GCP' should fail."""
    monkeypatch.setenv("SECRET_SOURCE", "GCP")
    with pytest.raises(ValueError, match="Invalid secret_source"):
        secret_fetcher("TEST_SECRET")


def test_secret_fetcher_error_message_lists_valid_options(monkeypatch):
    """Test error message includes valid options."""
    monkeypatch.setenv("SECRET_SOURCE", "azure")
    with pytest.raises(ValueError) as exc_info:
        secret_fetcher("TEST_SECRET")
    assert "local" in str(exc_info.value)
    assert "gcp" in str(exc_info.value)


# ============================================================================
# GCP secret source error paths (no actual GCP calls)
# ============================================================================


def test_secret_fetcher_gcp_empty_google_project(monkeypatch):
    """Test GCP source raises when GOOGLE_PROJECT is empty/unset."""
    # Note: We set to empty string because monkeypatch.delenv doesn't prevent
    # pydantic_settings from reading .env file. Empty string is falsy and
    # triggers the same validation error as None.
    monkeypatch.setenv("SECRET_SOURCE", "gcp")
    monkeypatch.setenv("GOOGLE_PROJECT", "")
    with pytest.raises(ValueError, match="GOOGLE_PROJECT"):
        secret_fetcher("ANY_SECRET")


def test_check_column_names():
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    assert check_column_name(df, "C") == "C"
    assert check_column_name(df, "A") == "A_1"
    assert check_column_name(df, "B") == "B_1"


def test_str_to_bool_string_true_values():
    """Test string inputs that should evaluate to True."""
    true_values = ["Y", "y", "YES", "yes", "TRUE", "true", "1", "T", "t", "ON", "on"]
    for value in true_values:
        assert str_to_bool(value) is True


def test_str_to_bool_string_false_values():
    """Test string inputs that should evaluate to False."""
    false_values = [
        "N",
        "n",
        "NO",
        "no",
        "FALSE",
        "false",
        "0",
        "F",
        "f",
        "OFF",
        "off",
        "random",
        "2",
        "maybe",
        "",
    ]
    for value in false_values:
        assert str_to_bool(value) is False


def test_str_to_bool_boolean_inputs():
    """Test that boolean inputs are returned as-is."""
    assert str_to_bool(True) is True
    assert str_to_bool(False) is False


def test_str_to_bool_none_with_defaults():
    """Test None input with different default values."""
    assert str_to_bool(None) is False  # default
    assert str_to_bool(None, default=True) is True
    assert str_to_bool(None, default=False) is False


def test_str_to_bool_other_types():
    """Test conversion of other types."""
    assert str_to_bool(1) is True
    assert str_to_bool(0) is False
    assert str_to_bool(100) is True
    assert str_to_bool(-1) is True
    assert str_to_bool([]) is False
    assert str_to_bool([1]) is True
    assert str_to_bool({}) is False
    assert str_to_bool({"a": 1}) is True


class TestExtractToolRequirements:
    """Tests for extract_tool_requirements function."""

    def test_extracts_optional_parameters_from_tool_metadata(self):
        """Verify optional_parameters are extracted from _tool_metadata."""
        from common_core.tools import tools

        # transform_select_columns has optional_parameters defined
        tool = tools.get("transform_select_columns")
        assert tool is not None

        requirements = extract_tool_requirements(tool)

        # Should have optional_parameters from _tool_metadata
        assert "optional_parameters" in requirements
        assert "dataframe_column_names_list" in requirements["optional_parameters"]
        assert "dataframe_drop_columns_list" in requirements["optional_parameters"]

    def test_extracts_parameter_types_from_tool_metadata(self):
        """Verify parameter_types are extracted from _tool_metadata."""
        from common_core.tools import tools

        tool = tools.get("transform_rename_columns")
        assert tool is not None

        requirements = extract_tool_requirements(tool)

        assert "parameter_types" in requirements
        assert (
            requirements["parameter_types"].get("dataframe_column_names_list") == "list"
        )
        assert (
            requirements["parameter_types"].get("dataframe_column_names_dict") == "dict"
        )

    def test_get_tool_schema_includes_optional_parameters(self):
        """Verify get_tool_schema returns optional_parameters for tool palettes."""
        schema = get_tool_schema("transform_select_columns")

        assert schema is not None
        requirements = schema["requirements"]

        assert "optional_parameters" in requirements
        assert len(requirements["optional_parameters"]) > 0
        assert "dataframe_column_names_list" in requirements["optional_parameters"]
