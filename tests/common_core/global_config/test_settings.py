"""Unit tests for the Settings class and configuration loading."""

from pathlib import Path
from typing import Optional

import pytest
from pydantic_settings import SettingsConfigDict

from common_core.global_config.settings import (
    Settings,
    get_settings,
    get_settings_value,
)


def create_settings_with_env_file(env_file: Optional[str] = None, **values):
    """Create a Settings instance with a custom env_file path.

    Args:
        env_file: Path to env file. Use "" (empty string) to skip loading any env file.
                  Use None to inherit the parent class's default .env loading behavior.
    """

    class CustomSettings(Settings):
        """Settings with custom env_file path."""

        if env_file is not None:
            model_config = SettingsConfigDict(
                env_file=env_file,
                env_file_encoding="utf-8",
                case_sensitive=True,
                extra="ignore",
            )

    return CustomSettings(**values)


class TestSettings:
    """Test the Settings class and its configuration loading capabilities."""

    def test_default_settings_values(self, monkeypatch):
        """Test that Settings loads with expected default values."""
        # Unset environment variables that would override defaults
        monkeypatch.delenv("GOOGLE_PROJECT", raising=False)
        monkeypatch.delenv("SECRET_SOURCE", raising=False)

        settings = create_settings_with_env_file(
            env_file=""
        )  # Empty string to skip loading any .env file

        # Test LLM defaults
        assert settings.llm_model == "flash"
        assert settings.llm_model_flash == "gemini-2.5-flash"
        assert settings.llm_model_pro == "gemini-2.5-pro"
        assert settings.llm_model_lite == "gemini-2.5-flash-lite"
        assert settings.llm_rate_limit_rpm_mul == 0.975

        # Test Vertex defaults
        assert settings.llm_use_vertex is True
        assert settings.llm_vertex_regions == ["global"]

        # Test API key defaults
        assert settings.llm_api_key_name == "LLM_API_KEY"

        # Test Argo defaults
        assert settings.argo_server == "https://localhost:2746"
        assert settings.argo_namespace == "argo"

        # Test Secret Management defaults
        assert settings.secret_source == "local"
        assert settings.google_project is None

    def test_load_from_env_file(self, tmp_path: Path, monkeypatch):
        """Test loading settings from a temporary .env file."""
        # Unset environment variables that would override env file values
        monkeypatch.delenv("GOOGLE_PROJECT", raising=False)
        monkeypatch.delenv("SECRET_SOURCE", raising=False)

        # Create a temporary .env file
        env_file = tmp_path / ".env"
        env_content = """
LLM_MODEL=pro
LLM_MODEL_FLASH=custom-flash-model
SECRET_SOURCE=gcp
GOOGLE_PROJECT=my-project
ARGO_NAMESPACE=custom-argo
LOGGING_LEVEL=DEBUG
"""
        env_file.write_text(env_content)

        # Create settings with the custom env file
        settings = create_settings_with_env_file(env_file=str(env_file))

        # Verify values were loaded from the .env file
        assert settings.llm_model == "pro"
        assert settings.llm_model_flash == "custom-flash-model"
        assert settings.secret_source == "gcp"
        assert settings.google_project == "my-project"
        assert settings.argo_namespace == "custom-argo"
        assert settings.logging_level == "DEBUG"

    def test_dynamic_env_file_reload(self, tmp_path: Path):
        """Test that creating new Settings instances picks up changes in .env file."""
        env_file = tmp_path / ".env"

        # Write initial values
        env_content_v1 = """
LLM_MODEL=flash
ARGO_NAMESPACE=ns-v1
LOGGING_LEVEL=INFO
"""
        env_file.write_text(env_content_v1)

        # Load settings - first version
        settings_v1 = create_settings_with_env_file(env_file=str(env_file))
        assert settings_v1.llm_model == "flash"
        assert settings_v1.argo_namespace == "ns-v1"
        assert settings_v1.logging_level == "INFO"

        # Modify the .env file
        env_content_v2 = """
LLM_MODEL=pro
ARGO_NAMESPACE=ns-v2
LOGGING_LEVEL=DEBUG
"""
        env_file.write_text(env_content_v2)

        # Create new Settings instance - should pick up new values
        settings_v2 = create_settings_with_env_file(env_file=str(env_file))
        assert settings_v2.llm_model == "pro"
        assert settings_v2.argo_namespace == "ns-v2"
        assert settings_v2.logging_level == "DEBUG"

        # Original instance should still have old values
        assert settings_v1.llm_model == "flash"
        assert settings_v1.argo_namespace == "ns-v1"
        assert settings_v1.logging_level == "INFO"

    def test_env_vars_override_env_file(self, tmp_path: Path, monkeypatch):
        """Test that environment variables take precedence over .env file."""
        # Create .env file with some values
        env_file = tmp_path / ".env"
        env_content = """
LLM_MODEL=flash
ARGO_NAMESPACE=file-ns
LOGGING_LEVEL=INFO
"""
        env_file.write_text(env_content)

        # Set environment variable that should override the file
        monkeypatch.setenv("ARGO_NAMESPACE", "env-var-ns")
        monkeypatch.setenv("LOGGING_LEVEL", "DEBUG")

        # Load settings
        settings = create_settings_with_env_file(env_file=str(env_file))

        # Env var should override file value
        assert settings.argo_namespace == "env-var-ns"
        assert settings.logging_level == "DEBUG"

        # File value should be used when no env var exists
        assert settings.llm_model == "flash"

    def test_get_settings_function(self):
        """Test the get_settings() function returns a Settings instance."""
        settings = get_settings()
        assert isinstance(settings, Settings)

        # Should return a new instance each time
        settings2 = get_settings()
        assert settings is not settings2
        assert isinstance(settings2, Settings)

    def test_get_settings_value_function(self, tmp_path: Path, monkeypatch):
        """Test the get_settings_value() function for dynamic value retrieval."""
        # Unset environment variables that would override env file values
        monkeypatch.delenv("GOOGLE_PROJECT", raising=False)
        monkeypatch.delenv("SECRET_SOURCE", raising=False)

        # Create a temporary .env file
        env_file = tmp_path / ".env"
        env_content = """
LLM_MODEL=lite
LOGGING_LEVEL=WARNING
SECRET_SOURCE=gcp
GOOGLE_PROJECT=test-project
WORKFLOW_FILE_DIR=/custom/workflows
"""
        env_file.write_text(env_content)

        # Monkey-patch get_settings to use our temp file
        original_get_settings = get_settings

        def mock_get_settings():
            return create_settings_with_env_file(env_file=str(env_file))

        # Replace the module's get_settings function
        import common_core.global_config.settings as settings_module

        settings_module.get_settings = mock_get_settings

        try:
            # Test retrieving various values
            assert get_settings_value("llm_model") == "lite"
            assert get_settings_value("logging_level") == "WARNING"
            assert get_settings_value("secret_source") == "gcp"
            assert get_settings_value("google_project") == "test-project"
            assert get_settings_value("workflow_file_dir") == "/custom/workflows"

            # Update the .env file
            env_content_v2 = """
LLM_MODEL=pro
LOGGING_LEVEL=ERROR
"""
            env_file.write_text(env_content_v2)

            # Should get new values on next call
            assert get_settings_value("llm_model") == "pro"
            assert get_settings_value("logging_level") == "ERROR"

        finally:
            # Restore original function
            settings_module.get_settings = original_get_settings

    def test_get_settings_value_invalid_field(self):
        """Test that get_settings_value raises AttributeError for invalid fields."""
        with pytest.raises(AttributeError):
            get_settings_value("nonexistent_field")

    def test_get_settings_value_case_insensitive(self):
        """Test that get_settings_value handles uppercase parameter names."""
        # Test with various case combinations
        assert get_settings_value("llm_model") == get_settings_value("LLM_MODEL")
        assert get_settings_value("argo_server") == get_settings_value("ARGO_SERVER")
        assert get_settings_value("Argo_Server") == get_settings_value("ARGO_SERVER")
        assert get_settings_value("logging_level") == get_settings_value(
            "LOGGING_LEVEL"
        )

    def test_boolean_conversion(self, tmp_path: Path):
        """Test that boolean values are properly converted from strings."""
        env_file = tmp_path / ".env"

        # Test various boolean representations using DB_CACHE_ENABLED
        test_cases = [
            ("true", True),
            ("True", True),
            ("TRUE", True),
            ("1", True),
            ("false", False),
            ("False", False),
            ("FALSE", False),
            ("0", False),
        ]

        for str_value, expected_bool in test_cases:
            env_content = f"DB_CACHE_ENABLED={str_value}"
            env_file.write_text(env_content)

            settings = create_settings_with_env_file(env_file=str(env_file))
            assert (
                settings.db_cache_enabled is expected_bool
            ), f"Failed for value: {str_value}"

    def test_path_resolution(self):
        """Test that path fields properly resolve to absolute paths."""
        settings = create_settings_with_env_file(env_file=None)

        # Check that local_object_store_dir is an absolute path
        local_store_path = Path(settings.local_object_store_dir)
        assert local_store_path.is_absolute()

        # Check that workflow_file_dir is an absolute path
        workflow_path = Path(settings.workflow_file_dir)
        assert workflow_path.is_absolute()

    def test_settings_isolation_between_tests(self, tmp_path: Path):
        """Test that settings in one test don't affect another."""
        # Create two different env files
        env_file1 = tmp_path / "env1.env"
        env_file1.write_text("LLM_MODEL=flash\nLOGGING_LEVEL=INFO")

        env_file2 = tmp_path / "env2.env"
        env_file2.write_text("LLM_MODEL=pro\nLOGGING_LEVEL=DEBUG")

        # Load from first file
        settings1 = create_settings_with_env_file(env_file=str(env_file1))
        assert settings1.llm_model == "flash"
        assert settings1.logging_level == "INFO"

        # Load from second file
        settings2 = create_settings_with_env_file(env_file=str(env_file2))
        assert settings2.llm_model == "pro"
        assert settings2.logging_level == "DEBUG"

        # First settings should be unchanged
        assert settings1.llm_model == "flash"
        assert settings1.logging_level == "INFO"

    def test_complex_scenario_with_multiple_changes(self, tmp_path: Path, monkeypatch):
        """Test a complex scenario with multiple configuration sources and changes."""
        env_file = tmp_path / ".env"

        # Step 1: Start with defaults
        settings = create_settings_with_env_file(env_file=None)
        assert settings.llm_model == "flash"
        assert settings.argo_namespace == "argo"

        # Step 2: Add .env file
        env_file.write_text("LLM_MODEL=pro\nARGO_NAMESPACE=file-ns")
        settings = create_settings_with_env_file(env_file=str(env_file))
        assert settings.llm_model == "pro"
        assert settings.argo_namespace == "file-ns"

        # Step 3: Override with environment variable
        monkeypatch.setenv("ARGO_NAMESPACE", "env-ns")
        settings = create_settings_with_env_file(env_file=str(env_file))
        assert settings.llm_model == "pro"  # From file
        assert settings.argo_namespace == "env-ns"  # From env var

        # Step 4: Update .env file
        env_file.write_text(
            "LLM_MODEL=lite\nARGO_NAMESPACE=new-file-ns\nLOGGING_LEVEL=ERROR"
        )
        settings = create_settings_with_env_file(env_file=str(env_file))
        assert settings.llm_model == "lite"  # Updated from file
        assert settings.argo_namespace == "env-ns"  # Still from env var
        assert settings.logging_level == "ERROR"  # New from file

        # Step 5: Remove env var
        monkeypatch.delenv("ARGO_NAMESPACE")
        settings = create_settings_with_env_file(env_file=str(env_file))
        assert settings.argo_namespace == "new-file-ns"  # Now from file

    def test_alias_field_names(self, tmp_path: Path):
        """Test that field aliases work correctly with environment variables."""
        env_file = tmp_path / ".env"

        # Use the alias names (uppercase) in the .env file
        env_content = """
LLM_MODEL=pro
LLM_MODEL_FLASH=alias-flash
LLM_MODEL_PRO=alias-pro
ARGO_SERVER=https://argo.example.com
LOCAL_OBJECT_STORE=/tmp/custom/store
"""
        env_file.write_text(env_content)

        settings = create_settings_with_env_file(env_file=str(env_file))

        # Verify aliases are properly mapped to field names
        assert settings.llm_model == "pro"
        assert settings.llm_model_flash == "alias-flash"
        assert settings.llm_model_pro == "alias-pro"
        assert settings.argo_server == "https://argo.example.com"
        assert settings.local_object_store_dir == "/tmp/custom/store"
