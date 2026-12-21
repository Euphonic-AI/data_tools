"""Global Settings using Pydantic BaseSettings for Common Core."""

from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global configuration settings for Common Core.

    This class uses pydantic_settings to load configuration from environment
    variables with validation and type checking. Settings can be easily
    overridden in tests by creating new instances with different values.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # LLM Configuration
    llm_model: str = Field(
        default="flash", alias="LLM_MODEL", description="Default LLM model to use"
    )
    llm_model_flash: str = Field(
        default="gemini-2.5-flash",
        alias="LLM_MODEL_FLASH",
        description="Flash model for quick responses",
    )
    llm_model_lite: str = Field(
        default="gemini-2.5-flash-lite",
        alias="LLM_MODEL_LITE",
        description="Lite model for simple tasks",
    )
    llm_model_pro: str = Field(
        default="gemini-2.5-pro",
        alias="LLM_MODEL_PRO",
        description="Pro model for complex tasks",
    )
    llm_model_preview: str = Field(
        default="gemini-3.1-pro-preview",
        alias="LLM_MODEL_PREVIEW",
        description="Preview model for experimental features",
    )
    llm_rate_limit_rpm_mul: float = Field(
        default=0.975,
        alias="LLM_RATE_LIMIT_RPM_MUL",
        description="Multiplier on rate limit to use for LLM calls",
        gt=0.0,
    )

    # Vertex AI Configuration
    llm_use_vertex: bool = Field(
        default=True,
        alias="LLM_USE_VERTEX",
        description=(
            "Route Gemini calls through Vertex AI (regional endpoints, GCP auth) "
            "instead of the public generativelanguage.googleapis.com API. "
            "Set to False to opt out per-environment and use an API key instead."
        ),
    )
    llm_vertex_regions: list[str] = Field(
        default_factory=lambda: ["global"],
        alias="LLM_VERTEX_REGIONS",
        description=(
            "Vertex AI locations. Default ['global'] uses Google's "
            "internal cross-region routing — DSQ pools across all regions, "
            "automatic failover. With multiple entries the GeminiProvider "
            "round-robins across them client-side, which is useful only "
            "when data residency or specific regional features force a "
            "fixed region. JSON-encoded in env vars (e.g. "
            "LLM_VERTEX_REGIONS='[\"global\"]')."
        ),
    )

    llm_max_output_tokens: int = Field(
        default=65535,
        alias="LLM_MAX_OUTPUT_TOKENS",
        description="Default maximum output tokens for LLM responses",
    )

    # API Key Names (Aliases for secret manager)
    llm_api_key_name: str = Field(
        default="LLM_API_KEY",
        description="Alias name for LLM API key in secret manager",
    )

    # Argo Workflow Configuration
    argo_server: str = Field(
        default="https://localhost:2746",
        alias="ARGO_SERVER",
        description="Argo workflow server URL",
    )
    argo_namespace: str = Field(
        default="argo", alias="ARGO_NAMESPACE", description="Argo namespace"
    )

    # Local Object Store
    local_object_store_dir: str = Field(
        default_factory=lambda: str(
            Path("tmp", "euphonic", "local_object_store").resolve()
        ),
        alias="LOCAL_OBJECT_STORE",
        description="Directory for local object storage",
    )

    # Secret Management Configuration
    secret_source: str = Field(
        default="local",
        alias="SECRET_SOURCE",
        description="Source for secrets: 'local' (environment variables) or 'gcp' (GCP Secret Manager)",
    )
    google_project: str | None = Field(
        default=None,
        alias="GOOGLE_PROJECT",
        description="GCP project ID for Secret Manager (required when secret_source='gcp')",
    )

    # Workflow Configuration
    workflow_file_dir: str = Field(
        default_factory=lambda: str((Path.cwd() / "workflows").resolve()),
        alias="WORKFLOW_FILE_DIR",
        description="Directory for workflow files",
    )

    # Database Read Cache Configuration
    db_cache_enabled: bool = Field(
        default=True,
        alias="DB_CACHE_ENABLED",
        description="Enable/disable database query caching globally",
    )
    db_cache_ttl_days: float = Field(
        default=7.0,
        alias="DB_CACHE_TTL_DAYS",
        description="Default TTL in days for cached database queries",
    )
    db_cache_directory: str = Field(
        default_factory=lambda: str(Path("tmp", "euphonic", "db_cache").resolve()),
        alias="DB_CACHE_DIRECTORY",
        description="Directory for persistent disk cache storage",
    )
    db_cache_size_limit: int = Field(
        default=1073741824,  # 1GB default
        alias="DB_CACHE_SIZE_LIMIT",
        description="Maximum cache size in bytes (0 = unlimited)",
    )
    db_cache_include_connections: list[str] = Field(
        default_factory=list,  # Empty list = include all
        alias="DB_CACHE_INCLUDE_CONNECTIONS",
        description="Database connections to include in caching (empty=all)",
    )
    db_cache_exclude_connections: list[str] = Field(
        default_factory=lambda: ["POSTGRES"],
        alias="DB_CACHE_EXCLUDE_CONNECTIONS",
        description="Database connections to exclude from caching",
    )
    db_cache_use_fanout: bool = Field(
        default=False,
        alias="DB_CACHE_USE_FANOUT",
        description="Use FanoutCache for better concurrent write performance",
    )
    db_cache_fanout_shards: int = Field(
        default=8,
        alias="DB_CACHE_FANOUT_SHARDS",
        description="Number of database shards for FanoutCache (reduces write blocking)",
    )
    db_should_check_cache_capacity: bool = Field(
        default=False,
        alias="DB_SHOULD_CHECK_CACHE_CAPACITY",
        description="Whether to check cache capacity during operations and log warnings if near or at limit",
    )

    # Database Connection Refresh Configuration
    db_connection_refresh_interval: int = Field(
        default=50,
        alias="DB_CONNECTION_REFRESH_INTERVAL",
        description=(
            "Number of queries after which to close and reopen the database connection "
            "during multi-row query execution. 0 = disabled. "
            "Useful for working around ODBC driver stability issues with long-running connections."
        ),
        ge=0,
    )

    token_cache_enabled: bool = Field(
        default=True,
        alias="TOKEN_CACHE_ENABLED",
        description=(
            "Enable/disable token caching globally. Warning: disabling may lead to rate limiting "
            "from external APIs."
        ),
    )
    token_cache_directory: str = Field(
        default_factory=lambda: str(Path("tmp", "euphonic", "token_cache").resolve()),
        alias="TOKEN_CACHE_DIRECTORY",
        description="Directory for persistent token cache storage",
    )
    token_cache_buffer_seconds: int = Field(
        default=900,  # 15 minutes
        alias="TOKEN_CACHE_BUFFER_SECONDS",
        description=(
            "Buffer time in seconds before actual oauth token expiry to consider it expired. "
            "Avoids auth timeout during long-running tasks."
        ),
    )

    # Logging Configuration
    logging_level: str = Field(
        default="INFO",
        alias="LOGGING_LEVEL",
        description="Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )
    logging_type: str = Field(
        default="local",
        alias="LOGGING_TYPE",
        description=(
            "Logging output type: 'local' for human-readable stdout/stderr logs, "
            "'gcp' for GCP Cloud Logging structured JSON format"
        ),
    )
    logging_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        alias="LOGGING_FORMAT",
        description="Format string for local logging (ignored when logging_type='gcp')",
    )


def get_settings() -> Settings:
    """Get the global settings instance.

    This function creates a new Settings instance each time it's called,
    allowing for easy testing and runtime configuration changes.

    Returns:
        Settings: The configuration settings instance
    """
    return Settings()


def get_settings_value(parameter_name: str) -> Any:
    """Get a specific setting value by name.

    This function provides dynamic access to settings values when the
    parameter name is not known at compile time. For static access,
    prefer using get_settings().attribute_name for type safety.

    Args:
        parameter_name: The name of the setting attribute to retrieve

    Returns:
        The value of the requested setting

    Raises:
        AttributeError: If the parameter_name doesn't exist in Settings

    Example:
        >>> get_settings_value("llm_model")
        'flash'
        >>> get_settings_value("logging_level")
        'INFO'
    """
    settings = get_settings()
    return getattr(settings, parameter_name.lower())
