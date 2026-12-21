"""Fixtures and utility functions for testing database integrations."""

# standard library
import socket

import pytest

# local
from common_core.tools import tools
import os
import base64
import json

from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceMessage,
)


def quick_sql(connection_name: str, sql: str):
    """Quickly run a SQL query against the specified connection."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": connection_name,
            "database_sql_query": sql,
        },
    )
    results = tools["transform_database_raw_sql"](msg, config)
    return results


def _postgres_reachable(host: str, port: int, timeout: float = 2.0) -> bool:
    """Return True if a TCP connection to the Postgres server can be opened."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture
def set_postgres_secrets(monkeypatch):
    """Set up connection secrets for testing."""
    # set POSTGRES secret
    postgres_host = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port = os.getenv("POSTGRES_PORT", 5432)
    postgres_db = os.getenv("POSTGRES_DB", "default")
    postgres_user = os.getenv("POSTGRES_USER", "postgres")
    postgres_password = os.getenv("POSTGRES_PASSWORD", "postgres")
    if not _postgres_reachable(postgres_host, int(postgres_port)):
        pytest.skip(
            f"PostgreSQL not reachable at {postgres_host}:{postgres_port}. "
            "Set POSTGRES_HOST/POSTGRES_PORT/POSTGRES_DB/POSTGRES_USER/POSTGRES_PASSWORD "
            "to run database tests."
        )
    postgres_secret_json = {
        "type": "postgres",
        "host": postgres_host,
        "port": postgres_port,
        "database": postgres_db,
        "user": postgres_user,
        "password": postgres_password,
    }
    postgres_secret_json_str = json.dumps(postgres_secret_json)

    # Make sure we built the secret correctly
    postgres_secret_env = os.getenv("POSTGRES", None)
    if postgres_secret_env:
        postgres_secret_env_decoded = (
            base64.b64decode(postgres_secret_env).decode("utf-8")
            if postgres_secret_env
            else None
        )
        postgres_secret_env_json = json.loads(postgres_secret_env_decoded)
        assert (
            postgres_secret_json == postgres_secret_env_json
        ), "POSTGRES secret environment variable does not match the value constructed from other POSTGRES_* env vars"
    postgres_secret_encoded: str = base64.b64encode(
        postgres_secret_json_str.encode("utf-8")
    ).decode("utf-8")

    # Set the main POSTGRES secret
    monkeypatch.setenv("POSTGRES", postgres_secret_encoded)

    # Create POSTGRES_INVALID_PORT by modifying the port
    postgres_invalid_port_json = postgres_secret_json.copy()
    postgres_invalid_port_json["port"] = 5555
    postgres_secret_invalid_port = json.dumps(postgres_invalid_port_json)
    encoded_invalid_port = base64.b64encode(
        postgres_secret_invalid_port.encode("utf-8")
    ).decode("utf-8")
    monkeypatch.setenv("POSTGRES_INVALID_PORT", encoded_invalid_port)

    # Create POSTGRES_INVALID_USER by modifying user and password
    postgres_invalid_user_json = postgres_secret_json.copy()
    postgres_invalid_user_json["user"] = "NO_SUCH_USER"
    postgres_invalid_user_json["password"] = "WRONG_PASSWORD"
    postgres_secret_invalid_user = json.dumps(postgres_invalid_user_json)
    encoded_invalid_user = base64.b64encode(
        postgres_secret_invalid_user.encode("utf-8")
    ).decode("utf-8")
    monkeypatch.setenv("POSTGRES_INVALID_USER", encoded_invalid_user)


@pytest.fixture
def set_http_test_secrets(monkeypatch):
    """Set up HTTP API connection secrets for testing make_http_request."""
    # Create test API connections with different auth types

    # Bearer token auth
    bearer_config = {
        "auth_type": "bearer",
        "token": "test_bearer_token_123",
        "base_url": "https://api.example.com",
    }
    bearer_encoded = base64.b64encode(json.dumps(bearer_config).encode()).decode()
    monkeypatch.setenv("TEST_API_BEARER", bearer_encoded)

    # OAuth auth
    oauth_config = {
        "auth_type": "oauth",
        "grant_type": "client_credentials",
        "token_url": "https://api.example.com/oauth/token",
        "client_id": "test_client_id",
        "client_secret": "test_client_secret",
        "base_url": "https://api.example.com",
    }
    oauth_encoded = base64.b64encode(json.dumps(oauth_config).encode()).decode()
    monkeypatch.setenv("TEST_API_OAUTH", oauth_encoded)

    # API Key auth (header)
    apikey_config = {
        "auth_type": "apikey",
        "api_key": "test_api_key_123",
        "key_location": "header",
        "key_name": "X-API-Key",
        "base_url": "https://api.example.com",
    }
    apikey_encoded = base64.b64encode(json.dumps(apikey_config).encode()).decode()
    monkeypatch.setenv("TEST_API_APIKEY", apikey_encoded)

    # Basic auth
    basic_config = {
        "auth_type": "basic",
        "username": "test_user",
        "password": "test_password",
        "base_url": "https://api.example.com",
    }
    basic_encoded = base64.b64encode(json.dumps(basic_config).encode()).decode()
    monkeypatch.setenv("TEST_API_BASIC", basic_encoded)

    # No auth
    none_config = {
        "auth_type": "none",
        "base_url": "https://api.example.com",
    }
    none_encoded = base64.b64encode(json.dumps(none_config).encode()).decode()
    monkeypatch.setenv("TEST_API", none_encoded)


@pytest.fixture(autouse=True)
def default_llm_to_api_key_mode(monkeypatch):
    """Route LLM tests through the API-key code path.

    The production default is ``LLM_USE_VERTEX=true`` (Vertex AI with regional
    round-robin). Tool tests predate Vertex support and patch ``GeminiProvider``
    with a ``lambda api_key: mock_provider`` signature, so we opt them out of
    Vertex mode here. Vertex-specific behavior is covered separately in
    ``tests/common_core/interfaces/llm/test_gemini.py``.
    """
    monkeypatch.setenv("LLM_USE_VERTEX", "false")
    # Unit tests mock the LLM provider, but the tools still look the key up
    # before calling it. Use a placeholder when no real key is configured.
    if not os.getenv("LLM_API_KEY"):
        monkeypatch.setenv("LLM_API_KEY", "placeholder-key-for-mocked-tests")


@pytest.fixture
def disable_db_cache(monkeypatch):
    """Fixture to disable database caching for tests."""
    monkeypatch.setenv("DB_CACHE_ENABLED", "false")
    yield


@pytest.fixture
def disable_token_cache(monkeypatch):
    """Fixture to disable token caching for tests."""
    monkeypatch.setenv("TOKEN_CACHE_ENABLED", "false")
    yield
