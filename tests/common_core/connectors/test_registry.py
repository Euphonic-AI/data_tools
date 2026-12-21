"""Tests for the ODBC connector registry."""

from unittest.mock import MagicMock, patch

import pyodbc
import pytest

from common_core.connectors import (
    build_connection_string,
    get_odbc_connector,
    list_odbc_connectors,
    register_odbc_connector,
    unregister_odbc_connector,
)

POSTGRES_JSON = {
    "type": "postgres",
    "host": "db.example.com",
    "port": 5432,
    "database": "analytics",
    "user": "reader",
    "password": "secret",
}


@pytest.fixture
def example_connector():
    """Register a throwaway connector type and remove it afterwards."""

    @register_odbc_connector(
        "exampledb",
        required_fields=("dsn",),
        description="Test-only connector.",
    )
    def _build(conn: dict) -> str:
        return f"DSN={conn['dsn']}"  # no trailing ';' on purpose

    yield "exampledb"
    unregister_odbc_connector("exampledb")


def test_postgres_is_registered_by_default():
    assert "postgres" in list_odbc_connectors()
    assert get_odbc_connector("POSTGRES").type == "postgres"


def test_postgres_connection_string():
    assert build_connection_string(POSTGRES_JSON) == (
        "DRIVER={PostgreSQL Unicode};SERVER=db.example.com;PORT=5432;"
        "DATABASE=analytics;UID=reader;PWD=secret;"
    )


def test_extra_parameters_are_appended():
    conn = {**POSTGRES_JSON, "extra_parameters": {"sslmode": "require"}}
    assert build_connection_string(conn).endswith("PWD=secret;sslmode=require;")


@pytest.mark.parametrize("conn", [{}, {"type": ""}, {"type": None}])
def test_missing_type(conn):
    with pytest.raises(ValueError, match="No connection type found"):
        build_connection_string(conn)


def test_unknown_type_lists_registered_types():
    with pytest.raises(ValueError, match="'nosuchdb' is not supported") as exc:
        build_connection_string({"type": "nosuchdb"})
    assert "postgres" in str(exc.value)


def test_missing_required_fields_are_named():
    with pytest.raises(
        ValueError, match=r"missing required field\(s\): \['password'\]"
    ):
        build_connection_string(
            {k: v for k, v in POSTGRES_JSON.items() if k != "password"}
        )


def test_custom_connector(example_connector):
    assert list_odbc_connectors()[example_connector] == "Test-only connector."
    # Type lookup is case-insensitive and a trailing ';' is added if missing.
    assert build_connection_string({"type": "ExampleDB", "dsn": "x"}) == "DSN=x;"


def test_duplicate_registration_needs_replace(example_connector):
    with pytest.raises(ValueError, match="already registered"):
        register_odbc_connector(example_connector)(lambda conn: "")

    register_odbc_connector(example_connector, replace=True)(lambda conn: "DSN=new;")
    assert build_connection_string({"type": example_connector}) == "DSN=new;"


def test_empty_type_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        register_odbc_connector("  ")


def test_fetch_connection_uses_registered_connector(example_connector):
    """A registered connector is usable by the database tools without changes."""
    from common_core.tools.database_integrations import _fetch_connection

    with patch(
        "common_core.tools.database_integrations.pyodbc.connect",
        return_value=MagicMock(spec=pyodbc.Connection),
    ) as mock_connect:
        _fetch_connection({"type": example_connector, "dsn": "warehouse"})

    mock_connect.assert_called_once_with("DSN=warehouse;")
