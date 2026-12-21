"""Unit tests for the optional ``database_query_timeout_s`` parameter.

The parameter must default to *unset* so existing callers keep
pyodbc's historical wait-indefinitely behaviour; when provided it
should be applied to the connection as ``connection.timeout`` before
the query runs. Both paths are exercised here with a mocked pyodbc
connection (no real database).
"""

# Standard Library
import json
from unittest.mock import MagicMock, Mock, patch

# Third Party
import pandas as pd
import pyodbc

# Local
from common_core.data_classes.base_classes import ServiceConfig, ServiceMessage
from common_core.tools import tools

_PG_CONFIG = {
    "type": "postgres",
    "host": "localhost",
    "port": "5432",
    "database": "testdb",
    "user": "tester",
    "password": "secret",
}

# Sentinel so we can tell "never assigned" apart from a real timeout value.
_UNSET = "UNSET"


def _mock_connection() -> MagicMock:
    conn = MagicMock(spec=pyodbc.Connection)
    conn.__enter__ = Mock(return_value=conn)
    conn.__exit__ = Mock(return_value=None)
    conn.timeout = _UNSET
    return conn


@patch("common_core.tools.database_integrations.pyodbc.connect")
@patch("common_core.tools.database_integrations.secret_fetcher_base64decode")
def test_timeout_unset_by_default(mock_secret, mock_connect):
    """Omitting the param leaves connection.timeout untouched."""
    mock_secret.return_value = json.dumps(_PG_CONFIG)
    conn = _mock_connection()
    mock_connect.return_value = conn

    with patch("pandas.read_sql", return_value=pd.DataFrame({"n": [1]})):
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": "SELECT 1 AS n",
            }
        )
        tools["retrieve_database_data"](ServiceMessage(), config)

    assert conn.timeout == _UNSET


@patch("common_core.tools.database_integrations.pyodbc.connect")
@patch("common_core.tools.database_integrations.secret_fetcher_base64decode")
def test_timeout_applied_when_provided(mock_secret, mock_connect):
    """Passing the param sets connection.timeout (as an int) before the query."""
    mock_secret.return_value = json.dumps(_PG_CONFIG)
    conn = _mock_connection()
    mock_connect.return_value = conn

    with patch("pandas.read_sql", return_value=pd.DataFrame({"n": [1]})):
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": "SELECT 1 AS n",
                "database_query_timeout_s": 300,
            }
        )
        tools["retrieve_database_data"](ServiceMessage(), config)

    assert conn.timeout == 300
    assert isinstance(conn.timeout, int)
