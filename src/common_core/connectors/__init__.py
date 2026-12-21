"""Data connectors: how tools reach external databases.

Importing this package registers the built-in connectors (currently
``postgres``). To add one, see ``docs/adding-a-data-connector.md``.
"""

from common_core.connectors.registry import (
    OdbcConnector,
    build_connection_string,
    get_odbc_connector,
    list_odbc_connectors,
    register_odbc_connector,
    unregister_odbc_connector,
)

# Built-in connectors register themselves on import.
from common_core.connectors import postgres  # noqa: F401

__all__ = [
    "OdbcConnector",
    "build_connection_string",
    "get_odbc_connector",
    "list_odbc_connectors",
    "register_odbc_connector",
    "unregister_odbc_connector",
]
