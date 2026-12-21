"""Registry of ODBC database connectors.

A *connector* turns a connection JSON (the decoded secret that a tool looks up
by ``database_connection_name``) into a pyodbc connection string. Every tool
that talks to a database goes through :func:`build_connection_string`, so
registering a connector makes a new database type available to
``retrieve_database_data``, ``store_database_data`` and
``transform_database_raw_sql`` without touching those tools.

Example::

    from common_core.connectors import register_odbc_connector

    @register_odbc_connector(
        "mysql",
        required_fields=("host", "port", "database", "user", "password"),
        description="MySQL via the MySQL Connector/ODBC driver.",
    )
    def mysql_connection_string(conn: dict) -> str:
        return (
            "DRIVER={MySQL ODBC 8.0 Unicode Driver};"
            f"SERVER={conn['host']};PORT={conn['port']};"
            f"DATABASE={conn['database']};"
            f"UID={conn['user']};PWD={conn['password']};"
        )

See ``docs/adding-a-data-connector.md`` for the full guide.
"""

# standard libraries
from dataclasses import dataclass
from typing import Callable

ConnectionStringBuilder = Callable[[dict], str]


@dataclass(frozen=True)
class OdbcConnector:
    """A registered ODBC connector.

    Attributes:
        type: Value of the ``type`` key in the connection JSON (lower case).
        build: Function that returns a pyodbc connection string ending in ``;``.
        required_fields: Keys that must be present in the connection JSON.
        description: One-line, human-readable description.
    """

    type: str
    build: ConnectionStringBuilder
    required_fields: tuple[str, ...] = ()
    description: str = ""


_REGISTRY: dict[str, OdbcConnector] = {}


def register_odbc_connector(
    connection_type: str,
    *,
    required_fields: tuple[str, ...] = (),
    description: str = "",
    replace: bool = False,
) -> Callable[[ConnectionStringBuilder], ConnectionStringBuilder]:
    """Register a function that builds a connection string for ``connection_type``.

    Args:
        connection_type: Value of ``type`` in the connection JSON. Case-insensitive.
        required_fields: Connection JSON keys the builder needs. Missing keys raise
            a ``ValueError`` that names them, before the builder runs.
        description: One-line description, shown by :func:`list_odbc_connectors`.
        replace: Allow overriding an existing registration (e.g. to swap the
            driver name for a built-in type). Defaults to ``False``.

    Returns:
        A decorator that registers the builder and returns it unchanged.

    Raises:
        ValueError: If the type is empty, or already registered and ``replace`` is False.
    """
    key = connection_type.strip().lower()
    if not key:
        raise ValueError("connection_type must be a non-empty string.")

    def decorator(builder: ConnectionStringBuilder) -> ConnectionStringBuilder:
        if key in _REGISTRY and not replace:
            raise ValueError(
                f"An ODBC connector for type '{key}' is already registered. "
                "Pass replace=True to override it."
            )
        _REGISTRY[key] = OdbcConnector(
            type=key,
            build=builder,
            required_fields=tuple(required_fields),
            description=description,
        )
        return builder

    return decorator


def unregister_odbc_connector(connection_type: str) -> None:
    """Remove a registered connector. Missing types are ignored (useful in tests)."""
    _REGISTRY.pop(connection_type.strip().lower(), None)


def get_odbc_connector(connection_type: str) -> OdbcConnector:
    """Return the connector registered for ``connection_type``.

    Raises:
        ValueError: If no connector is registered for that type.
    """
    key = connection_type.strip().lower()
    try:
        return _REGISTRY[key]
    except KeyError:
        raise ValueError(
            f"ODBC connection type '{key}' is not supported by this tool. "
            f"Registered types: {sorted(_REGISTRY)}"
        ) from None


def list_odbc_connectors() -> dict[str, str]:
    """Return ``{type: description}`` for every registered connector."""
    return {key: _REGISTRY[key].description for key in sorted(_REGISTRY)}


def build_connection_string(conn_json: dict) -> str:
    """Build the pyodbc connection string for a connection JSON.

    Looks up the connector by ``conn_json["type"]``, checks its required fields,
    calls its builder, then appends any ``extra_parameters`` as ``key=value;``
    pairs. ``extra_parameters`` works the same way for every connector.

    Raises:
        ValueError: If ``type`` is missing, unknown, or required fields are missing.
    """
    conn_type = str(conn_json.get("type") or "").strip().lower()
    if not conn_type:
        raise ValueError(
            "No connection type found in the ODBC connection JSON. "
            "Please provide a valid 'type' key in the connection JSON."
        )
    connector = get_odbc_connector(conn_type)

    missing = [f for f in connector.required_fields if f not in conn_json]
    if missing:
        raise ValueError(
            f"ODBC connection JSON for type '{conn_type}' is missing required "
            f"field(s): {missing}"
        )

    connection_string = connector.build(conn_json)
    if connection_string and not connection_string.endswith(";"):
        connection_string += ";"

    for key, value in (conn_json.get("extra_parameters") or {}).items():
        connection_string += f"{key}={value};"

    return connection_string
