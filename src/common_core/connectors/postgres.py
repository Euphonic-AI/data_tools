"""PostgreSQL connector, using the psqlODBC "PostgreSQL Unicode" driver.

Install the driver with ``apt-get install odbc-postgresql`` (Debian/Ubuntu) or
``brew install psqlodbc`` (macOS).

Connection JSON::

    {"type": "postgres", "host": "localhost", "port": 5432,
     "database": "mydb", "user": "me", "password": "..."}
"""

from common_core.connectors.registry import register_odbc_connector


@register_odbc_connector(
    "postgres",
    required_fields=("host", "port", "database", "user", "password"),
    description="PostgreSQL via the psqlODBC 'PostgreSQL Unicode' driver.",
)
def postgres_connection_string(conn: dict) -> str:
    """Build a psqlODBC connection string."""
    return (
        "DRIVER={PostgreSQL Unicode};"
        f"SERVER={conn['host']};"
        f"PORT={conn['port']};"
        f"DATABASE={conn['database']};"
        f"UID={conn['user']};"
        f"PWD={conn['password']};"
    )
