# Adding a data connector

A *data connector* lets workflow tools read from or write to an outside system.
This guide shows which of the three connector patterns to use and walks
through each one.

| You want to reach… | Pattern | Code to write |
|---|---|---|
| A SQL database that has an ODBC driver (MySQL, SQL Server, Snowflake, SQLite, …) | [A. ODBC connector](#a-odbc-database-connector) | About 15 lines: one registered function |
| A REST API with bearer, API-key, basic or OAuth 2.0 auth | [B. HTTP connection](#b-http-api-connection-no-code) | None: a connection secret and `make_http_request` |
| An API that needs SDK calls, pagination, bulk jobs or reshaping | [C. Client + tool](#c-api-client--tool) | A client module, one or more tools, and tests |

Start with the simplest pattern that works. Many APIs need only pattern B.

## How connections are configured

Tools never accept credentials directly. A tool takes a **connection name**
(`database_connection_name`, `api_connection_name`, …) and looks up a secret of
that name. The secret's value is a **base64-encoded JSON object**.

Where the secret comes from depends on `SECRET_SOURCE`:

- `local` (the default): an environment variable with the same name as the
  connection.
- `gcp`: a secret of that name in GCP Secret Manager, in project
  `GOOGLE_PROJECT`.

For example, to define a local Postgres connection named `MY_WAREHOUSE`:

```bash
export MY_WAREHOUSE=$(printf '%s' '{"type":"postgres","host":"localhost","port":5432,"database":"analytics","user":"me","password":"..."}' | base64 | tr -d '\n')
```

A workflow node then passes `"database_connection_name": "MY_WAREHOUSE"`.
Workflow files and logs contain only the name, never the credentials.

The JSON's `type` key selects the connector, and the remaining keys are up to
the connector. Every ODBC connector also accepts an optional
`extra_parameters` object, whose entries are appended to the connection string
as `key=value;`.

## A. ODBC database connector

The registry lives in `src/common_core/connectors/`. All database tools open
connections through `common_core.connectors.build_connection_string`. Once you
register a new `type`, these tools work with it unchanged:

- `retrieve_database_data`
- `store_database_data`
- `transform_database_raw_sql`

The built-in Postgres connector, `connectors/postgres.py`, is the reference.

### 1. Install the ODBC driver

pyodbc needs unixODBC (`apt-get install unixodbc`) plus the database's own
driver. Note the driver's name exactly as it appears in `odbcinst -q -d`.
That name goes in `DRIVER={...}`.

Add the install command to `.devcontainer/setup.sh`. If CI should test the
connector, also add it to `.github/workflows/ci.yaml`.

### 2. Register a connection-string builder

Create `src/common_core/connectors/<name>.py`. The example below is for MySQL:

```python
"""MySQL connector, using MySQL Connector/ODBC.

Connection JSON:
    {"type": "mysql", "host": "...", "port": 3306, "database": "...",
     "user": "...", "password": "..."}
"""

from common_core.connectors.registry import register_odbc_connector


@register_odbc_connector(
    "mysql",
    required_fields=("host", "port", "database", "user", "password"),
    description="MySQL via MySQL Connector/ODBC.",
)
def mysql_connection_string(conn: dict) -> str:
    """Build a MySQL Connector/ODBC connection string."""
    return (
        "DRIVER={MySQL ODBC 8.0 Unicode Driver};"
        f"SERVER={conn['host']};"
        f"PORT={conn['port']};"
        f"DATABASE={conn['database']};"
        f"UID={conn['user']};"
        f"PWD={conn['password']};"
        # The tools' query builder quotes identifiers with "double quotes".
        "INITSTMT=SET SESSION sql_mode='ANSI_QUOTES';"
    )
```

Then import the module in `src/common_core/connectors/__init__.py`, next to
`postgres`, so it registers when the package loads:

```python
from common_core.connectors import mysql, postgres  # noqa: F401
```

How the registry handles the builder:

- `required_fields` is checked before your builder runs, so a missing key
  raises a clear `ValueError` that names the missing fields instead of a
  `KeyError`.
- Return a string of `KEY=value;` pairs. A trailing `;` is added if you leave
  it off.
- `extra_parameters` is appended for you, so don't handle it in the builder.
- To change the driver for a built-in type (for example, a differently named
  Postgres driver), register again with `replace=True`.
- Don't log the connection string, because it contains the password.

You can also register a connector from your own code without changing this
repository. Call `register_odbc_connector` anywhere before the tools run.

### 3. Check SQL dialect compatibility

The registry only opens the connection. The SQL itself comes from the tools:

| Tool / feature | SQL it emits | Works on |
|---|---|---|
| `database_sql_query`, `transform_database_raw_sql` | Your SQL, unchanged | Any database |
| `retrieve_database_data` built from table, columns, filters and limit | `SELECT "col" … WHERE … ORDER BY … LIMIT n` | Postgres, SQLite, DuckDB, Snowflake, MySQL with `ANSI_QUOTES`. **Not** SQL Server or Oracle (no `LIMIT`) |
| `store_database_data` | `INSERT INTO "table" ("col", …) VALUES (…)`. Lists become `'[a,b]'` (pgvector format) | Most databases. Check list and vector columns |
| `calculate_deep_feature_synthesis`, `find_relevant_data_objects` | Postgres-specific (catalog queries, pgvector) | Postgres only. The DFS tool rejects other types via `POSTGRES_CONNECTION_TYPES` |

For a database without `LIMIT`, have users pass `database_sql_query`, or add a
dialect hook to the query builder in `tools/database_integrations.py`.

### 4. Test it

Add `tests/common_core/connectors/test_<name>.py`. Use
`tests/common_core/connectors/test_registry.py` as a template. At minimum:

- **Connection string.** Assert the exact string `build_connection_string`
  returns for a sample connection JSON. This needs no driver and no database.
- **Missing fields.** Assert that each required field is enforced.
- **Live round trip (optional).** Mark it `@pytest.mark.integration`, and
  `pytest.skip(...)` when the database or its env vars aren't available. See
  `set_postgres_secrets` in `tests/common_core/tools/conftest.py` for the
  pattern. `make test` must pass on a machine without your database.

### 5. Document it

Add the connector's `type`, its JSON fields and its driver install command to
the module docstring. Also add one line to the connector list in `README.md`.

## B. HTTP API connection (no code)

`make_http_request` calls any REST endpoint and returns the responses as a
DataFrame, one request per input row if you give it an input. Its connection
JSON selects the auth method:

```json
{"base_url": "https://api.example.com", "auth_type": "bearer", "token": "..."}
```

| `auth_type` | Fields |
|---|---|
| `bearer` | `token` |
| `apikey` | `api_key`; optional `key_name` (default `X-API-Key`) and `key_location` (`header`, the default, or `query`) |
| `basic` | `username`, `password` |
| `oauth` | `grant_type`, `token_url` or `login_url`, `client_id`, `client_secret`, and `username`/`password` for the password grant. Tokens are cached on disk (`utils/oauth_utils.py`) |
| `none` | none |

Parse the responses with downstream tools. For example, `transform_apply_formula`
with `json.loads` can unpack response bodies, and `transform_explode_dataframe`
can turn arrays into rows. See the tool's docstring in
`tools/make_http_request.py` for every parameter.

If the API needs more than this (cursor pagination, async export jobs, an
official SDK), move to pattern C.

## C. API client + tool

This pattern has two layers. Keep them separate.

1. **Client** (`src/common_core/clients/<service>_client.py`): plain functions
   that talk to the service and return Python data. The client knows nothing
   about workflows or DataFrames.
2. **Tool** (`src/common_core/tools/retrieve_<service>_*.py`): a thin
   `@define_tool` wrapper. It loads the connection secret, calls the client and
   returns a `ServiceMessage`.

The existing clients are worked examples:

- `clients/salesforce_client.py`: an SDK wrapper (`simple-salesforce`) with
  OAuth and pagination.
- `clients/marketo_client.py`: plain `requests`, bulk export jobs and polling.

### 1. Write the client

Conventions in the existing clients:

- **Auth.** A `build_<service>_oauth_config(...)` function returns an
  `OAuthConfig`. Then `make_session(oauth)` calls `get_oauth_token`, which
  caches tokens on disk by credential hash, so repeated calls don't log in
  again.
- **Functions, not classes.** Each operation is a module-level function taking
  the session or config first, for example
  `query(oauth, soql) -> list[dict]`.
- **Pagination.** Follow the service's pagination inside the client, so
  callers get complete results.
- **Errors.** Raise clear exceptions on service errors. Don't return error
  payloads.
- **Retries.** Use `tenacity` for retries and backoff on rate limits, as
  `oauth_utils.py` does.
- **Documentation.** The module docstring states the API-call cost of each
  operation (see the top of `salesforce_client.py`).

New dependencies go in `pyproject.toml` (then `pdm lock --update-reuse`). Use a
permissively licensed package (MIT, BSD or Apache-2.0).

### 2. Wrap it in a tool

Copy the structure of `tools/transform_pass_through.py`, the annotated template
tool. The example below is illustrative: no Salesforce tool ships today, only
the client.


```python
import json
from logging import Logger

import pandas as pd

from common_core.clients import salesforce_client
from common_core.data_classes.base_classes import ServiceConfig, ServiceData, ServiceMessage
from common_core.tools.tool_decorator import define_tool
from common_core.tools.tool_utilities import secret_fetcher_base64decode
from common_core.utils.logger_utils import get_logger


@define_tool(
    required_parameters=["salesforce_connection_name", "soql_query"],
    category="retrieve",
    display_name="Salesforce Query",
    parameter_types={"salesforce_connection_name": "str", "soql_query": "str"},
)
def retrieve_salesforce_query(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("retrieve_salesforce_query"),
) -> ServiceMessage:
    r"""
    Run a SOQL query against Salesforce.

    ## Function Description
    ...
    ### Required Parameters:
    - salesforce_connection_name: Name of the connection secret ...
    - soql_query: ...
    ### Returns:
        ServiceMessage with `output`: one row per record.
    ## Node Usage Example:
    ...
    """
    conn = json.loads(
        secret_fetcher_base64decode(config.parameters["salesforce_connection_name"])
    )
    oauth = salesforce_client.build_salesforce_oauth_config(**conn)
    records = salesforce_client.query(oauth, config.parameters["soql_query"])
    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=pd.DataFrame(records))},
        metadata=msg.metadata,
    )
```

Tool rules:

- **Signature.** Keep it exactly `(msg, config, logger) -> ServiceMessage`.
  Put user settings in `config.parameters`, and list them in `@define_tool` so
  they are validated and appear in the tool palette.
- **Naming.** Start the name with a verb prefix that matches the category:
  `retrieve_`, `store_`, `transform_` or `calculate_`.
- **Output.** Return DataFrames under `output`, plus any named side outputs.
  Keep `msg.metadata`.
- **Docstring.** Follow the structure the other tools use. The docstring is
  the tool's user documentation and feeds `retrieve_eai_tool_docstrings` and
  the LLM workflow-builder prompt.
- **Registration.** Import the module in `src/common_core/tools/__init__.py`
  so `@define_tool` registers it.

### 3. Test it

- **Client unit tests.** Mock HTTP with `unittest.mock`,
  and cover pagination, errors and auth. See
  `tests/common_core/clients/test_salesforce_client.py`.
- **Tool unit tests.** Patch the client function and assert the output
  DataFrame. Set the connection secret with `monkeypatch.setenv(name,
  base64(json))`.
- **Live tests (optional).** Mark them `@pytest.mark.integration`, read
  credentials from env vars, and `pytest.skip` when those are unset. See
  `tests/common_core/clients/test_salesforce_client_integration.py`.
- **Fixtures.** Use synthetic data and `example.com` domains. Never commit
  real records or credentials (see `tests/data/README.md`).

## Checklist

- [ ] Picked the simplest pattern that works (A, B or C).
- [ ] Credentials arrive only through a named connection secret. Nothing is
      logged that contains them.
- [ ] The connection JSON fields are documented in the module docstring.
- [ ] Driver or package added to `.devcontainer/setup.sh` / `pyproject.toml`.
      The license is permissive.
- [ ] Unit tests pass with no network and no database (`make test`). Live
      tests are marked `integration` and skip cleanly.
- [ ] `make lint` passes.
- [ ] README connector list updated.
