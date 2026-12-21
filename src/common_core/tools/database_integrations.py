"""Database (ODBC) integrations for the common core."""

# standard libraries
import decimal
from logging import Logger
from typing import Any, Optional, Union
import json
from contextlib import contextmanager
import hashlib
import pickle

# third-party libraries
import diskcache
import pandas as pd
import pyodbc
import requests

# local libraries
from common_core.connectors import build_connection_string
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger
from common_core.tools.tool_utilities import (
    secret_fetcher_base64decode,
    str_to_bool,
    validate_single_statement_sql,
)
from common_core.global_config.settings import Settings, get_settings
from common_core.tools.db_cache_utils import (
    CacheError,
    get_db_cache,
    should_cache_connection,
    check_cache_capacity,
)
from pydantic import BaseModel

# Instructions for Copilot:
# This module will be used to integrate with Argo Workflows.
# It will use the argo rest api service.
#
# Each tool will conform to the following signature:
#    def define_tool(
#        required_input_sources: Optional[list[str]] = None,
#        required_parameters: Optional[list[str]] = None,
#        optional_input_sources: Optional[list[str]] = None,
#        optional_parameters: Optional[list[str]] = None,
#    ):
#    def transform_pass_through(
#        msg: ServiceMessage, config: ServiceConfig = ServiceConfig(),
#        logger: Logger = get_logger("transform_pass_through"),
#    ) -> ServiceMessage:
#        ...
#        return msg

# The define_tool decorator will be used to check the configuration of the tool.
# Each tool is atomized and will be used in a pipeline.

# Example Docstring
# List all workflows in a specified namespace within an Argo server.

# ## Function Description
# This function retrieves a list of workflows from an Argo server using the Argo API.
# It takes the namespace and optionally the Argo server URL from the `config.parameters` dictionary.
# The function then extracts relevant information about each workflow, including its name, labels, phase,
# start and finish times, and associated nodes,and stores it in two DataFrames: one for workflows and one for nodes.

# ### Optional Input Source:
# - input: DataFrame containing the `workflowName` column. If provided, the function will filter the results to only
#   include the workflows in the input DataFrame.

# ### Required Parameters:
# - None

# ### Optional Parameters:
# - None

# ### Returns:
#     ServiceMessage: A new message containing two DataFrames:
#         - workflows: DataFrame containing information about workflows.
#         - nodes: DataFrame containing information about workflow nodes.


# ## Node Usage Example:
# ### Node Configuration:
# ```json
#     [
#         {
#           "name": "list-argo-workflows",
#           "templateRef": {
#             "name": "eai-tools",
#             "template": "eai-tools"
#           },
#           "arguments": {
#             "parameters": [
#               {
#                 "name": "config",
#                 "value": "{}"
#               },
#               {
#                 "name": "metadata",
#                 "value": "{{workflow.parameters.metadata}}"
#               },
#               {
#                 "name": "node_type",
#                 "value": "retrieve_argo_workflows"
#               }
#             ]
#           }
#         }
#       ]
# ```
# ### Results:
# #### workflows
# | name | labels | phase | startedAt | finishedAt |
# |------|--------|-------|-----------|------------|
# | wf1  | {...}  | Succeeded | 2022-01-01T00:00:00Z | 2022-01-01T00:01:00Z |
# | wf2  | {...}  | Running   | 2022-01-01T00:00:00Z | None |
# | ...  | ...    | ...       | ...       | ... |

# #### nodes
# | workflowName | name | nodeId | phase | templateSource | templateName | startedAt | finishedAt | artifacts |
# |--------------|------|--------|-------|----------------|-------------|-----------|------------|-----------|
# | wf1 | node1 | 1 | Succeeded | local | my-template | 2022-01-01T00:00:00Z | 2022-01-01T00:01:00Z | [art1, art2] |
# | wf1 | node2 | 2 | Running | local | my-template | 2022-01-01T00:00:00Z | None | [art3] |
# | ... | ... | ... | ... | ... | ... | ...  | ... | ... |


def _get_connection_refresh_interval(
    db_conn_json: dict,
    logger: Logger = get_logger("_get_connection_refresh_interval"),
) -> int:
    """Resolve the effective connection refresh interval.

    Resolution order:
    1. connection JSON execution_parameters.db_connection_refresh_interval (highest priority)
    2. Global setting DB_CONNECTION_REFRESH_INTERVAL (fallback)
    3. 0 (disabled)

    Args:
        db_conn_json: The database connection JSON dict.
        logger: Logger instance.

    Returns:
        The effective refresh interval (0 = disabled, >0 = refresh every N queries).
    """
    settings: Settings = get_settings()
    global_interval = settings.db_connection_refresh_interval

    execution_params = db_conn_json.get("execution_parameters")
    per_conn_interval = None

    if execution_params is not None:
        if isinstance(execution_params, dict):
            per_conn_interval = execution_params.get(
                "db_connection_refresh_interval", None
            )
        else:
            logger.warning(
                "Ignoring 'execution_parameters' because it is not a dict: "
                f"type={type(execution_params).__name__}"
            )

    if per_conn_interval is not None:
        try:
            interval = int(per_conn_interval)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid 'db_connection_refresh_interval' in execution_parameters: "
                f"expected a non-negative integer, got {per_conn_interval!r}"
            ) from exc

        if interval < 0:
            raise ValueError(
                "Invalid 'db_connection_refresh_interval' in execution_parameters: "
                f"expected a non-negative integer, got {interval}"
            )

        logger.debug(f"Using per-connection db_connection_refresh_interval: {interval}")
        return interval

    if global_interval > 0:
        logger.debug(f"Using global db_connection_refresh_interval: {global_interval}")
    return global_interval


def _fetch_connection(
    odbc_conn_json: dict, logger: Logger = get_logger("_fetch_connection")
) -> pyodbc.Connection:
    """Open a pyodbc connection for a connection JSON.

    The connection string comes from the connector registered for
    ``odbc_conn_json["type"]`` (see ``common_core.connectors``).
    """
    conn_type = str(odbc_conn_json.get("type") or "").lower()
    logger.debug(f"Fetching connection to ODBC source: {conn_type}")
    # The connector registry (common_core.connectors) maps "type" to a
    # connection-string builder; see docs/adding-a-data-connector.md.
    connection_string = build_connection_string(odbc_conn_json)

    try:
        logger.debug(
            f"Connecting to ODBC source of type {conn_type} with pyodbc connection string of "
            f"length {len(connection_string)}"
        )
        connection = pyodbc.connect(connection_string)
    except pyodbc.Error as e:
        logger.critical(f"Error fetching connection: {e}")
        raise ValueError(f"Error fetching connection: {e}")
    logger.debug(
        f"Connection to ODBC source of type {conn_type} established successfully via pyodbc."
    )
    return connection


@contextmanager
def database_connection_manager(db_con_json: dict, logger: Logger):
    """Context manager for fetching and closing a database connection."""
    connection: Optional[pyodbc.Connection] = None
    try:
        logger.debug("Fetching connection via manager to the database.")
        connection = _fetch_connection(db_con_json, logger)
        yield connection
    finally:
        if connection:
            try:
                logger.debug("Closing database connection via manager.")
                connection.close()
            except Exception as e:
                logger.warning(f"Error closing database connection: {e}")


def _database_column_names_clause(
    database_column_names_list: Union[list[str], None],
) -> str:
    """Build the column names clause."""
    if database_column_names_list:
        database_column_names_list = [f'"{col}"' for col in database_column_names_list]
    else:
        database_column_names_list = ["*"]
    return ", ".join(database_column_names_list) if database_column_names_list else "*"


def _database_filter_clause(filter_params: Union[list[dict], None]) -> str:
    """Build the filter clause."""
    if not filter_params:
        return ""

    for filter in filter_params:
        if filter["filter_operator"] == "IN":
            filter["filter_column_value"] = f"({filter['filter_column_value']})"
            filter["filter_condition_str"] = ""
        elif filter["filter_operator"] in ["LIKE", "ILIKE"]:
            filter["filter_column_value"] = f"'%{filter['filter_column_value']}%'"
            filter["filter_condition_str"] = ""
        else:
            filter["filter_condition_str"] = ""

    return "WHERE " + " AND ".join(
        [
            # Added Double quotes around column names to handle special characters
            f'"{filter["filter_column_name"]}" {filter["filter_operator"]} {filter["filter_condition_str"]} {filter["filter_column_value"]}'  # noqa: E501
            for filter in filter_params
        ]
    )


def _database_limit_clause(limit: Optional[int]) -> str:
    """Build the limit clause."""
    return f"LIMIT {limit}" if limit else ""


def _insert_dataframe_pyodbc(
    connection: pyodbc.Connection,
    df: pd.DataFrame,
    table_name: str,
    include_index: bool,
    ignore_errors: bool,
    logger: Logger,
) -> None:
    """Insert DataFrame data using pyodbc."""
    cursor = connection.cursor()

    # Prepare the data
    if include_index:
        df = df.reset_index()

    # Get column names
    columns_corrected = [f'"{col}"' for col in df.columns.tolist()]
    columns_str = ", ".join(columns_corrected)

    # Correct the table name for special characters
    table_name_corrected = _database_table_names(table_name)

    insert_sql = f"INSERT INTO {table_name_corrected} ({columns_str}) VALUES "

    # Insert data row by row
    success_count = 0
    error_count = 0

    for _, row in df.iterrows():
        values: list = []  # Can contain any type
        for val in row:
            if isinstance(val, list):
                # Convert list to PostgreSQL array/vector format
                # TODO: Handle other special cases like tuples, sets, etc.
                # Escape single quotes in string values if strings
                val = [
                    str(v).replace("'", "''") if isinstance(v, str) else v for v in val
                ]
                values.append(f"'[{','.join(map(str, val))}]'")
            elif pd.isna(val):
                values.append("NULL")
            elif val is None:
                values.append("NULL")
            elif isinstance(val, (int, float)):
                values.append(str(val))
            else:
                values.append(f"'{str(val).replace("'", "''")}'")
        try:
            # TODO: convert back to parameterized query to avoid SQL injection
            sql = f"{insert_sql} ({', '.join(values)})"
            cursor.execute(sql)
            success_count += 1
        except Exception as e:
            error_count += 1
            if not ignore_errors:
                cursor.close()
                raise e
            logger.warning(f"Error inserting row: {e}")

    connection.commit()
    cursor.close()

    if error_count > 0:
        logger.warning(f"Inserted {success_count} rows, {error_count} errors occurred")


def _database_sort_clause(database_sort_params: Optional[list[dict]]) -> str:
    """Build the sort clause."""
    if not database_sort_params:
        return ""
    return "ORDER BY " + ", ".join(
        [
            f'"{sort["sort_column_name"]}" {sort["sort_order"]}'
            for sort in database_sort_params
        ]
    )


def _database_table_names(table_name: Optional[str]) -> Optional[str]:
    """Build the table name clause."""
    # If the table name is None or empty, return an empty string
    if not table_name:
        return table_name

    # Check if the table name already is quoted
    if table_name.startswith('"') and table_name.endswith('"'):
        # Do nothing, the table name is already quoted
        return table_name

    # Check for "." in the table name to determine if it includes a schema
    corrected_table_name = ""
    if "." in table_name:
        table_structure = table_name.split(".")
        for part in table_structure:
            # Add double quotes around each part to handle special characters
            corrected_table_name += f'"{part}"' + "."
    else:
        # If no schema is provided, just add double quotes around the table name
        corrected_table_name = f'"{table_name}"'

    return corrected_table_name.rstrip(".")


@define_tool(
    required_input_sources=[],
    required_parameters=["database_connection_name"],
    optional_input_sources=["input"],
    optional_parameters=[
        "database_table_name",
        "database_column_names_list",
        "database_sort_list",
        "database_filter_list",
        "database_record_limit_int",
        "database_sql_query",
        "dataframe_sql_query_column_name",
        "database_record_id_column_name",
        "database_ignore_errors_bool",
        "database_query_timeout_s",
        "database_join_keys_list",
    ],
    category="retrieve",
    display_name="Database Data",
    parameter_types={
        "database_connection_name": "str",
        "database_table_name": "str",
        "database_column_names_list": "list",
        "database_sort_list": "list",
        "database_filter_list": "list",
        "database_record_limit_int": "int",
        "database_sql_query": "str",
        "dataframe_sql_query_column_name": "str",
        "database_record_id_column_name": "str",
        "database_ignore_errors_bool": "bool",
        "database_query_timeout_s": "int",
        "database_join_keys_list": "list",
    },
)
def retrieve_database_data(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("retrieve_postgres_simple"),
) -> ServiceMessage:
    r"""
    Retrieve data from a database using a SQL query.

    ## Function Description
    This function retrieves data from a database using the connection details specified in the
    'database_connection_name' parameter. It constructs and executes a SQL query based on the provided parameters,
    and returns the results as a pandas DataFrame.
    The function can use a specific sql query or construct one using the table name, columns, filters, sorts and limits.
    The SQL query can also be read from a DataFrame column.

    ### Optional Input Sources:
    - input: DataFrame containing a column with the SQL query (required when using dataframe_sql_query_column_name)

    ### Required Parameters:
    - database_connection_name: String representing the name of the database connection to use. This should be
      a reference to a database connection stored in a secure vault.

    ### Optional Parameters:
    - database_table_name: String representing the name of the table to query.
        - If database_sql_query is provided this will be ignored.
    - database_column_names_list: List of strings representing the names of the columns to retrieve. If database_sql_query is provided this will be ignored.
    - database_sort_list: List of dictionaries representing the sorting criteria. If database_sql_query is provided this will be ignored.
        - Each dictionary should have a 'sort_column_name' key (string, the name of the column to sort by) and a 'sort_order' key (string).
        - Valid direction values are: 'ASC' (Ascending) or 'DESC' (Descending).
    - database_filter_list: List of dictionaries representing filter conditions. If database_sql_query is provided this will be ignored.
        - Each dictionary should have a 'filter_column_name' key (string, the name of the column to filter), a 'filter_operator' key (string) and a 'filter_column_value' key (the value to compare to)
        - Valid operator values are: '=', '<>', '>', '>=', '<', '<=', 'LIKE', 'ILIKE', 'IN'
    - database_record_limit_int: Integer representing the maximum number of records to retrieve. If database_sql_query is provided this will be ignored.
    - database_sql_query: String representing a custom SQL query to execute. If provided, all other optional parameters are ignored.
    - dataframe_sql_query_column_name: Name of the column containing the SQL query to execute. When provided, the tool will
      execute the SQL query found in this column. Supports multiple rows - each row's query will be executed and results
      combined. By default results are combined by UNION (row-wise concat) and all queries must return the same schema
      (columns); if the schema for a particular query doesn't match the schema from the first query, it will error.
      If both database_sql_query and this parameter are provided, a warning is raised and the query from the column is used.
    - database_join_keys_list: List of key column names that switches the multi-row combine strategy from UNION to
      OUTER JOIN. When provided (alongside dataframe_sql_query_column_name), each row's query is expected to return the
      SAME key columns but DIFFERENT non-key columns, and the per-query results are outer-joined on the keys into one
      wide DataFrame. This is the mechanism for reconstructing a wide table pulled in column batches (each batch a
      SELECT of the keys plus a disjoint subset of columns). Requirements enforced: every query result must contain all
      key columns; non-key columns must be disjoint across queries (a column appearing in two queries is an error, to
      avoid silent merge suffixes). No 'record_id' column is added in join mode. Ignored on the single-query path.
    - database_record_id_column_name: Name of the column to use as the record identifier when executing multiple queries.
      When provided, a 'record_id' column is added to the output DataFrame to track which query produced each row.
      If the specified column doesn't exist, the row index is used instead.
    - database_ignore_errors_bool: Boolean indicating whether to ignore errors during query execution. Default is False.
      *Note:* If set to True, query errors will be logged as warnings and an empty DataFrame will be returned in 'output', with error details available in the 'sql_status' output.
    - database_query_timeout_s: Integer number of seconds after which the query is cancelled by the driver
      (pyodbc ``connection.timeout`` / SQL_ATTR_QUERY_TIMEOUT). Default is None, which leaves the timeout unset
      (wait indefinitely) — this preserves backward-compatible behaviour for all existing callers. Applies to
      the single-query execution path (a ``database_sql_query``, or SQL built from the table/column/filter
      params); it is *not* wired into the multi-row ``dataframe_sql_query_column_name`` path. A timed-out query
      raises a driver error like any other execution failure.

    ### Returns:
        ServiceMessage: A new message containing:
            - output: DataFrame containing the retrieved data (empty DataFrame if query fails and ignore_errors is True).
              When using dataframe_sql_query_column_name with database_record_id_column_name, a 'record_id' column is included.
            - sql_status: (only when database_ignore_errors_bool=True) DataFrame with columns 'record_id', 'sql_query', 'status', and optionally 'error_message' showing execution status.

    **Note:** Table names and column names values are expected to be in double quotes if they contain special characters or spaces.

    ## Node Usage Examples:
    ### Example 1:
    #### Node Configuration:
    ```json
          [
              {
                "name": "retrieve_customers",
                "templateRef": {
                  "name": "eai-tools",
                  "template": "eai-tools"
                },
                "arguments": {
                  "parameters": [
                    {
                      "name": "config",
                      "value": "{\n\"parameters\": {\n\"database_connection_name\": \"my_database_connection\",\n\"database_table_name\": \"customers\",\n\"database_column_names_list\": [\"customer_id\", \"name\", \"email\"],\n\"database_sort_list\": [{\"sort_column_name\": \"customer_id\", \"sort_order\": \"ASC\"}],\n\"database_filter_list\": [{\"filter_column_name\": \"city\", \"filter_operator\": \"=\", \"filter_column_value\": \"New York\"}],\n\"database_record_limit_int\": 100\n}\n}\n"
                    },
                    {
                      "name": "metadata",
                      "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                      "name": "node_type",
                      "value": "retrieve_table"
                    }
                  ]
                }
              }
            ]
    ```
    #### Results:
    ##### output
    |customer_id|name|email|
    |---|---|---|
    |1|John Doe|john.doe@example.com|
    |2|Jane Smith|jane.smith@example.com|
    |...|...|...|

    ### Example 2:
    #### Node Configuration:
    ```json
          [
              {
                "name": "retrieve_customers_by_query",
                "templateRef": {
                  "name": "eai-tools",
                  "template": "eai-tools"
                },
                "arguments": {
                  "parameters": [
                    {
                      "name": "config",
                      "value": "{\n\"parameters\": {\n\"database_connection_name\": \"my_database_connection\",\n\"database_sql_query\": \"SELECT customer_id, name, email FROM customers WHERE city = 'New York' ORDER BY customer_id ASC LIMIT 100\"\n}\n}\n"
                    },
                    {
                      "name": "metadata",
                      "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                      "name": "node_type",
                      "value": "retrieve_table"
                    }
                  ]
                }
              }
            ]
    ```
    #### Results:
    ##### output
    |customer_id|name|email|
    |---|---|---|
    |1|John Doe|john.doe@example.com|
    |2|Jane Smith|jane.smith@example.com|
    |...|...|...|

    ### Example 3: Query from DataFrame Column
    #### Input Data:
    |query_text|
    |---|
    |SELECT customer_id, name, email FROM customers WHERE city = 'Los Angeles' ORDER BY customer_id ASC LIMIT 50|

    #### Node Configuration:
    ```json
          [
              {
                "name": "retrieve_customers_dynamic_query",
                "templateRef": {
                  "name": "eai-tools",
                  "template": "eai-tools"
                },
                "arguments": {
                  "parameters": [
                    {
                      "name": "config",
                      "value": "{\n\"input_sources\": {\"input\": \"query-input.output\"},\n\"parameters\": {\n\"database_connection_name\": \"my_database_connection\",\n\"dataframe_sql_query_column_name\": \"query_text\"\n}\n}\n"
                    },
                    {
                      "name": "metadata",
                      "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                      "name": "node_type",
                      "value": "retrieve_database_data"
                    }
                  ]
                }
              }
            ]
    ```
    #### Results:
    ##### output
    |customer_id|name|email|
    |---|---|---|
    |10|Alice Johnson|alice.johnson@example.com|
    |11|Bob Williams|bob.williams@example.com|
    |...|...|...|

    ##### sql_status
    |sql_query|status|
    |---|---|
    |SELECT customer_id, name, email FROM customers WHERE city = 'Los Angeles' ORDER BY customer_id ASC LIMIT 50|success|

    ### Example 4: Using ignore_errors parameter
    #### Node Configuration:
    ```json
          [
              {
                "name": "retrieve_with_error_handling",
                "templateRef": {
                  "name": "eai-tools",
                  "template": "eai-tools"
                },
                "arguments": {
                  "parameters": [
                    {
                      "name": "config",
                      "value": "{\n\"parameters\": {\n\"database_connection_name\": \"my_database_connection\",\n\"database_sql_query\": \"SELECT * FROM non_existent_table\",\n\"database_ignore_errors_bool\": true\n}\n}\n"
                    },
                    {
                      "name": "metadata",
                      "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                      "name": "node_type",
                      "value": "retrieve_database_data"
                    }
                  ]
                }
              }
            ]
    ```
    #### Results:
    ##### output
    (Empty DataFrame)

    ##### sql_status
    |sql_query|status|error_message|
    |---|---|---|
    |SELECT * FROM non_existent_table|error|...(error details)...|
    """  # noqa: E501
    # Fetch the parameters
    database_connection_name: str = config.parameters["database_connection_name"]
    logger.info(
        "db_tool_usage",
        extra={
            "audit_type": "db_tool_usage",
            "tool": "retrieve_database_data",
            "connection_name": database_connection_name,
        },
    )
    database_connection_json: dict = json.loads(
        secret_fetcher_base64decode(database_connection_name)
    )
    database_table_name: Optional[str] = config.parameters.get(
        "database_table_name", None
    )
    database_column_names_list: Optional[list[str]] = config.parameters.get(
        "database_column_names_list", None
    )
    database_sort_list: Optional[list[dict]] = config.parameters.get(
        "database_sort_list", None
    )
    database_filter_list: Optional[list[dict]] = config.parameters.get(
        "database_filter_list", None
    )
    database_record_limit: Optional[int] = config.parameters.get(
        "database_record_limit_int", None
    )
    database_sql_query: Optional[str] = config.parameters.get(
        "database_sql_query", None
    )
    # Validate static SQL query if provided
    if database_sql_query:
        validate_single_statement_sql(database_sql_query)

    dataframe_sql_query_column_name: Optional[str] = config.parameters.get(
        "dataframe_sql_query_column_name", None
    )
    database_record_id_column_name: Optional[str] = config.parameters.get(
        "database_record_id_column_name", None
    )
    database_join_keys_list: Optional[list[str]] = config.parameters.get(
        "database_join_keys_list", None
    )
    database_ignore_errors_bool: bool = str_to_bool(
        config.parameters.get("database_ignore_errors_bool"), False
    )
    database_query_timeout_s: Optional[int] = config.parameters.get(
        "database_query_timeout_s"
    )

    # Initialize status variables early for validation error handling
    output_df = pd.DataFrame()
    status = "success"
    error_message = ""
    sql_query: str = database_sql_query or ""

    # Handle multi-row query execution from dataframe column
    if dataframe_sql_query_column_name and "input" in config.input_sources:
        logger.debug(
            f"Looking for DataFrame SQL query column '{dataframe_sql_query_column_name}' in input."
        )
        input_df = msg.data[config.input_sources["input"]].dataframe
        if dataframe_sql_query_column_name not in input_df.columns:
            raise ValueError(
                f"Column '{dataframe_sql_query_column_name}' does not exist in the input DataFrame. "
                f"Available columns: {list(input_df.columns)}"
            )
        logger.debug(
            f"DataFrame SQL query column '{dataframe_sql_query_column_name}' found in input sources."
        )

        # Warn if both parameter and column are provided
        if database_sql_query:
            logger.warning(
                f"Both 'database_sql_query' parameter and "
                f"'{dataframe_sql_query_column_name}' column are provided. "
                "Using the queries from the column and ignoring the parameter."
            )

        # Handle empty dataframe
        if len(input_df) == 0:
            logger.debug("Input DataFrame is empty, returning empty results.")
            if database_ignore_errors_bool:
                return ServiceMessage(
                    data={
                        "output": ServiceData(
                            uri="about:blank", dataframe=pd.DataFrame()
                        ),
                        "sql_status": ServiceData(
                            uri="about:blank", dataframe=pd.DataFrame()
                        ),
                    },
                    metadata=msg.metadata,
                )
            return ServiceMessage(
                data={
                    "output": ServiceData(uri="about:blank", dataframe=pd.DataFrame()),
                },
                metadata=msg.metadata,
            )

        # Execute queries using multi-row helper
        # Only add record_id to output if explicit record_id_column is provided
        # This maintains backward compatibility for existing consumers
        add_record_id = database_record_id_column_name is not None

        refresh_interval = _get_connection_refresh_interval(
            database_connection_json, logger
        )

        with database_connection_manager(
            database_connection_json, logger
        ) as connection:
            output_df, status_df = _execute_multi_row_select_queries(
                connection=connection,
                input_df=input_df,
                sql_query_column=dataframe_sql_query_column_name,
                ignore_errors=database_ignore_errors_bool,
                database_connection_name=database_connection_name,
                record_id_column=database_record_id_column_name,
                add_record_id_to_output=add_record_id,
                db_conn_json=database_connection_json,
                refresh_interval=refresh_interval,
                join_keys=database_join_keys_list,
                logger=logger,
            )

        # Return results based on ignore_errors flag
        if database_ignore_errors_bool:
            return ServiceMessage(
                data={
                    "output": ServiceData(uri="about:blank", dataframe=output_df),
                    "sql_status": ServiceData(uri="about:blank", dataframe=status_df),
                },
                metadata=msg.metadata,
            )
        return ServiceMessage(
            data={
                "output": ServiceData(uri="about:blank", dataframe=output_df),
            },
            metadata=msg.metadata,
        )

    # Only proceed with SQL building and execution if no validation error occurred
    if status != "error":
        # Build the SQL query
        database_column_names_clause = _database_column_names_clause(
            database_column_names_list
        )

        database_table_name_clause = _database_table_names(database_table_name)
        limit_clause = _database_limit_clause(database_record_limit)
        filter_clause = _database_filter_clause(database_filter_list)
        sort_clause = _database_sort_clause(database_sort_list)

        # TODO: Make generic - This presently is only for some databases (Postgres, SQLite, mySQL)
        sql_query = (
            (
                f"SELECT {database_column_names_clause} FROM "
                f"{database_table_name_clause} {filter_clause} {sort_clause} {limit_clause}"
            )
            if not database_sql_query
            else database_sql_query
        )

        settings: Settings = get_settings()
        cache: Union[None, diskcache.Cache, diskcache.FanoutCache] = None
        cache_key: Optional[str] = None
        use_cache: bool = settings.db_cache_enabled and should_cache_connection(
            database_connection_name, settings
        )

        # Try to get cached result if caching is enabled
        if use_cache:
            # Generate cache key from all relevant parameters
            key_data = {"params": sorted(config.parameters.items()), "sql": sql_query}
            # Use pickle + SHA256 for stable hashing
            key_bytes = pickle.dumps(key_data, protocol=pickle.HIGHEST_PROTOCOL)
            cache_key = f"db_query_{hashlib.sha256(key_bytes).hexdigest()}"

            # Check cache for existing result
            try:
                cache = get_db_cache(settings)
                cached_result = cache.get(cache_key, default=None)
                if cached_result is not None:
                    logger.info(f"Cache hit for SQL query {sql_query[:500]} ...")
                    # Handle both new dict format and old DataFrame format (backward compatibility)
                    if isinstance(cached_result, dict):
                        cached_df = cached_result.get("dataframe", pd.DataFrame())
                        cached_status = cached_result.get("status", "success")
                        cached_error_message = cached_result.get("error_message", "")
                    else:
                        # Old cache format: just DataFrame, assume success
                        cached_df = cached_result
                        cached_status = "success"
                        cached_error_message = ""

                    # Only include sql_status if ignore_errors is True
                    if database_ignore_errors_bool:
                        sql_status_data = {
                            "sql_query": sql_query,
                            "status": cached_status,
                        }
                        if cached_error_message:
                            sql_status_data["error_message"] = cached_error_message

                        sql_status_df = pd.DataFrame([sql_status_data])
                        return ServiceMessage(
                            data={
                                "output": ServiceData(
                                    uri="about:blank", dataframe=cached_df
                                ),
                                "sql_status": ServiceData(
                                    uri="about:blank", dataframe=sql_status_df
                                ),
                            },
                            metadata=msg.metadata,
                        )
                    else:
                        return ServiceMessage(
                            data={
                                "output": ServiceData(
                                    uri="about:blank", dataframe=cached_df
                                ),
                            },
                            metadata=msg.metadata,
                        )
                logger.debug(f"Cache miss for SQL query {sql_query[:500]} ...")
            except CacheError as e:
                logger.warning(f"Error creating or loading cache: {e}")
                # Continue without cache on error
            except Exception as e:
                logger.warning(f"Error retrieving from cache: {e}")
                # Continue without cache on error

        # Execute the database query
        try:
            with database_connection_manager(
                database_connection_json, logger
            ) as connection:
                # Optional per-query timeout. Default None => unset =>
                # pyodbc's default (wait indefinitely), preserving the
                # historical behaviour for every existing caller. When set,
                # pyodbc maps it to SQL_ATTR_QUERY_TIMEOUT so the driver
                # cancels a query that runs longer than this many seconds.
                if database_query_timeout_s is not None:
                    connection.timeout = int(database_query_timeout_s)
                # Use pyodbc connection to read SQL
                logger.info(f"Executing SQL query: {sql_query[:500]} ...")
                # Defense-in-depth for decimal.InvalidOperation from ODBC drivers:
                # localcontext converts malformed decimals to NaN instead of raising.
                # The generic except Exception below catches any other unexpected errors.
                with decimal.localcontext() as ctx:
                    ctx.traps[decimal.InvalidOperation] = False
                    try:
                        output_df = pd.read_sql(sql=sql_query, con=connection)
                    except (pyodbc.Error, pd.errors.DatabaseError):
                        raise  # Let outer handler deal with known DB errors
                    except Exception as e:
                        status = "error"
                        error_message = str(e)
                        logger.warning(
                            f"Unexpected error executing SQL query (ignored): {e}"
                        )
                        output_df = pd.DataFrame()
        except (pyodbc.Error, pd.errors.DatabaseError) as e:
            status = "error"
            error_message = str(e)
            if database_ignore_errors_bool:
                logger.warning(f"Error executing SQL query (ignored): {e}")
                output_df = pd.DataFrame()
            else:
                logger.error(f"Error executing SQL query: {e}")
                raise e

        # Store result in cache if caching is enabled
        if use_cache and cache_key and cache is not None:
            try:
                ttl_seconds = int(round(settings.db_cache_ttl_days * 24 * 60 * 60))
                # Store a copy to prevent mutations affecting the cache
                # Cache both the DataFrame and execution status
                cache_value = {
                    "dataframe": output_df.copy(),
                    "status": status,
                    "error_message": error_message,
                }
                cache.set(cache_key, cache_value, expire=ttl_seconds)
                logger.debug(
                    f"Cached result for {database_connection_name} query (TTL: {settings.db_cache_ttl_days} days)"
                )

                # Check cache capacity and log warnings if near or at limit
                if settings.db_should_check_cache_capacity:
                    check_cache_capacity(cache, settings, logger)

            except Exception as e:
                logger.warning(f"Error storing to cache: {e}")
                # Continue without caching on error

    # Only create sql_status DataFrame if ignore_errors is True
    if database_ignore_errors_bool:
        sql_status_data = {
            "sql_query": sql_query,
            "status": status,
        }
        if error_message:
            sql_status_data["error_message"] = error_message

        sql_status_df = pd.DataFrame([sql_status_data])

        return ServiceMessage(
            data={
                "output": ServiceData(uri="about:blank", dataframe=output_df),
                "sql_status": ServiceData(uri="about:blank", dataframe=sql_status_df),
            },
            metadata=msg.metadata,
        )
    else:
        return ServiceMessage(
            data={
                "output": ServiceData(uri="about:blank", dataframe=output_df),
            },
            metadata=msg.metadata,
        )


@define_tool(
    required_input_sources=["input"],
    required_parameters=["database_connection_name", "database_table_name"],
    optional_parameters=[
        "database_ignore_insert_errors_bool",
    ],
    category="export",
    display_name="Store Database Data",
    parameter_types={
        "database_connection_name": "str",
        "database_table_name": "str",
        "database_ignore_insert_errors_bool": "bool",
    },
)
def store_database_data(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("store_postgres_data"),
) -> ServiceMessage:
    r"""
    Store data in a database table using a pandas DataFrame.

    ## Function Description
    This function appends data to an existing database table using the connection details specified in the
    'database_connection_name' parameter. It writes the data from the DataFrame to the specified table.
    The table must already exist in the database.

    ### Required Parameters:
    - database_connection_name: String representing the name of the database connection to use. This should be
      a reference to a database connection stored in a secure vault.
    - database_table_name: String representing the name of the table to write the data to.

    ### Optional Parameters:
    - database_ignore_insert_errors_bool: Boolean indicating whether to ignore errors during insertion. Default is False.
      *Note:* If set to True, any rows that cause an error during insertion will be skipped.

    ### Returns:
        ServiceMessage: A new message containing the status of the operation.

    **Note:** Table names and column names values are expected to be in double quotes if they contain special characters or spaces.

    ## Node Usage Example:
    ### Example:
    #### Input:
    |customer_id|name|email|
    |---|---|---|
    |3|Alice|alice@example.com|
    |4|Bob|bob@example.com|

    #### Node Configuration:
    ```json
          [
              {
                "name": "store_customers",
                "templateRef": {
                  "name": "eai-tools",
                  "template": "eai-tools"
                },
                "arguments": {
                  "parameters": [
                    {
                      "name": "config",
                      "value": "{\n\"parameters\": {\n\"database_connection_name\": \"my_database_connection\",\n\"database_table_name\": \"customers\"\n}\n}\n"
                    },
                    {
                      "name": "metadata",
                      "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                      "name": "node_type",
                      "value": "store_data"
                    }
                  ]
                }
              }
            ]
    ```
    #### Results:
    ##### output
    |status_code|status_message|
    |---|---|
    |200|"2 Records of data written to table 'customers' successfully."|

    """  # noqa: E501
    # Fetch the parameters
    database_connection_name: str = config.parameters["database_connection_name"]
    logger.info(
        "db_tool_usage",
        extra={
            "audit_type": "db_tool_usage",
            "tool": "store_database_data",
            "connection_name": database_connection_name,
        },
    )
    database_connection_json: dict = json.loads(
        secret_fetcher_base64decode(database_connection_name)
    )
    database_table_name: str = config.parameters.get("database_table_name", "")

    database_ignore_insert_errors_bool: bool = str_to_bool(
        config.parameters.get("database_ignore_insert_errors_bool"), False
    )

    logger.debug(
        f"store_database_data for database_connection_name {database_connection_name}: "
        f"detected database table name {database_table_name}"
    )

    # Fetch the input data
    input_df = msg.data[config.input_sources["input"]].dataframe

    status: dict = {"status_code": 0, "status_message": ""}
    try:
        with database_connection_manager(
            database_connection_json, logger
        ) as connection:
            logger.debug(
                f"Storing data in database table '{database_table_name}' "
                f"using connection '{database_connection_name}'"
            )
            cursor = connection.cursor()

            # Just insert data to existing table
            _insert_dataframe_pyodbc(
                connection=connection,
                df=input_df,
                table_name=database_table_name,
                include_index=False,  # Never include index
                ignore_errors=database_ignore_insert_errors_bool,
                logger=logger,
            )

            cursor.close()

            status = {
                "status_code": 200,
                "status_message": (
                    f"{len(input_df)} Records of data written to "
                    f"connection '{database_connection_name}' "
                    f"table '{database_table_name}' successfully."
                ),
            }

            logger.info(status)
    except Exception as e:
        status = {
            "status_code": 500,
            "status_message": (
                f"Error writing data to connection '{database_connection_name}' "
                f"table '{database_table_name}': {e}"
            ),
        }
        logger.error(status)
        raise e

    return ServiceMessage(
        data={
            "output": ServiceData(uri="about:blank", dataframe=pd.DataFrame([status]))
        },
        metadata=msg.metadata,
    )


def _execute_static_sql_query(
    connection: pyodbc.Connection,
    sql_query: str,
    ignore_errors: bool,
    logger: Logger = get_logger("_execute_static_sql_query"),
) -> pd.DataFrame:
    """Execute a single static SQL query and return status.

    Args:
        connection: pyodbc connection
        sql_query: SQL query to execute
        ignore_errors: Whether to continue on errors
        logger: Logger instance

    Returns:
        DataFrame with single row containing status_code and status_message
    """
    status: dict = {"status_code": 0, "status_message": ""}

    # Validate query before execution
    try:
        validate_single_statement_sql(sql_query)
    except ValueError as e:
        status = {
            "status_code": 400,
            "status_message": f"Invalid SQL query: {str(e)}",
        }
        if ignore_errors:
            logger.warning(status)
            return pd.DataFrame([status])
        else:
            logger.error(status)
            raise e

    try:
        cursor = connection.cursor()
        cursor.execute(sql_query)
        connection.commit()
        cursor.close()
        status = {
            "status_code": 200,
            "status_message": "SQL query executed successfully.",
        }
        logger.info(status)
    except Exception as e:
        if ignore_errors:
            status = {
                "status_code": 500,
                "status_message": f"Error executing SQL query (ignored): {e}",
            }
            logger.warning(status)
        else:
            status = {
                "status_code": 500,
                "status_message": f"Error executing SQL query: {e}",
            }
            logger.critical(status)
            raise e

    return pd.DataFrame([status])


def _maybe_refresh_connection(
    current_connection: pyodbc.Connection,
    original_connection: pyodbc.Connection,
    query_count: int,
    refresh_interval: int,
    db_conn_json: Optional[dict],
    logger: Logger,
) -> pyodbc.Connection:
    """Close and reopen the connection if the refresh interval has been reached.

    Args:
        current_connection: The active connection.
        original_connection: The original connection (managed by caller's context manager).
        query_count: Number of queries executed so far.
        refresh_interval: Refresh every N queries (0 = disabled).
        db_conn_json: Connection JSON for creating new connections.
        logger: Logger instance.

    Returns:
        The current connection (unchanged) or a new connection if refreshed.
    """
    if (
        refresh_interval > 0
        and query_count > 0
        and query_count % refresh_interval == 0
        and db_conn_json is not None
    ):
        logger.info(
            f"Connection refresh: reopening after {query_count} queries "
            f"(interval={refresh_interval})"
        )
        try:
            current_connection.close()
        except Exception as e:
            logger.warning(f"Error closing connection during refresh: {e}")
        return _fetch_connection(db_conn_json, logger)
    return current_connection


def _close_refreshed_connection(
    current_connection: pyodbc.Connection,
    original_connection: pyodbc.Connection,
    logger: Logger,
) -> None:
    """Close the current connection if it was created by a refresh (differs from original)."""
    if current_connection is not original_connection:
        try:
            current_connection.close()
        except Exception as e:
            logger.warning(f"Error closing refreshed connection: {e}")


def _execute_dynamic_sql_queries(
    connection: pyodbc.Connection,
    input_df: pd.DataFrame,
    sql_query_column: str,
    ignore_errors: bool,
    record_id_column: str = "record_id",
    db_conn_json: Optional[dict] = None,
    refresh_interval: int = 0,
    logger: Logger = get_logger("_execute_dynamic_sql_queries"),
) -> pd.DataFrame:
    """Execute SQL queries from a DataFrame column.

    Args:
        connection: pyodbc connection
        input_df: DataFrame containing SQL queries
        sql_query_column: Name of column containing SQL queries
        ignore_errors: Whether to continue on errors
        record_id_column: Name of column to use as record identifier.
        db_conn_json: Database connection JSON dict, required for connection refresh.
            If None, connection refresh is disabled regardless of refresh_interval.
        refresh_interval: Number of queries after which to close and reopen the
            connection. 0 = disabled (default).
        logger: Logger instance

    Returns:
        DataFrame with multiple rows containing record_id, status_code, and status_message
    """
    results = []
    query_count = 0
    current_connection = connection

    try:
        for index, row in input_df.iterrows():
            current_connection = _maybe_refresh_connection(
                current_connection,
                connection,
                query_count,
                refresh_interval,
                db_conn_json,
                logger,
            )

            sql_query = row[sql_query_column]
            record_identifier = row.get(record_id_column, index)

            if pd.isna(sql_query) or sql_query == "":
                results.append(
                    {
                        "record_id": record_identifier,
                        "status_code": 400,
                        "status_message": "Empty or null SQL query",
                    }
                )
                continue

            # Validate query before execution
            try:
                validate_single_statement_sql(str(sql_query))
            except ValueError as e:
                results.append(
                    {
                        "record_id": record_identifier,
                        "status_code": 400,
                        "status_message": f"Invalid SQL query: {str(e)}",
                    }
                )
                if not ignore_errors:
                    raise e
                logger.warning(f"Row {record_identifier}: {str(e)}")
                continue

            try:
                cursor = current_connection.cursor()
                cursor.execute(str(sql_query))
                current_connection.commit()
                cursor.close()
                results.append(
                    {
                        "record_id": record_identifier,
                        "status_code": 200,
                        "status_message": "SQL query executed successfully",
                    }
                )
                logger.info(f"Row {record_identifier}: SQL query executed successfully")
            except Exception as e:
                if ignore_errors:
                    results.append(
                        {
                            "record_id": record_identifier,
                            "status_code": 500,
                            "status_message": f"Error executing SQL query (ignored): {e}",
                        }
                    )
                    logger.warning(
                        f"Row {record_identifier}: Error executing SQL query (ignored): {e}"
                    )
                else:
                    results.append(
                        {
                            "record_id": record_identifier,
                            "status_code": 500,
                            "status_message": f"Error executing SQL query: {e}",
                        }
                    )
                    logger.error(
                        f"Row {record_identifier}: Error executing SQL query: {e}"
                    )
                    raise e

            query_count += 1
    finally:
        _close_refreshed_connection(current_connection, connection, logger)

    return pd.DataFrame(results) if results else pd.DataFrame()


def _execute_single_select_query(
    connection: pyodbc.Connection,
    sql_query: str,
    record_id: Any,
    database_connection_name: str,
    logger: Logger = get_logger("_execute_single_select_query"),
) -> tuple[Optional[pd.DataFrame], dict]:
    """Execute a single SELECT query and return results with status.

    Args:
        connection: pyodbc connection
        sql_query: SQL SELECT query to execute
        record_id: Identifier for this query (for tracking)
        database_connection_name: Name of the database connection (for caching)
        logger: Logger instance

    Returns:
        Tuple of (result_df, status_dict):
        - result_df: DataFrame with query results (None if error or empty query)
        - status_dict: Dict with record_id, sql_query, status, and optional error_message
    """
    # Handle empty/null queries
    if pd.isna(sql_query) or sql_query == "":
        return None, {
            "record_id": record_id,
            "sql_query": "",
            "status": "error",
            "error_message": f"SQL query is empty or null for record_id '{record_id}'",
        }

    # Validate query before execution
    try:
        validate_single_statement_sql(str(sql_query))
    except ValueError as e:
        return None, {
            "record_id": record_id,
            "sql_query": str(sql_query),
            "status": "error",
            "error_message": str(e),
        }

    settings: Settings = get_settings()
    cache: Union[None, diskcache.Cache, diskcache.FanoutCache] = None
    cache_key: Optional[str] = None
    use_cache: bool = settings.db_cache_enabled and should_cache_connection(
        database_connection_name, settings
    )

    # Try to get cached result if caching is enabled
    if use_cache:
        key_data = {"connection": database_connection_name, "sql": str(sql_query)}
        key_bytes = pickle.dumps(key_data, protocol=pickle.HIGHEST_PROTOCOL)
        cache_key = f"db_query_{hashlib.sha256(key_bytes).hexdigest()}"

        try:
            cache = get_db_cache(settings)
            cached_result = cache.get(cache_key, default=None)
            if cached_result is not None:
                logger.info(f"Cache hit for SQL query {str(sql_query)[:500]} ...")
                if isinstance(cached_result, dict):
                    cached_df = cached_result.get("dataframe", pd.DataFrame())
                    cached_status = cached_result.get("status", "success")
                    cached_error_message = cached_result.get("error_message", "")
                else:
                    cached_df = cached_result
                    cached_status = "success"
                    cached_error_message = ""

                status_dict: dict[str, Any] = {
                    "record_id": record_id,
                    "sql_query": str(sql_query),
                    "status": cached_status,
                }
                if cached_error_message:
                    status_dict["error_message"] = cached_error_message
                return cached_df, status_dict
            else:
                logger.debug(f"Cache miss for SQL query {str(sql_query)[:500]} ...")
        except CacheError as e:
            logger.warning(f"Error creating or loading cache: {e}")
        except Exception as e:
            logger.warning(f"Error retrieving from cache: {e}")

    try:
        with decimal.localcontext() as ctx:
            ctx.traps[decimal.InvalidOperation] = False
            cursor = connection.cursor()
            try:
                cursor.execute(str(sql_query))
                columns = [desc[0] for desc in cursor.description]
                rows = cursor.fetchall()
                result_df = pd.DataFrame.from_records(rows, columns=columns)
            except Exception as e:
                logger.warning(
                    f"Cursor error for record '{record_id}': "
                    f"{type(e).__name__}: {e}"
                )
                raise
            finally:
                cursor.close()
        logger.debug(f"Record '{record_id}': Query returned {len(result_df)} rows")

        # Store result in cache if caching is enabled
        if use_cache and cache_key and cache is not None:
            try:
                ttl_seconds = int(round(settings.db_cache_ttl_days * 24 * 60 * 60))
                cache_value = {
                    "dataframe": result_df.copy(),
                    "status": "success",
                }
                cache.set(cache_key, cache_value, expire=ttl_seconds)
                logger.debug(
                    f"Cached result for {database_connection_name} query "
                    f"(TTL: {settings.db_cache_ttl_days} days)"
                )
                if settings.db_should_check_cache_capacity:
                    check_cache_capacity(cache, settings, logger)
            except Exception as e:
                logger.warning(f"Error storing to cache: {e}")

        return result_df, {
            "record_id": record_id,
            "sql_query": str(sql_query),
            "status": "success",
        }
    except (pyodbc.Error, pd.errors.DatabaseError) as e:
        return None, {
            "record_id": record_id,
            "sql_query": str(sql_query),
            "status": "error",
            "error_message": f"Error executing query: {e}",
        }
    except Exception as e:
        logger.warning(
            f"Unexpected error executing query for record '{record_id}': {e}"
        )
        return None, {
            "record_id": record_id,
            "sql_query": str(sql_query),
            "status": "error",
            "error_message": f"Unexpected error executing query: {e}",
        }


def _execute_multi_row_select_queries(
    connection: pyodbc.Connection,
    input_df: pd.DataFrame,
    sql_query_column: str,
    ignore_errors: bool,
    database_connection_name: str,
    record_id_column: Optional[str] = None,
    add_record_id_to_output: bool = True,
    db_conn_json: Optional[dict] = None,
    refresh_interval: int = 0,
    join_keys: Optional[list[str]] = None,
    logger: Logger = get_logger("_execute_multi_row_select_queries"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute SELECT queries from DataFrame rows and combine results.

    Args:
        connection: pyodbc connection
        input_df: DataFrame containing SQL queries
        sql_query_column: Name of column containing SQL SELECT queries
        ignore_errors: Whether to continue on errors
        database_connection_name: Name of the database connection (for caching)
        record_id_column: Name of column to use as record identifier.
            If None or not present in DataFrame, uses row index.
        add_record_id_to_output: Whether to add record_id column to output DataFrame.
            Set to False for single-row queries to maintain backward compatibility.
        db_conn_json: Database connection JSON dict, required for connection refresh.
            If None, connection refresh is disabled regardless of refresh_interval.
        refresh_interval: Number of queries after which to close and reopen the
            connection. 0 = disabled (default).
        join_keys: When provided, combine per-query results by OUTER JOIN on these key
            columns instead of by UNION (concat). Each query result must contain all
            join keys, and non-key columns must be disjoint across queries. No record_id
            column is added in join mode. When None (default), results are unioned and
            must share the same schema.
        logger: Logger instance

    Returns:
        Tuple of (combined_results_df, status_df):
        - combined_results_df: DataFrame with all query results combined — concatenated
          (UNION) by default, or outer-joined on join_keys when join_keys is provided.
          A 'record_id' column is added if add_record_id_to_output is True (union mode only).
        - status_df: DataFrame with record_id, sql_query, status, error_message
          for each query executed

    Raises:
        ValueError: If queries return incompatible schemas and ignore_errors=False,
                    or if a query fails and ignore_errors=False, or (in join mode) a
                    result is missing a join key or repeats a non-key column.
    """
    join_mode = bool(join_keys)
    result_dfs: list[pd.DataFrame] = []
    status_records: list[dict] = []
    expected_columns: Optional[list[str]] = None
    seen_non_key_columns: set[str] = set()

    # Determine once whether a valid record_id_column is available.
    # Join mode never adds a record_id (it would collide across batches).
    use_record_id_column = (
        not join_mode
        and bool(record_id_column)
        and record_id_column in input_df.columns
    )

    query_count = 0
    current_connection = connection

    try:
        for index, row in input_df.iterrows():
            current_connection = _maybe_refresh_connection(
                current_connection,
                connection,
                query_count,
                refresh_interval,
                db_conn_json,
                logger,
            )

            sql_query = row[sql_query_column]
            record_id = row[record_id_column] if use_record_id_column else index

            # Execute single query
            result_df, status = _execute_single_select_query(
                current_connection,
                sql_query,
                record_id,
                database_connection_name,
                logger,
            )
            query_count += 1

            # Handle errors (result_df is None when status is error)
            if status["status"] == "error" or result_df is None:
                status_records.append(status)
                if not ignore_errors:
                    raise ValueError(
                        status.get("error_message", "Query execution failed")
                    )
                logger.warning(status.get("error_message"))
                continue

            # Validate result compatibility for the chosen combine strategy.
            validation_error: Optional[str] = None
            if join_mode:
                # Join mode: every result must carry all join keys, and non-key
                # columns must be disjoint across queries (else pd.merge would emit
                # silent _x/_y suffixes rather than a clean wide row).
                missing_keys = [
                    k for k in join_keys or [] if k not in result_df.columns
                ]
                if missing_keys:
                    validation_error = (
                        f"Join mode: result for record_id '{record_id}' is missing "
                        f"join key(s) {missing_keys}. Got columns {list(result_df.columns)}."
                    )
                else:
                    non_key_columns = [
                        c for c in result_df.columns if c not in (join_keys or [])
                    ]
                    overlap = seen_non_key_columns.intersection(non_key_columns)
                    if overlap:
                        validation_error = (
                            f"Join mode: result for record_id '{record_id}' repeats "
                            f"non-key column(s) {sorted(overlap)} already produced by an "
                            "earlier query. Non-key columns must be disjoint across queries."
                        )
                    else:
                        seen_non_key_columns.update(non_key_columns)
            else:
                # Union mode: all results must share the same schema.
                if expected_columns is None:
                    expected_columns = list(result_df.columns)
                else:
                    current_columns = set(result_df.columns)
                    expected_set = set(expected_columns)
                    if current_columns != expected_set:
                        missing = expected_set - current_columns
                        extra = current_columns - expected_set
                        validation_error = (
                            f"Schema mismatch for record_id '{record_id}'. "
                            f"Expected columns {expected_columns}, got {list(result_df.columns)}. "
                            f"Missing: {missing}, Extra: {extra}"
                        )

            if validation_error is not None:
                status_records.append(
                    {
                        "record_id": record_id,
                        "sql_query": str(sql_query),
                        "status": "error",
                        "error_message": validation_error,
                    }
                )
                if not ignore_errors:
                    raise ValueError(validation_error)
                logger.warning(validation_error)
                continue

            # Success - append status and result
            status_records.append(status)
            if add_record_id_to_output and not join_mode:
                result_df.insert(0, "record_id", record_id)
            result_dfs.append(result_df)
    finally:
        _close_refreshed_connection(current_connection, connection, logger)

    # Combine results: outer-join on keys (join mode) or row-wise concat (union mode).
    if not result_dfs:
        combined_df = pd.DataFrame()
    elif join_mode:
        combined_df = result_dfs[0]
        for next_df in result_dfs[1:]:
            combined_df = pd.merge(
                combined_df, next_df, on=list(join_keys or []), how="outer"
            )
    else:
        combined_df = pd.concat(result_dfs, ignore_index=True)
    status_df = pd.DataFrame(status_records) if status_records else pd.DataFrame()

    return combined_df, status_df


# Transform database using raw sql
@define_tool(
    required_input_sources=[],
    required_parameters=["database_connection_name"],
    optional_input_sources=["input"],
    optional_parameters=[
        "database_sql_query",
        "database_ignore_errors_bool",
        "dataframe_sql_query_column_name",
        "database_record_id_column_name",
    ],
    category="transform",
    display_name="Database Raw SQL",
    parameter_types={
        "database_connection_name": "str",
        "database_sql_query": "str",
        "database_ignore_errors_bool": "bool",
        "dataframe_sql_query_column_name": "str",
        "database_record_id_column_name": "str",
    },
)
def transform_database_raw_sql(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_database_raw_sql"),
) -> ServiceMessage:
    r"""
    Transform a database using raw SQL queries.

    ## Function Description
    This function transforms a database by executing SQL queries. It can operate in two modes:
    1. Static mode: Execute a single SQL query provided in the configuration
    2. Dynamic mode: Execute SQL queries from a DataFrame column, allowing for row-by-row query execution

    The function returns execution status for each query as a pandas DataFrame.
    **Note:** Execution order is not guaranteed in dynamic mode, as queries maybe executed in parallel.

    ### Optional Input Sources:
    - input: DataFrame containing a column with SQL queries (required when using dataframe_sql_query_column_name)

    ### Required Parameters:
    - database_connection_name: String representing the name of the database connection to use. This should be
      a reference to a database connection stored in a secure vault.

    ### Optional Parameters:
    - database_sql_query: String representing a single SQL query to execute. Required if dataframe_sql_query_column_name is not provided.
    - database_ignore_errors_bool: Boolean indicating whether to continue execution when errors occur. Default is False.
    - dataframe_sql_query_column_name: Name of the column containing SQL queries to execute. When provided, the tool will
      execute the SQL query found in this column for each row of the input DataFrame.
    - database_record_id_column_name: Name of the column to use as a record identifier in the output DataFrame. Default is "record_id".
      If the column is not present in the input DataFrame, the index will be used as the record identifier in the output.

    ### Returns:
        ServiceMessage: A new message containing the execution status as a DataFrame in the 'output' key of the `data` dictionary.
        - For static mode: Single row with status_code and status_message
        - For dynamic mode: Multiple rows with record_id, status_code, and status_message for each query

    **Note:** Database object names are expected to be in double quotes if they contain special characters or spaces.

    ## Node Usage Examples:
    ### Example 1:
    #### Node Configuration:
    ```json
          [
              {
                "name": "transform_database",
                "templateRef": {
                  "name": "eai-tools",
                  "template": "eai-tools"
                },
                "arguments": {
                  "parameters": [
                    {
                      "name": "config",
                      "value": "{\n\"parameters\": {\n\"database_connection_name\": \"postgres_connection\",\n\"database_sql_query\": \"DROP TABLE IF EXISTS people"\n}\n}\n"
                    },
                    {
                      "name": "metadata",
                      "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                      "name": "node_type",
                      "value": "transform_database_raw_sql"
                    }
                    ]
                }
                }
            ]
    ```
    #### Results:
    ##### output
    |status_code|status_message|
    |---|---|
    |200|SQL query executed successfully.|

    ### Example 2: Dynamic Query Execution
    #### Input Data:
    |request_id|sql_query|other_data|
    |---|---|---|
    |REQ001|DELETE FROM orders WHERE request_id = 'REQ001'|data1|
    |REQ002|DELETE FROM orders WHERE request_id = 'REQ002'|data2|
    |REQ003|UPDATE orders SET status = 'cancelled' WHERE request_id = 'REQ003'|data3|

    #### Node Configuration:
    ```json
          [
              {
                "name": "execute_dynamic_queries",
                "templateRef": {
                  "name": "eai-tools",
                  "template": "eai-tools"
                },
                "arguments": {
                  "parameters": [
                    {
                      "name": "config",
                      "value": "{\n\"input_sources\": {\"input\": \"prepare-queries.output\"},\n\"parameters\": {\n\"database_connection_name\": \"postgres_connection\",\n\"dataframe_sql_query_column_name\": \"sql_query\",\n\"database_ignore_errors_bool\": true\n}\n}\n"
                    },
                    {
                      "name": "metadata",
                      "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                      "name": "node_type",
                      "value": "transform_database_raw_sql"
                    }
                    ]
                }
                }
            ]
    ```
    #### Results:
    ##### output
    |record_id|status_code|status_message|
    |---|---|---|
    |REQ001|200|SQL query executed successfully|
    |REQ002|200|SQL query executed successfully|
    |REQ003|200|SQL query executed successfully|
    """  # noqa: E501
    # Fetch the parameters
    database_connection_name: str = config.parameters["database_connection_name"]
    logger.info(
        "db_tool_usage",
        extra={
            "audit_type": "db_tool_usage",
            "tool": "transform_database_raw_sql",
            "connection_name": database_connection_name,
        },
    )
    database_connection_json = json.loads(
        secret_fetcher_base64decode(database_connection_name)
    )
    database_sql_query: Optional[str] = config.parameters.get(
        "database_sql_query", None
    )
    # Validate static SQL query if provided
    if database_sql_query:
        validate_single_statement_sql(database_sql_query)

    database_ignore_errors_bool: bool = str_to_bool(
        config.parameters.get("database_ignore_errors_bool"), False
    )
    dataframe_sql_query_column_name: Optional[str] = config.parameters.get(
        "dataframe_sql_query_column_name", None
    )
    database_record_id_column_name: str = config.parameters.get(
        "database_record_id_column_name", "record_id"
    )

    # Check if we need to execute queries from a DataFrame column
    if dataframe_sql_query_column_name and "input" in config.input_sources:
        # Fetch the input DataFrame
        input_df = msg.data[config.input_sources["input"]].dataframe

        # Check if the specified column exists
        if dataframe_sql_query_column_name not in input_df.columns:
            raise ValueError(
                f"Column '{dataframe_sql_query_column_name}' does not exist in the input DataFrame. "
                f"Available columns: {list(input_df.columns)}"
            )

        # Execute dynamic queries using the helper function
        refresh_interval = _get_connection_refresh_interval(
            database_connection_json, logger
        )

        try:
            with database_connection_manager(
                database_connection_json, logger
            ) as connection:
                logger.debug(
                    f"Executing dynamic SQL queries from column '{dataframe_sql_query_column_name}' in input DataFrame."
                )
                output_df = _execute_dynamic_sql_queries(
                    connection=connection,
                    input_df=input_df,
                    sql_query_column=dataframe_sql_query_column_name,
                    ignore_errors=database_ignore_errors_bool,
                    record_id_column=database_record_id_column_name,
                    db_conn_json=database_connection_json,
                    refresh_interval=refresh_interval,
                    logger=logger,
                )
                logger.debug(
                    f"Dynamic SQL queries executed successfully, output DataFrame shape: {output_df.shape}"
                )
        except Exception as e:
            if not database_ignore_errors_bool:
                raise e
            # Handle connection-level errors
            output_df = pd.DataFrame(
                [
                    {
                        "record_id": "connection_error",
                        "status_code": 500,
                        "status_message": f"Error managing database connection: {e}",
                    }
                ]
            )
            logger.critical(f"Error managing database connection: {e}")

    # Original single query execution
    elif database_sql_query:
        try:
            with database_connection_manager(
                database_connection_json, logger
            ) as connection:
                logger.debug(f"Executing static SQL query: {database_sql_query}")
                output_df = _execute_static_sql_query(
                    connection=connection,
                    sql_query=database_sql_query,
                    ignore_errors=database_ignore_errors_bool,
                    logger=logger,
                )
                logger.debug(
                    f"Static SQL query executed successfully, output DataFrame shape: {output_df.shape}"
                )
        except Exception as e:
            # Handle connection-level errors
            status = {
                "status_code": 500,
                "status_message": f"Error managing database connection or executing query: {e}",
            }
            logger.critical(status)
            if not database_ignore_errors_bool:
                raise e
            output_df = pd.DataFrame([status])

    else:
        raise ValueError(
            "Either 'database_sql_query' or 'dataframe_sql_query_column_name' (with input source) must be provided"
        )

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )
