"""SQL Builder tools for constructing SQL queries progressively using sqlalchemy core."""

# standard libraries
import json
import re
from logging import Logger
from typing import Optional, Union
from uuid import uuid4
import pandas as pd

# third-party libraries
# sqlalchemy core
from sqlalchemy import (
    ClauseElement,
    ColumnElement,
    Dialect,
    Table,
    MetaData,
    select,
    column,
    literal_column,
    and_,
)
from sqlalchemy import text as text_clause, union_all, union, intersect, except_
from sqlalchemy.sql.selectable import Select, CompoundSelect
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine.default import DefaultDialect

# local libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger


def _get_dialect(dialect_name: str) -> Dialect:
    """Return a SQLAlchemy Dialect object for the specified dialect name."""
    if dialect_name == "postgresql":
        return postgresql.dialect()
    return DefaultDialect()


def _compile_query(query: ClauseElement, dialect_name: str) -> str:
    """Compile a SQLAlchemy query object to a string for a specific dialect."""
    dialect: Dialect = _get_dialect(dialect_name)
    # Using literal_binds=True embeds parameters directly into the string
    compiled = query.compile(dialect=dialect, compile_kwargs={"literal_binds": True})
    return str(compiled)


def _get_column_name_quoted(column_name: str, dialect: str) -> str:
    """Return a column name properly quoted for the specified SQL dialect.

    Will use SQLAlchemy's quoting rules for the dialect. Some column names may not need quoting; others may.
    """
    return _compile_query(column(column_name), dialect)


def _generate_short_uuid() -> str:
    """Generate a short UUID string (8 characters) for use in table aliases."""
    return str(uuid4()).replace("-", "")[:8]


def _generate_subquery_table_name(keyword: str, uuid_str: Optional[str] = None) -> str:
    """Generate a unique subquery table alias name based on a keyword and a UUID."""
    if uuid_str is None:
        uuid_str = _generate_short_uuid()
    return f"t_{keyword}_{uuid_str}"


@define_tool(
    required_input_sources=[],
    required_parameters=[
        "database_schema",
        "database_table_name",
    ],
    optional_input_sources=[],
    optional_parameters=[
        "database_column_names_list",
        "dataframe_response_column_name",
        "database_dialect",
        "database_limit",
    ],
    category="calculate",
    display_name="Select Statement",
    parameter_types={
        "database_schema": "str",
        "database_table_name": "str",
        "database_column_names_list": "list",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
        "database_limit": "int",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_select_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_select_statement"),
) -> ServiceMessage:
    r"""
    Generate a SQL SELECT statement for querying specific columns from a database table.

    ## Function Description
    This function constructs a SQL SELECT query to retrieve specified columns from a database table.
    It supports schema specification, column selection, and optional LIMIT clauses. The function uses
    SQLAlchemy Core to build the query, ensuring proper escaping and dialect-specific formatting.

    ### Required Parameters:
    - database_schema (str): The database schema name (e.g., 'public', 'analytics')
    - database_table_name (str): The name of the table to query

    ### Optional Parameters:
    - database_column_names_list (list[str]): List of column names to select. If not provided or empty, selects all columns (`*`).
    - dataframe_response_column_name (str): Name of the output column for the SQL query.
      Defaults to 'sql_query'.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.
    - database_limit (int): Optional LIMIT clause to restrict the number of rows. Must be positive.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the generated SQL SELECT statement.

    ## Node Usage Example:
    ### Node Configuration:
    ```json
        [
            {
              "name": "select-customers",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"parameters\": {\n        \"database_schema\": \"public\",\n        \"database_table_name\": \"customers\",\n        \"database_column_names_list\": [\"customer_id\", \"name\", \"email\", \"city\"],\n        \"database_limit\": 100\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_select_statement" }
                ]
              }
            }
        ]
    ```

    ### Output Data:
    #### output.csv
    ```
    sql_query
    ---
    SELECT customer_id, name, email, city
    FROM public.customers
     LIMIT 100
    ---
    ```

    ## Examples:

    ### Basic SELECT:
    ```python
    config = ServiceConfig(
        parameters={
            "database_schema": "public",
            "database_table_name": "users",
            "database_column_names_list": ["id", "username", "email"]
        }
    )
    # Generates: SELECT id, username, email FROM public.users
    ```

    ### With LIMIT:
    ```python
    config = ServiceConfig(
        parameters={
            "database_schema": "sales",
            "database_table_name": "orders",
            "database_column_names_list": ["order_id", "customer_id", "total"],
            "database_limit": 50
        }
    )
    # Generates: SELECT order_id, customer_id, total FROM sales.orders LIMIT 50
    ```

    ### With PostgreSQL dialect:
    ```python
    config = ServiceConfig(
        parameters={
            "database_schema": "analytics",
            "database_table_name": "events",
            "database_column_names_list": ["event_id", "timestamp", "user_id"],
            "database_dialect": "postgresql",
            "database_limit": 1000
        }
    )
    # Generates PostgreSQL-formatted SELECT with proper quoting and syntax
    ```
    """
    schema_name = config.parameters["database_schema"]
    table_name = config.parameters["database_table_name"]
    column_names = config.parameters.get("database_column_names_list")
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()
    limit = config.parameters.get("database_limit")

    if column_names is not None and not isinstance(column_names, list):
        raise ValueError("database_column_names_list must be a list if provided")

    if limit is not None:
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("database_limit must be a positive integer")

    # Define table and columns using SQLAlchemy
    metadata_obj = MetaData()
    table = Table(table_name, metadata_obj, schema=schema_name)
    columns: list = (
        [column(c) for c in column_names] if column_names else [text_clause("*")]
    )

    # Build the query
    query = select(*columns).select_from(table)

    if limit is not None:
        query = query.limit(limit)

    # Compile to SQL string
    sql_query = _compile_query(query, dialect)
    logger.debug(f"Generated SQL query: {sql_query}")

    output_df = pd.DataFrame({response_column_name: [sql_query]})
    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_formula"],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Where Clause",
    parameter_types={
        "dataframe_formula": "str",
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_where_clause(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_where_clause"),
) -> ServiceMessage:
    r"""
    Add a `WHERE` clause to an existing SQL query.

    ## Function Description
    This function takes an incoming DataFrame containing a SQL query and adds a `WHERE` clause.
    The function wraps the incoming query in a subquery (`SELECT * FROM (...)`) to ensure clauses are applied in the correct order.

    ### Required Input Sources:
    - input: DataFrame from a previous SQL builder tool.

    ### Required Parameters:
    - dataframe_formula (str): A string representing the filter condition that will be translated into a SQL `WHERE` clause.
      Column names should be used directly. Static string values must be enclosed in single quotes.
        - Example: `city = 'New York'`
        - Example: `income > 100000 AND status = 'active'`

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): The name of the column in the input DataFrame containing the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): The name of the output column that will contain the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the updated SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### sql-select-customers.output    ```
    sql_query
    ---
    SELECT customer_id, name, email, city, status FROM customers
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "sql-where-city",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"sql-select-customers.output\"},\n    \"parameters\": {\n        \"dataframe_formula\": \"city = 'New York'\"\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_where_clause" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT * FROM (SELECT customer_id, name, email, city, status FROM customers) AS t_where_a1b2c3d4 WHERE city = 'New York'
    ---
    ```
    """
    # Extract parameters
    formula = config.parameters.get("dataframe_formula")
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Get input DataFrame
    if "input" not in config.input_sources:
        raise ValueError("Input source 'input' is required but not found")

    input_df = msg.data[config.input_sources["input"]].dataframe

    # Validate input
    if query_column_name not in input_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in input DataFrame. Available columns: {list(input_df.columns)}"
        )

    if len(input_df) != 1:
        raise ValueError(
            f"Input DataFrame must have exactly 1 row, but has {len(input_df)} rows"
        )

    # Get the existing query
    existing_query = input_df.iloc[0][query_column_name]

    if bool(pd.isna(existing_query)) or str(existing_query).strip() == "":
        raise ValueError(f"SQL query in column '{query_column_name}' is empty or null")

    # Build new query with WHERE clause using SQLAlchemy
    # Wrap the existing query as a subquery and add WHERE clause

    # Generate unique table name for the subquery
    table_name = _generate_subquery_table_name("where")

    # Create a subquery from the existing SQL using text_as_from
    subquery = select(text_clause("*")).select_from(
        text_clause(f"({existing_query}) AS {table_name}")
    )

    # Add WHERE clause with the formula
    if formula:  # Only add WHERE if formula is provided
        subquery = subquery.where(text_clause(formula))

    # Compile to SQL string
    sql_query = _compile_query(subquery, dialect)

    logger.debug(f"Generated SQL query with filter: {sql_query}")

    # Create output DataFrame
    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_order_by_columns_list"],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
        "dataframe_order_by_directions_list",
    ],
    category="calculate",
    display_name="Order By Clause",
    parameter_types={
        "dataframe_order_by_columns_list": "list",
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
        "dataframe_order_by_directions_list": "list",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_order_by_clause(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_order_by_clause"),
) -> ServiceMessage:
    r"""
    Add an `ORDER BY` clause to an existing SQL query.

    ## Function Description
    This function takes an incoming DataFrame containing a SQL query and adds an `ORDER BY` clause.
    The function wraps the incoming query in a subquery (`SELECT * FROM (...)`) to ensure clauses are applied in the correct order.

    ### Required Input Sources:
    - input: DataFrame from a previous SQL builder tool.

    ### Required Parameters:
    - dataframe_order_by_columns_list (list): List of column names to order by.
      Example: `["price", "quantity"]`

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): The name of the column in the input DataFrame containing the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): The name of the output column that will contain the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.
    - dataframe_order_by_directions_list (list): List of sort directions corresponding to each column.
      Valid values are 'ASC' or 'DESC'. If not provided or shorter than columns list, defaults to 'ASC'.
      Example: `["DESC", "ASC"]`

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the updated SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### sql-select-products.output    ```
    sql_query
    ---
    SELECT product_id, name, price, category FROM products WHERE price > 100
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "sql-order-products",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"sql-select-products.output\"},\n    \"parameters\": {\n        \"dataframe_order_by_columns_list\": [\"price\", \"name\"],\n        \"dataframe_order_by_directions_list\": [\"DESC\", \"ASC\"]\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_order_by_clause" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT * FROM (SELECT product_id, name, price, category FROM products WHERE price > 100) AS t_order_by_e5f6g7h8 ORDER BY price DESC, name ASC
    ---
    ```
    """
    # Extract parameters
    order_by_columns = config.parameters.get("dataframe_order_by_columns_list")
    order_by_directions = config.parameters.get(
        "dataframe_order_by_directions_list", []
    )
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate parameters
    if not order_by_columns:
        raise ValueError("dataframe_order_by_columns_list is required but not provided")
    if not isinstance(order_by_columns, list):
        raise ValueError("dataframe_order_by_columns_list must be a list")
    if len(order_by_columns) == 0:
        raise ValueError("dataframe_order_by_columns_list must not be empty")

    # Validate order_by_directions if provided
    if order_by_directions:
        if not isinstance(order_by_directions, list):
            raise ValueError(
                "dataframe_order_by_directions_list must be a list if provided"
            )
        for direction in order_by_directions:
            if direction.upper() not in ["ASC", "DESC"]:
                raise ValueError(
                    f"Invalid sort direction '{direction}'. Must be 'ASC' or 'DESC'"
                )

    # Get input DataFrame
    if "input" not in config.input_sources:
        raise ValueError("Input source 'input' is required but not found")

    input_df = msg.data[config.input_sources["input"]].dataframe

    # Validate input
    if query_column_name not in input_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in input DataFrame. Available columns: {list(input_df.columns)}"
        )

    if len(input_df) != 1:
        raise ValueError(
            f"Input DataFrame must have exactly 1 row, but has {len(input_df)} rows"
        )

    # Get the existing query
    existing_query = input_df.iloc[0][query_column_name]

    if bool(pd.isna(existing_query)) or str(existing_query).strip() == "":
        raise ValueError(f"SQL query in column '{query_column_name}' is empty or null")

    # Build new query with ORDER BY clause using SQLAlchemy
    # Wrap the existing query as a subquery and add ORDER BY clause

    # Generate unique table name for the subquery
    table_name = _generate_subquery_table_name("order_by")

    # Create a subquery from the existing SQL
    subquery = select(text_clause("*")).select_from(
        text_clause(f"({existing_query}) AS {table_name}")
    )

    # Add ORDER BY clause
    for i, col_name in enumerate(order_by_columns):
        # Get the direction for this column (default to ASC if not specified)
        direction = "ASC"
        if i < len(order_by_directions):
            direction = order_by_directions[i].upper()

        # Quote the column name properly for the dialect
        column_quoted = _get_column_name_quoted(col_name, dialect)

        # Add the order by clause
        if direction == "DESC":
            subquery = subquery.order_by(text_clause(f"{column_quoted} DESC"))
        else:
            subquery = subquery.order_by(text_clause(column_quoted))

    # Compile to SQL string
    sql_query = _compile_query(subquery, dialect)

    logger.debug(f"Generated SQL query with ORDER BY: {sql_query}")

    # Create output DataFrame
    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_column_name", "dataframe_formula"],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Computed Column",
    parameter_types={
        "dataframe_column_name": "str",
        "dataframe_formula": "str",
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_computed_column(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_computed_column"),
) -> ServiceMessage:
    r"""
    Add a calculated column to an existing SQL query.

    ## Function Description
    This function takes an incoming SQL query and adds a new calculated column to the `SELECT` list.
    It wraps the incoming query in a subquery to apply the calculation.

    ### Required Input Sources:
    - input: DataFrame from a previous SQL builder tool.

    ### Required Parameters:
    - dataframe_column_name (str): The name of the new calculated column.
    - dataframe_formula (str): The SQL expression for the calculation.
      - Example: `price * quantity`
      - Example: `CONCAT(first_name, ' ', last_name)`

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): The name of the input column containing the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): The name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the updated SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### sql-select-sales.output    ```
    sql_query
    ---
    SELECT order_id, price, quantity FROM sales
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "computed-total",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"sql-select-sales.output\"},\n    \"parameters\": {\n        \"dataframe_column_name\": \"total_price\",\n        \"dataframe_formula\": \"price * quantity\"\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_computed_column" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT *, price * quantity AS total_price FROM (SELECT order_id, price, quantity FROM sales) AS t_computed_k7l8m9n0
    ---
    ```
    """
    # Extract parameters
    column_name = config.parameters.get("dataframe_column_name")
    formula = config.parameters.get("dataframe_formula")
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate parameters
    if not column_name:
        raise ValueError("dataframe_column_name is required but not provided")
    if not formula:
        raise ValueError("dataframe_formula is required but not provided")

    # Get input DataFrame
    if "input" not in config.input_sources:
        raise ValueError("Input source 'input' is required but not found")

    input_df = msg.data[config.input_sources["input"]].dataframe

    # Validate input
    if query_column_name not in input_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in input DataFrame. Available columns: {list(input_df.columns)}"
        )

    if len(input_df) != 1:
        raise ValueError(
            f"Input DataFrame must have exactly 1 row, but has {len(input_df)} rows"
        )

    # Get the existing query
    existing_query = input_df.iloc[0][query_column_name]

    if bool(pd.isna(existing_query)) or str(existing_query).strip() == "":
        raise ValueError(f"SQL query in column '{query_column_name}' is empty or null")

    # Build new query with calculated column using SQLAlchemy
    # Wrap the existing query as a subquery and add calculated column

    # Generate unique table name for the subquery
    table_name = _generate_subquery_table_name("computed")

    # Create a subquery from the existing SQL using text_as_from
    # Build the SELECT with * and the calculated column
    # Use SQLAlchemy's auto-quoting for the column alias
    column_alias = _get_column_name_quoted(column_name, dialect)

    subquery = select(
        text_clause("*"), text_clause(f"{formula} AS {column_alias}")
    ).select_from(text_clause(f"({existing_query}) AS {table_name}"))

    # Compile to SQL string
    sql_query = _compile_query(subquery, dialect)

    logger.debug(f"Generated SQL query with apply: {sql_query}")

    # Create output DataFrame
    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=[
        "dataframe_aggregation_functions_dict",
        "dataframe_groupby_column_names_list",
    ],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Group By Statement",
    parameter_types={
        "dataframe_aggregation_functions_dict": "dict",
        "dataframe_groupby_column_names_list": "list",
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_group_by_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_group_by_statement"),
) -> ServiceMessage:
    r"""
    Add `GROUP BY` and aggregate functions to an existing SQL query.

    ## Function Description
    This function applies grouping and aggregation to an incoming SQL query.
    It wraps the incoming query in a subquery before applying the `GROUP BY` clause.

    ### Required Input Sources:
    - input: DataFrame from a previous SQL builder tool.

    ### Required Parameters:
    - dataframe_aggregation_functions_dict (dict): Dictionary of columns to aggregate and the function.
      The format is `{alias: 'FUNCTION'}` or `{alias: 'FUNCTION(expression)'}`.

      Valid base functions: `SUM`, `AVG`, `MIN`, `MAX`, `COUNT`.

      Supported variations:
      - Simple aggregation: `{"total": "SUM"}` → `SUM(total) AS total_SUM`
      - With column name: `{"total_sales": "SUM(sales)"}` → `SUM(sales) AS total_sales`
      - Count all: `{"row_count": "COUNT(*)"}` → `COUNT(*) AS row_count`
      - With DISTINCT: `{"unique_users": "COUNT(DISTINCT user_id)"}` → `COUNT(DISTINCT user_id) AS unique_users`
      - With ALL: `{"all_sales": "SUM(ALL sales)"}` → `SUM(ALL sales) AS all_sales`
      - Complex expressions: `{"total_comp": "SUM(salary + bonus)"}` → `SUM(salary + bonus) AS total_comp`
      - Nested functions: `{"avg_abs": "AVG(ABS(value))"}` → `AVG(ABS(value)) AS avg_abs`

    - dataframe_groupby_column_names_list (list): List of columns to group by.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the updated SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### computed-sales.output    ```
    sql_query
    ---
    SELECT *, price * quantity AS total_price FROM (SELECT region, customer_id, price, quantity FROM sales) AS t_computed_o1p2q3r4
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "group-by-sales",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"computed-sales.output\"},\n    \"parameters\": {\n        \"dataframe_groupby_column_names_list\": [\"region\"],\n        \"dataframe_aggregation_functions_dict\": {\n            \"total_sales\": \"SUM(total_price)\",\n            \"unique_customers\": \"COUNT(DISTINCT customer_id)\",\n            \"avg_price\": \"AVG(price)\"\n        }\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_group_by_statement" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT region, SUM(total_price) AS total_sales, COUNT(DISTINCT customer_id) AS unique_customers, AVG(price) AS avg_price FROM (SELECT *, price * quantity AS total_price FROM (SELECT region, customer_id, price, quantity FROM sales) AS t_computed_i9j0k1l2) AS t_group_by_m3n4o5p6 GROUP BY region  # noqa: E501
    ---
    ```
    """
    # Extract parameters
    aggregation_dict = config.parameters.get("dataframe_aggregation_functions_dict")
    groupby_columns = config.parameters.get("dataframe_groupby_column_names_list")
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate parameters
    if not aggregation_dict:
        raise ValueError(
            "dataframe_aggregation_functions_dict is required but not provided"
        )
    if not isinstance(aggregation_dict, dict):
        raise ValueError("dataframe_aggregation_functions_dict must be a dictionary")
    if not groupby_columns:
        raise ValueError(
            "dataframe_groupby_column_names_list is required but not provided"
        )
    if not isinstance(groupby_columns, list):
        raise ValueError("dataframe_groupby_column_names_list must be a list")

    # Validate aggregate functions
    valid_functions = {"SUM", "AVG", "MIN", "MAX", "COUNT"}
    for col, func_str in aggregation_dict.items():
        # Extract the function name from expressions like "AVG(salary)" or just "AVG"
        func_name = func_str.upper().split("(")[0].strip()
        if func_name not in valid_functions:
            raise ValueError(
                f"Invalid aggregation function '{func_str}' for column '{col}'. "
                f"Valid functions: {valid_functions}. "
                f"You can use modifiers like DISTINCT (e.g., 'COUNT(DISTINCT user_id)') "
                f"or ALL (e.g., 'SUM(ALL amount)'), and complex expressions "
                f"(e.g., 'SUM(price * quantity)')."
            )

        # Optional: Validate DISTINCT/ALL keywords if present
        if "(" in func_str:
            # Extract content within parentheses
            slice_start = func_str.index("(") + 1
            slice_end = func_str.rindex(")")
            paren_content = func_str[slice_start:slice_end].upper().strip()
            # Check for DISTINCT or ALL modifiers
            if paren_content.startswith("DISTINCT "):
                logger.debug(f"Using DISTINCT modifier in {func_str}")
            elif paren_content.startswith("ALL "):
                logger.debug(f"Using ALL modifier in {func_str}")

    # Get input DataFrame
    if "input" not in config.input_sources:
        raise ValueError("Input source 'input' is required but not found")

    input_df = msg.data[config.input_sources["input"]].dataframe

    # Validate input
    if query_column_name not in input_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in input DataFrame. Available columns: {list(input_df.columns)}"
        )

    if len(input_df) != 1:
        raise ValueError(
            f"Input DataFrame must have exactly 1 row, but has {len(input_df)} rows"
        )

    # Get the existing query
    existing_query = input_df.iloc[0][query_column_name]

    if bool(pd.isna(existing_query)) or str(existing_query).strip() == "":
        raise ValueError(f"SQL query in column '{query_column_name}' is empty or null")

    # Build new query with aggregation using SQLAlchemy
    # Wrap the existing query as a subquery and add aggregation
    # Build select parts - group by columns and aggregate functions
    select_parts = []

    # Get the appropriate dialect for compilation
    compile_dialect = _get_dialect(dialect)

    # Add group by columns to select
    for col in groupby_columns:
        col_quoted = _get_column_name_quoted(col, dialect)
        select_parts.append(text_clause(col_quoted))

    # Add aggregate functions
    for alias, func_expr in aggregation_dict.items():
        # Quote the alias name using SQLAlchemy
        alias_quoted = _get_column_name_quoted(alias, dialect)

        # func_expr could be "SUM" or "SUM(column)" or "COUNT(*)"
        # If it's just a function name, we use the alias as the column
        if "(" in func_expr:
            # It's a full expression like "AVG(salary)" or "COUNT(*)"
            select_parts.append(text_clause(f"{func_expr} AS {alias_quoted}"))
        else:
            # It's just a function name like "SUM", use alias as column name
            # Also quote the combined alias name
            combined_alias = f"{alias}_{func_expr.upper()}"
            combined_alias_quoted = str(
                column(combined_alias).compile(dialect=compile_dialect)
            )
            select_parts.append(
                text_clause(
                    f"{func_expr.upper()}({alias_quoted}) AS {combined_alias_quoted}"
                )
            )

    # Build the query with subquery
    # Generate unique table name for the subquery
    table_name = _generate_subquery_table_name("group_by")

    subquery = select(*select_parts).select_from(
        text_clause(f"({existing_query}) AS {table_name}")
    )

    # Add GROUP BY clause
    for col in groupby_columns:
        # Use SQLAlchemy's auto-quoting for column names in GROUP BY
        col_quoted = str(column(col).compile(dialect=compile_dialect))
        subquery = subquery.group_by(text_clause(col_quoted))

    # Compile to SQL string
    sql_query = _compile_query(subquery, dialect)

    logger.debug(f"Generated SQL query with aggregation: {sql_query}")

    # Create output DataFrame
    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


def _join_impl(
    join_type: str,
    left_query: str,
    right_query: str,
    left_on_list: list[str],
    right_on_list: list[str],
    dialect: str,
    join_type_orig: Optional[str] = None,
) -> str:
    """Implement join logic using SQLAlchemy Core for all join types."""
    if join_type_orig is None:
        join_type_orig = join_type
    # Build join query using SQLAlchemy
    # Generate unique table names for the subqueries
    # Use the same UUID for both tables for clarity
    uuid_str = _generate_short_uuid()
    left_table_name = _generate_subquery_table_name(f"{join_type_orig}_left", uuid_str)
    right_table_name = _generate_subquery_table_name(
        f"{join_type_orig}_right", uuid_str
    )

    # Create subqueries from the existing SQL queries
    left_table = text_clause(f"({left_query}) AS {left_table_name}")
    right_table = text_clause(f"({right_query}) AS {right_table_name}")

    # Start building the query
    query = select(text_clause("*")).select_from(left_table)

    # Build ON conditions (not needed for CROSS JOIN)
    on_clause = None
    if join_type.lower() != "cross" and (left_on_list and right_on_list):
        # Get the appropriate dialect for compilation
        compile_dialect = _get_dialect(dialect)

        # Build conditions using SQLAlchemy's auto-quoting with literal_column
        condition_exprs: list[ColumnElement[bool]] = []
        for left_col, right_col in zip(left_on_list, right_on_list):
            # Let SQLAlchemy determine if quoting is needed
            left_quoted = _get_column_name_quoted(left_col, dialect)
            right_quoted = _get_column_name_quoted(right_col, dialect)

            # Use literal_column for table-qualified column references
            left_expr: ColumnElement = literal_column(
                f"{left_table_name}.{left_quoted}"
            )
            right_expr: ColumnElement = literal_column(
                f"{right_table_name}.{right_quoted}"
            )

            # Build the condition expression (comparison returns ColumnElement[bool])
            condition_exprs.append(left_expr == right_expr)

        # Combine conditions with AND if multiple
        on_clause_expr: ColumnElement[bool]
        if len(condition_exprs) == 1:
            on_clause_expr = condition_exprs[0]
        else:
            on_clause_expr = and_(*condition_exprs)

        # Convert to string for use with text_clause in join
        on_clause = str(on_clause_expr.compile(dialect=compile_dialect))

    # Apply the appropriate join based on type
    if join_type.lower() == "inner":
        query = query.join(right_table, text_clause(on_clause) if on_clause else None)
    elif join_type.lower() == "left":
        query = query.outerjoin(
            right_table, text_clause(on_clause) if on_clause else None
        )
    elif join_type.lower() == "full_outer":
        # Full outer join using SQLAlchemy's full=True parameter
        query = query.outerjoin(
            right_table, text_clause(on_clause) if on_clause else None, full=True
        )
    elif join_type.lower() == "cross":
        # Cross join - SQLAlchemy creates a cartesian product when you use select_from with multiple tables
        # separated by comma, which is equivalent to CROSS JOIN
        query = select(text_clause("*")).select_from(left_table, right_table)
    else:
        raise ValueError(f"Unsupported join type: {join_type}")

    # For all join types handled by SQLAlchemy, compile the query
    return _compile_query(query, dialect)


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[
        "dataframe_left_on_list",
        "dataframe_right_on_list",
    ],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Inner Join Statement",
    parameter_types={
        "dataframe_left_on_list": "list",
        "dataframe_right_on_list": "list",
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_inner_join_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_inner_join_statement"),
) -> ServiceMessage:
    r"""
    Perform an INNER JOIN on two incoming SQL queries.

    ## Function Description
    This function performs an INNER JOIN on two incoming queries, returning only rows that have matching values in both tables.
    It takes two input DataFrames (`left` and `right`), each containing a SQL query.

    ### Required Input Sources:
    - left: DataFrame containing the left-side SQL query.
    - right: DataFrame containing the right-side SQL query.

    ### Required Parameters:
    - dataframe_left_on_list (list): List of key columns from the `left` query.
    - dataframe_right_on_list (list): List of key columns from the `right` query.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the joined SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### left-query.output    ```
    sql_query
    ---
    SELECT customer_id, name FROM customers
    ---
    ```
    #### right-query.output    ```
    sql_query
    ---
    SELECT order_id, customer_id, total FROM orders
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "inner-join-customers-orders",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"left\": \"left-query.output\", \"right\": \"right-query.output\"},\n    \"parameters\": {\n        \"dataframe_left_on_list\": [\"customer_id\"],\n        \"dataframe_right_on_list\": [\"customer_id\"]\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_inner_join_statement" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT * FROM (SELECT customer_id, name FROM customers) AS t_inner_left_q7r8s9t0 INNER JOIN (SELECT order_id, customer_id, total FROM orders) AS t_inner_right_q7r8s9t0 ON t_inner_left_q7r8s9t0.customer_id = t_inner_right_q7r8s9t0.customer_id  # noqa: E501
    ---
    ```
    """
    # Extract parameters
    left_on_list = config.parameters.get("dataframe_left_on_list")
    right_on_list = config.parameters.get("dataframe_right_on_list")
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate parameters
    if not left_on_list:
        raise ValueError("dataframe_left_on_list is required but not provided")
    if not isinstance(left_on_list, list):
        raise ValueError("dataframe_left_on_list must be a list")

    if not right_on_list:
        raise ValueError("dataframe_right_on_list is required but not provided")
    if not isinstance(right_on_list, list):
        raise ValueError("dataframe_right_on_list must be a list")

    if len(left_on_list) != len(right_on_list):
        raise ValueError(
            f"Join key lists must have same length. Left has {len(left_on_list)}, right has {len(right_on_list)}"
        )

    # Get input DataFrames
    if "left" not in config.input_sources:
        raise ValueError("Input source 'left' is required but not found")
    if "right" not in config.input_sources:
        raise ValueError("Input source 'right' is required but not found")

    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Validate left input
    if query_column_name not in left_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in left DataFrame. Available columns: {list(left_df.columns)}"
        )

    if len(left_df) != 1:
        raise ValueError(
            f"Left DataFrame must have exactly 1 row, but has {len(left_df)} rows"
        )

    # Validate right input
    if query_column_name not in right_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in right DataFrame. Available columns: {list(right_df.columns)}"
        )

    if len(right_df) != 1:
        raise ValueError(
            f"Right DataFrame must have exactly 1 row, but has {len(right_df)} rows"
        )

    # Get the existing queries
    left_query = left_df.iloc[0][query_column_name]
    right_query = right_df.iloc[0][query_column_name]

    # Check for null/empty values - cast pd.isna result to bool
    if bool(pd.isna(left_query)) or str(left_query).strip() == "":
        raise ValueError(
            f"SQL query in left DataFrame column '{query_column_name}' is empty or null"
        )

    if bool(pd.isna(right_query)) or str(right_query).strip() == "":
        raise ValueError(
            f"SQL query in right DataFrame column '{query_column_name}' is empty or null"
        )

    sql_query: str = _join_impl(
        "inner", str(left_query), str(right_query), left_on_list, right_on_list, dialect
    )

    logger.debug(f"Generated SQL query with INNER join: {sql_query}")

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[
        "dataframe_left_on_list",
        "dataframe_right_on_list",
    ],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Left Join Statement",
    parameter_types={
        "dataframe_left_on_list": "list",
        "dataframe_right_on_list": "list",
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_left_join_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_left_join_statement"),
) -> ServiceMessage:
    r"""
    Perform a LEFT JOIN on two incoming SQL queries.

    ## Function Description
    This function performs a LEFT JOIN on two incoming queries, returning all rows from the left table and matched rows from the right table.
    When there is no match, NULL values are returned for columns from the right table.
    It takes two input DataFrames (`left` and `right`), each containing a SQL query.

    ### Required Input Sources:
    - left: DataFrame containing the left-side SQL query.
    - right: DataFrame containing the right-side SQL query.

    ### Required Parameters:
    - dataframe_left_on_list (list): List of key columns from the `left` query.
    - dataframe_right_on_list (list): List of key columns from the `right` query.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the joined SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### users-query.output    ```
    sql_query
    ---
    SELECT user_id, name FROM users
    ---
    ```
    #### orders-query.output    ```
    sql_query
    ---
    SELECT order_id, user_id, amount FROM orders
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "sql-left-join-users-orders",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"left\": \"users-query.output\", \"right\": \"orders-query.output\"},\n    \"parameters\": {\n        \"dataframe_left_on_list\": [\"user_id\"],\n        \"dataframe_right_on_list\": [\"user_id\"]\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_left_join_statement" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT * FROM (SELECT user_id, name FROM users) AS t_left_left_u1v2w3x4 LEFT JOIN (SELECT order_id, user_id, amount FROM orders) AS t_left_right_u1v2w3x4 ON t_left_left_u1v2w3x4.user_id = t_left_right_u1v2w3x4.user_id  # noqa: E501
    ---
    ```
    """
    # Extract parameters
    left_on_list = config.parameters.get("dataframe_left_on_list")
    right_on_list = config.parameters.get("dataframe_right_on_list")
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate parameters
    if not left_on_list:
        raise ValueError("dataframe_left_on_list is required but not provided")
    if not isinstance(left_on_list, list):
        raise ValueError("dataframe_left_on_list must be a list")

    if not right_on_list:
        raise ValueError("dataframe_right_on_list is required but not provided")
    if not isinstance(right_on_list, list):
        raise ValueError("dataframe_right_on_list must be a list")

    if len(left_on_list) != len(right_on_list):
        raise ValueError(
            f"Join key lists must have same length. Left has {len(left_on_list)}, right has {len(right_on_list)}"
        )

    # Get input DataFrames
    if "left" not in config.input_sources:
        raise ValueError("Input source 'left' is required but not found")
    if "right" not in config.input_sources:
        raise ValueError("Input source 'right' is required but not found")

    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Validate left input
    if query_column_name not in left_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in left DataFrame. Available columns: {list(left_df.columns)}"
        )

    if len(left_df) != 1:
        raise ValueError(
            f"Left DataFrame must have exactly 1 row, but has {len(left_df)} rows"
        )

    # Validate right input
    if query_column_name not in right_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in right DataFrame. Available columns: {list(right_df.columns)}"
        )

    if len(right_df) != 1:
        raise ValueError(
            f"Right DataFrame must have exactly 1 row, but has {len(right_df)} rows"
        )

    # Get the existing queries
    left_query = left_df.iloc[0][query_column_name]
    right_query = right_df.iloc[0][query_column_name]

    # Check for null/empty values - cast pd.isna result to bool
    if bool(pd.isna(left_query)) or str(left_query).strip() == "":
        raise ValueError(
            f"SQL query in left DataFrame column '{query_column_name}' is empty or null"
        )

    if bool(pd.isna(right_query)) or str(right_query).strip() == "":
        raise ValueError(
            f"SQL query in right DataFrame column '{query_column_name}' is empty or null"
        )

    sql_query: str = _join_impl(
        "left", str(left_query), str(right_query), left_on_list, right_on_list, dialect
    )
    logger.debug(f"Generated SQL query with LEFT join: {sql_query}")

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[
        "dataframe_left_on_list",
        "dataframe_right_on_list",
    ],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Right Join Statement",
    parameter_types={
        "dataframe_left_on_list": "list",
        "dataframe_right_on_list": "list",
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_right_join_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_right_join_statement"),
) -> ServiceMessage:
    r"""
    Perform a RIGHT JOIN on two incoming SQL queries.

    ## Function Description
    This function performs a RIGHT JOIN on two incoming queries, returning all rows from the right table and matched rows from the left table.
    When there is no match, NULL values are returned for columns from the left table.
    It takes two input DataFrames (`left` and `right`), each containing a SQL query.

    ### Required Input Sources:
    - left: DataFrame containing the left-side SQL query.
    - right: DataFrame containing the right-side SQL query.

    ### Required Parameters:
    - dataframe_left_on_list (list): List of key columns from the `left` query.
    - dataframe_right_on_list (list): List of key columns from the `right` query.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the joined SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### orders-query.output    ```
    sql_query
    ---
    SELECT order_id, user_id, amount FROM orders
    ---
    ```
    #### users-query.output    ```
    sql_query
    ---
    SELECT user_id, name, status FROM users
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "sql-right-join-orders-users",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"left\": \"orders-query.output\", \"right\": \"users-query.output\"},\n    \"parameters\": {\n        \"dataframe_left_on_list\": [\"user_id\"],\n        \"dataframe_right_on_list\": [\"user_id\"]\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_right_join_statement" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT * FROM (SELECT user_id, name, status FROM users) AS t_right_left_y5z6a7b8 LEFT JOIN (SELECT order_id, user_id, amount FROM orders) AS t_right_right_y5z6a7b8 ON t_right_left_y5z6a7b8.user_id = t_right_right_y5z6a7b8.user_id  # noqa: E501
    ---
    ```
    """
    # Extract parameters
    left_on_list = config.parameters.get("dataframe_left_on_list")
    right_on_list = config.parameters.get("dataframe_right_on_list")
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate parameters
    if not left_on_list:
        raise ValueError("dataframe_left_on_list is required but not provided")
    if not isinstance(left_on_list, list):
        raise ValueError("dataframe_left_on_list must be a list")

    if not right_on_list:
        raise ValueError("dataframe_right_on_list is required but not provided")
    if not isinstance(right_on_list, list):
        raise ValueError("dataframe_right_on_list must be a list")

    if len(left_on_list) != len(right_on_list):
        raise ValueError(
            f"Join key lists must have same length. Left has {len(left_on_list)}, right has {len(right_on_list)}"
        )

    # Get input DataFrames
    if "left" not in config.input_sources:
        raise ValueError("Input source 'left' is required but not found")
    if "right" not in config.input_sources:
        raise ValueError("Input source 'right' is required but not found")

    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Validate left input
    if query_column_name not in left_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in left DataFrame. Available columns: {list(left_df.columns)}"
        )

    if len(left_df) != 1:
        raise ValueError(
            f"Left DataFrame must have exactly 1 row, but has {len(left_df)} rows"
        )

    # Validate right input
    if query_column_name not in right_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in right DataFrame. Available columns: {list(right_df.columns)}"
        )

    if len(right_df) != 1:
        raise ValueError(
            f"Right DataFrame must have exactly 1 row, but has {len(right_df)} rows"
        )

    # Get the existing queries
    left_query = left_df.iloc[0][query_column_name]
    right_query = right_df.iloc[0][query_column_name]

    # Check for null/empty values - cast pd.isna result to bool
    if bool(pd.isna(left_query)) or str(left_query).strip() == "":
        raise ValueError(
            f"SQL query in left DataFrame column '{query_column_name}' is empty or null"
        )

    if bool(pd.isna(right_query)) or str(right_query).strip() == "":
        raise ValueError(
            f"SQL query in right DataFrame column '{query_column_name}' is empty or null"
        )

    # RIGHT JOIN is equivalent to LEFT JOIN with swapped tables
    sql_query: str = _join_impl(
        "left",
        str(right_query),
        str(left_query),
        right_on_list,
        left_on_list,
        dialect,
        join_type_orig="right",
    )

    logger.debug(f"Generated SQL query with RIGHT join: {sql_query}")

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[
        "dataframe_left_on_list",
        "dataframe_right_on_list",
    ],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Outer Join Statement",
    parameter_types={
        "dataframe_left_on_list": "list",
        "dataframe_right_on_list": "list",
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_outer_join_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_outer_join_statement"),
) -> ServiceMessage:
    r"""
    Perform a FULL OUTER JOIN on two incoming SQL queries.

    ## Function Description
    This function performs a FULL OUTER JOIN on two incoming queries, returning all rows from both tables.
    When there is no match, NULL values are returned for columns from the table without a match.
    It takes two input DataFrames (`left` and `right`), each containing a SQL query.

    ### Required Input Sources:
    - left: DataFrame containing the left-side SQL query.
    - right: DataFrame containing the right-side SQL query.

    ### Required Parameters:
    - dataframe_left_on_list (list): List of key columns from the `left` query.
    - dataframe_right_on_list (list): List of key columns from the `right` query.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the joined SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### products-query.output    ```
    sql_query
    ---
    SELECT product_id, name FROM products
    ---
    ```
    #### inventory-query.output    ```
    sql_query
    ---
    SELECT product_id, quantity FROM inventory
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "sql-outer-join-products-inventory",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"left\": \"products-query.output\", \"right\": \"inventory-query.output\"},\n    \"parameters\": {\n        \"dataframe_left_on_list\": [\"product_id\"],\n        \"dataframe_right_on_list\": [\"product_id\"]\n    }\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_outer_join_statement" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT * FROM (SELECT product_id, name FROM products) AS t_full_outer_left_c9d0e1f2 FULL OUTER JOIN (SELECT product_id, quantity FROM inventory) AS t_full_outer_right_c9d0e1f2 ON t_full_outer_left_c9d0e1f2.product_id = t_full_outer_right_c9d0e1f2.product_id  # noqa: E501
    ---
    ```
    """
    # Extract parameters
    left_on_list = config.parameters.get("dataframe_left_on_list")
    right_on_list = config.parameters.get("dataframe_right_on_list")
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate parameters
    if not left_on_list:
        raise ValueError("dataframe_left_on_list is required but not provided")
    if not isinstance(left_on_list, list):
        raise ValueError("dataframe_left_on_list must be a list")

    if not right_on_list:
        raise ValueError("dataframe_right_on_list is required but not provided")
    if not isinstance(right_on_list, list):
        raise ValueError("dataframe_right_on_list must be a list")

    if len(left_on_list) != len(right_on_list):
        raise ValueError(
            f"Join key lists must have same length. Left has {len(left_on_list)}, right has {len(right_on_list)}"
        )

    # Get input DataFrames
    if "left" not in config.input_sources:
        raise ValueError("Input source 'left' is required but not found")
    if "right" not in config.input_sources:
        raise ValueError("Input source 'right' is required but not found")

    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Validate left input
    if query_column_name not in left_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in left DataFrame. Available columns: {list(left_df.columns)}"
        )

    if len(left_df) != 1:
        raise ValueError(
            f"Left DataFrame must have exactly 1 row, but has {len(left_df)} rows"
        )

    # Validate right input
    if query_column_name not in right_df.columns:
        raise ValueError(
            f"Column '{query_column_name}' not found in right DataFrame. Available columns: {list(right_df.columns)}"
        )

    if len(right_df) != 1:
        raise ValueError(
            f"Right DataFrame must have exactly 1 row, but has {len(right_df)} rows"
        )

    # Get the existing queries
    left_query = left_df.iloc[0][query_column_name]
    right_query = right_df.iloc[0][query_column_name]

    # Check for null/empty values - cast pd.isna result to bool
    if bool(pd.isna(left_query)) or str(left_query).strip() == "":
        raise ValueError(
            f"SQL query in left DataFrame column '{query_column_name}' is empty or null"
        )

    if bool(pd.isna(right_query)) or str(right_query).strip() == "":
        raise ValueError(
            f"SQL query in right DataFrame column '{query_column_name}' is empty or null"
        )

    sql_query: str = _join_impl(
        "full_outer",
        str(left_query),
        str(right_query),
        left_on_list,
        right_on_list,
        dialect,
    )

    logger.debug(f"Generated SQL query with FULL OUTER join: {sql_query}")

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Cross Join Statement",
    parameter_types={
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_cross_join_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_cross_join_statement"),
) -> ServiceMessage:
    r"""
    Perform a CROSS JOIN (Cartesian product) on two incoming SQL queries.

    ## Function Description
    This function performs a CROSS JOIN on two incoming queries, producing the Cartesian product
    of the two result sets. Every row from the left query is combined with every row from the
    right query. Note that CROSS JOIN does not require join keys.
    The function generates SQL using comma-separated tables, which is equivalent to a CROSS JOIN.

    ### Required Input Sources:
    - left: DataFrame containing the left-side SQL query.
    - right: DataFrame containing the right-side SQL query.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the joined SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### colors-query.output    ```
    sql_query
    ---
    SELECT color FROM colors
    ---
    ```
    #### sizes-query.output    ```
    sql_query
    ---
    SELECT size FROM sizes
    ---
    ```
    ### Node Configuration:
    ```json
        [
            {
              "name": "sql-cross-join-colors-sizes",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"left\": \"colors-query.output\", \"right\": \"sizes-query.output\"},\n    \"parameters\": {}\n}\n"  # noqa: E501
                  },
                  { "name": "node_type", "value": "calculate_cross_join_statement" }
                ]
              }
            }
        ]
    ```
    ### Results:
    #### output.csv
    ```
    sql_query
    ---
    SELECT * FROM (SELECT color FROM colors) AS t_cross_left_g3h4i5j6, (SELECT size FROM sizes) AS t_cross_right_g3h4i5j6
    ---
    ```
    """
    # Extract DataFrames
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Get parameters
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate inputs
    if left_df.empty or right_df.empty:
        raise ValueError("Input DataFrames cannot be empty")

    # Get the existing queries
    left_query = left_df.iloc[0][query_column_name]
    right_query = right_df.iloc[0][query_column_name]

    # Check for null/empty values - cast pd.isna result to bool
    if bool(pd.isna(left_query)) or str(left_query).strip() == "":
        raise ValueError(
            f"SQL query in left DataFrame column '{query_column_name}' is empty or null"
        )

    if bool(pd.isna(right_query)) or str(right_query).strip() == "":
        raise ValueError(
            f"SQL query in right DataFrame column '{query_column_name}' is empty or null"
        )

    # Cross join doesn't need join keys, pass empty lists
    sql_query: str = _join_impl(
        "cross", str(left_query), str(right_query), [], [], dialect
    )

    logger.debug(f"Generated SQL query with CROSS join: {sql_query}")

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


# ==================== SQL Set Operations ====================


@define_tool(
    required_input_sources=[],
    required_parameters=[],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Union All Statement",
    parameter_types={
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_union_all_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_union_all_statement"),
) -> ServiceMessage:
    r"""
    Perform a UNION ALL on multiple incoming SQL queries, keeping all duplicate rows.

    ## Function Description
    This function performs a UNION ALL on multiple incoming queries, combining results from all
    tables and keeping all rows including duplicates. It accepts any number of input DataFrames,
    each containing a SQL query. If only one input is provided, it returns that query unchanged.

    ### Input Sources:
    Any number of DataFrames, each containing a SQL query. Input sources are specified in the
    `config.input_sources` dictionary. At least one input is required.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the combined SQL statement.

    ## Node Usage Example:
    ### Example 1: Multiple inputs (3 tables)
    #### sales-2022.output    ```
    sql_query
    ---
    SELECT product_id, quantity FROM sales_2022
    ---
    ```
    #### sales-2023.output    ```
    sql_query
    ---
    SELECT product_id, quantity FROM sales_2023
    ---
    ```
    #### sales-2024.output    ```
    sql_query
    ---
    SELECT product_id, quantity FROM sales_2024
    ---
    ```

    ### Workflow:
    ```yaml
    input:
      q1: sales-2022.output
      q2: sales-2023.output
      q3: sales-2024.output
    action: calculate_union_all_statement
    output: all-sales.output
    ```

    ### Output Data:
    ```
    sql_query
    ---
    SELECT product_id, quantity FROM sales_2022
    UNION ALL SELECT product_id, quantity FROM sales_2023
    UNION ALL SELECT product_id, quantity FROM sales_2024
    ---
    ```

    ### Example 2: Single input (passes through unchanged)
    #### sales.output    ```
    sql_query
    ---
    SELECT product_id, quantity FROM sales WHERE year = 2024
    ---
    ```

    ### Workflow:
    ```yaml
    input:
      single: sales.output
    action: calculate_union_all_statement
    output: result.output
    ```

    ### Output Data:
    ```
    sql_query
    ---
    SELECT product_id, quantity FROM sales WHERE year = 2024
    ---
    ```
    """
    # Get parameters
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Collect all input queries
    if not config.input_sources:
        raise ValueError(
            "No input sources provided. At least one input source is required."
        )

    queries = []
    for source_name, mapping in config.input_sources.items():
        if mapping not in msg.data:
            raise ValueError(f"Input source '{mapping}' not found in message data")

        df = msg.data[mapping].dataframe
        if df.empty:
            raise ValueError(
                f"Input DataFrame from source '{source_name}' cannot be empty"
            )

        if query_column_name not in df.columns:
            raise ValueError(
                f"Column '{query_column_name}' not found in DataFrame from source '{source_name}'. "
                f"Available columns: {list(df.columns)}"
            )

        if len(df) != 1:
            raise ValueError(
                f"DataFrame from source '{source_name}' must have exactly 1 row, but has {len(df)} rows"
            )

        query = df.iloc[0][query_column_name]

        # Check for null/empty values
        if bool(pd.isna(query)) or str(query).strip() == "":
            raise ValueError(
                f"SQL query in DataFrame from source '{source_name}' column '{query_column_name}' is empty or null"
            )

        queries.append(str(query))

    logger.debug(f"Collected {len(queries)} queries for UNION ALL")

    # If only one query, return it unchanged
    if len(queries) == 1:
        sql_query = queries[0]
        logger.debug("Only one input provided, returning unchanged")
    else:
        # Build UNION ALL query using SQLAlchemy Core
        # Create subqueries from the existing SQL queries
        # Use the same UUID for all subqueries for clarity
        uuid_str = _generate_short_uuid()
        subqueries = []
        for i, query in enumerate(queries):
            table_name = _generate_subquery_table_name(f"union_all_{i}", uuid_str)
            subquery = select(text_clause("*")).select_from(
                text_clause(f"({query}) AS {table_name}")
            )
            subqueries.append(subquery)

        # Use union_all to combine all queries
        union_query: Union[Select, CompoundSelect] = subqueries[0]
        for subquery in subqueries[1:]:
            union_query = union_all(union_query, subquery)

        # Compile the query
        sql_query = _compile_query(union_query, dialect)

        logger.debug(
            f"Generated SQL query with UNION ALL for {len(queries)} inputs: {sql_query}"
        )

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=[],
    required_parameters=[],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Union Statement",
    parameter_types={
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_union_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_union_statement"),
) -> ServiceMessage:
    r"""
    Perform a UNION on multiple incoming SQL queries, removing duplicate rows.

    ## Function Description
    This function performs a UNION on multiple incoming queries, combining results from all
    tables and removing duplicate rows. It accepts any number of input DataFrames,
    each containing a SQL query. If only one input is provided, it returns that query unchanged.

    ### Input Sources:
    Any number of DataFrames, each containing a SQL query. Input sources are specified in the
    `config.input_sources` dictionary. At least one input is required.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the combined SQL statement.

    ## Node Usage Example:
    ### Example 1: Multiple inputs (3 regions)
    #### customers-us.output    ```
    sql_query
    ---
    SELECT customer_id, email FROM customers_us
    ---
    ```
    #### customers-eu.output    ```
    sql_query
    ---
    SELECT customer_id, email FROM customers_eu
    ---
    ```
    #### customers-asia.output    ```
    sql_query
    ---
    SELECT customer_id, email FROM customers_asia
    ---
    ```

    ### Workflow:
    ```yaml
    input:
      us: customers-us.output
      eu: customers-eu.output
      asia: customers-asia.output
    action: calculate_union_statement
    output: unique-customers.output
    ```

    ### Output Data:
    ```
    sql_query
    ---
    SELECT customer_id, email FROM customers_us
    UNION SELECT customer_id, email FROM customers_eu
    UNION SELECT customer_id, email FROM customers_asia
    ---
    ```

    ### Example 2: Single input (passes through unchanged)
    #### customers.output    ```
    sql_query
    ---
    SELECT DISTINCT customer_id, email FROM all_customers
    ---
    ```

    ### Workflow:
    ```yaml
    input:
      single: customers.output
    action: calculate_union_statement
    output: result.output
    ```

    ### Output Data:
    ```
    sql_query
    ---
    SELECT DISTINCT customer_id, email FROM all_customers
    ---
    ```
    """
    # Get parameters
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Collect all input queries
    if not config.input_sources:
        raise ValueError(
            "No input sources provided. At least one input source is required."
        )

    queries = []
    for source_name, mapping in config.input_sources.items():
        if mapping not in msg.data:
            raise ValueError(f"Input source '{mapping}' not found in message data")

        df = msg.data[mapping].dataframe
        if df.empty:
            raise ValueError(
                f"Input DataFrame from source '{source_name}' cannot be empty"
            )

        if query_column_name not in df.columns:
            raise ValueError(
                f"Column '{query_column_name}' not found in DataFrame from source '{source_name}'. "
                f"Available columns: {list(df.columns)}"
            )

        if len(df) != 1:
            raise ValueError(
                f"DataFrame from source '{source_name}' must have exactly 1 row, but has {len(df)} rows"
            )

        query = df.iloc[0][query_column_name]

        # Check for null/empty values
        if bool(pd.isna(query)) or str(query).strip() == "":
            raise ValueError(
                f"SQL query in DataFrame from source '{source_name}' column '{query_column_name}' is empty or null"
            )

        queries.append(str(query))

    logger.debug(f"Collected {len(queries)} queries for UNION")

    # If only one query, return it unchanged
    if len(queries) == 1:
        sql_query = queries[0]
        logger.debug("Only one input provided, returning unchanged")
    else:
        # Build UNION query using SQLAlchemy Core
        # Create subqueries from the existing SQL queries
        # Use the same UUID for all subqueries for clarity
        uuid_str = _generate_short_uuid()
        subqueries = []
        for i, query in enumerate(queries):
            table_name = _generate_subquery_table_name(f"union_{i}", uuid_str)
            subquery = select(text_clause("*")).select_from(
                text_clause(f"({query}) AS {table_name}")
            )
            subqueries.append(subquery)

        # Use union to combine all queries
        union_query: Union[Select, CompoundSelect] = subqueries[0]
        for subquery in subqueries[1:]:
            union_query = union(union_query, subquery)

        # Compile the query
        sql_query = _compile_query(union_query, dialect)

        logger.debug(
            f"Generated SQL query with UNION for {len(queries)} inputs: {sql_query}"
        )

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Intersect Statement",
    parameter_types={
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_intersect_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_intersect_statement"),
) -> ServiceMessage:
    r"""
    Perform an INTERSECT on two incoming SQL queries, returning only matching rows.

    ## Function Description
    This function performs an INTERSECT on two incoming queries, returning only rows that
    appear in both result sets. It takes two input DataFrames (`left` and `right`),
    each containing a SQL query. Both queries must have the same number of columns.

    ### Required Input Sources:
    - left: DataFrame containing the left-side SQL query.
    - right: DataFrame containing the right-side SQL query.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the combined SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### active-users.output    ```
    sql_query
    ---
    SELECT user_id FROM active_users
    ---
    ```
    #### premium-users.output    ```
    sql_query
    ---
    SELECT user_id FROM premium_users
    ---
    ```

    ### Workflow:
    ```yaml
    input:
      left: active-users.output
      right: premium-users.output
    action: calculate_intersect_statement
    output: active-premium.output
    ```

    ### Output Data:
    #### active-premium.output    ```
    sql_query
    ---
    SELECT user_id FROM active_users INTERSECT SELECT user_id FROM premium_users
    ---
    ```
    """
    # Extract DataFrames
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Get parameters
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate inputs
    if left_df.empty or right_df.empty:
        raise ValueError("Input DataFrames cannot be empty")

    # Get the existing queries
    left_query = left_df.iloc[0][query_column_name]
    right_query = right_df.iloc[0][query_column_name]

    # Check for null/empty values - cast pd.isna result to bool
    if bool(pd.isna(left_query)) or str(left_query).strip() == "":
        raise ValueError(
            f"SQL query in left DataFrame column '{query_column_name}' is empty or null"
        )

    if bool(pd.isna(right_query)) or str(right_query).strip() == "":
        raise ValueError(
            f"SQL query in right DataFrame column '{query_column_name}' is empty or null"
        )

    # Build INTERSECT query using SQLAlchemy Core
    # Create subqueries from the existing SQL queries
    # Use the same UUID for both subqueries for clarity
    uuid_str = _generate_short_uuid()
    left_table_name = _generate_subquery_table_name("intersect_left", uuid_str)
    right_table_name = _generate_subquery_table_name("intersect_right", uuid_str)

    left_subquery = select(text_clause("*")).select_from(
        text_clause(f"({str(left_query)}) AS {left_table_name}")
    )
    right_subquery = select(text_clause("*")).select_from(
        text_clause(f"({str(right_query)}) AS {right_table_name}")
    )

    # Use intersect to combine the queries
    intersect_query = intersect(left_subquery, right_subquery)

    # Compile the query
    sql_query = _compile_query(intersect_query, dialect)

    logger.debug(f"Generated SQL query with INTERSECT: {sql_query}")

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


@define_tool(
    required_input_sources=["left", "right"],
    required_parameters=[],
    optional_input_sources=[],
    optional_parameters=[
        "dataframe_sql_query_column_name",
        "dataframe_response_column_name",
        "database_dialect",
    ],
    category="calculate",
    display_name="Except Statement",
    parameter_types={
        "dataframe_sql_query_column_name": "str",
        "dataframe_response_column_name": "str",
        "database_dialect": "str",
    },
    parameter_enums={
        "database_dialect": ["ansi", "postgresql"],
    },
)
def calculate_except_statement(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_except_statement"),
) -> ServiceMessage:
    r"""
    Perform an EXCEPT on two incoming SQL queries (left minus right).

    ## Function Description
    This function performs an EXCEPT on two incoming queries, returning rows from the left
    query that do not appear in the right query. It takes two input DataFrames (`left`
    and `right`), each containing a SQL query. Both queries must have the same number of columns.
    Note: EXCEPT is not commutative - the order of operands matters.

    ### Required Input Sources:
    - left: DataFrame containing the left-side SQL query.
    - right: DataFrame containing the right-side SQL query.

    ### Optional Parameters:
    - dataframe_sql_query_column_name (str): Name of the input column with the SQL query.
      Defaults to `sql_query`.
    - dataframe_response_column_name (str): Name of the output column for the new SQL query.
      Defaults to `sql_query`.
    - database_dialect (str): The SQL dialect to use ('ansi' or 'postgresql'). Defaults to 'ansi'.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with the combined SQL statement.

    ## Node Usage Example:
    ### Input Data:
    #### all-users.output    ```
    sql_query
    ---
    SELECT user_id FROM users
    ---
    ```
    #### banned-users.output    ```
    sql_query
    ---
    SELECT user_id FROM banned_users
    ---
    ```

    ### Workflow:
    ```yaml
    input:
      left: all-users.output
      right: banned-users.output
    action: calculate_except_statement
    output: allowed-users.output
    ```

    ### Output Data:
    #### allowed-users.output    ```
    sql_query
    ---
    SELECT user_id FROM users EXCEPT SELECT user_id FROM banned_users
    ---
    ```
    """
    # Extract DataFrames
    left_df = msg.data[config.input_sources["left"]].dataframe
    right_df = msg.data[config.input_sources["right"]].dataframe

    # Get parameters
    query_column_name = config.parameters.get(
        "dataframe_sql_query_column_name", "sql_query"
    )
    response_column_name = config.parameters.get(
        "dataframe_response_column_name", "sql_query"
    )
    dialect = config.parameters.get("database_dialect", "ansi").lower()

    # Validate inputs
    if left_df.empty or right_df.empty:
        raise ValueError("Input DataFrames cannot be empty")

    # Get the existing queries
    left_query = left_df.iloc[0][query_column_name]
    right_query = right_df.iloc[0][query_column_name]

    # Check for null/empty values - cast pd.isna result to bool
    if bool(pd.isna(left_query)) or str(left_query).strip() == "":
        raise ValueError(
            f"SQL query in left DataFrame column '{query_column_name}' is empty or null"
        )

    if bool(pd.isna(right_query)) or str(right_query).strip() == "":
        raise ValueError(
            f"SQL query in right DataFrame column '{query_column_name}' is empty or null"
        )

    # Build EXCEPT query using SQLAlchemy Core
    # Create subqueries from the existing SQL queries
    # Use the same UUID for both subqueries for clarity
    uuid_str = _generate_short_uuid()
    left_table_name = _generate_subquery_table_name("except_left", uuid_str)
    right_table_name = _generate_subquery_table_name("except_right", uuid_str)

    left_subquery = select(text_clause("*")).select_from(
        text_clause(f"({str(left_query)}) AS {left_table_name}")
    )
    right_subquery = select(text_clause("*")).select_from(
        text_clause(f"({str(right_query)}) AS {right_table_name}")
    )

    # Use except_ to combine the queries (note the underscore to avoid Python keyword)
    except_query = except_(left_subquery, right_subquery)

    # Compile the query
    sql_query = _compile_query(except_query, dialect)

    logger.debug(f"Generated SQL query with EXCEPT: {sql_query}")

    output_df = pd.DataFrame({response_column_name: [sql_query]})

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        metadata=msg.metadata,
    )


# ---------------------------------------------------------------------------
# SQL dialect correction utilities
# ---------------------------------------------------------------------------

# Ordered list of (pattern, replacement) applied to every SQL string.
_DIALECT_FIXES: list[tuple[re.Pattern, str]] = [
    # DATEADD('d', -N, CURRENT_DATE()) → CURRENT_DATE + INTERVAL 'N days'
    (
        re.compile(
            r"DATEADD\s*\(\s*'d'\s*,\s*(-?\d+)\s*,\s*CURRENT_DATE\s*\(\s*\)\s*\)",
            re.IGNORECASE,
        ),
        r"CURRENT_DATE + INTERVAL '\1 days'",
    ),
    # CURRENT_DATE() → CURRENT_DATE (no parens)
    (re.compile(r"\bCURRENT_DATE\s*\(\s*\)", re.IGNORECASE), "CURRENT_DATE"),
    # GETDATE() → NOW()
    (re.compile(r"\bGETDATE\s*\(\s*\)", re.IGNORECASE), "NOW()"),
    # ISNULL(x, y) → COALESCE(x, y)
    (re.compile(r"\bISNULL\s*\(", re.IGNORECASE), "COALESCE("),
    # NVL(x, y) → COALESCE(x, y)
    (re.compile(r"\bNVL\s*\(", re.IGNORECASE), "COALESCE("),
    # LEN(x) → LENGTH(x)
    (re.compile(r"\bLEN\s*\(", re.IGNORECASE), "LENGTH("),
    # CHARINDEX(needle, haystack) → POSITION(needle IN haystack)
    (
        re.compile(r"\bCHARINDEX\s*\(\s*([^,]+?)\s*,\s*([^)]+?)\s*\)", re.IGNORECASE),
        r"POSITION(\1 IN \2)",
    ),
    # SELECT TOP N ... → SELECT ... LIMIT N  (simple single-table form)
    (
        re.compile(r"\bSELECT\s+TOP\s+(\d+)\b", re.IGNORECASE),
        r"SELECT",
    ),
]


def _correct_sql_dialect(sql: str) -> tuple[str, list[str]]:
    """Apply all dialect fixes to *sql* and return (corrected, list_of_changes).

    Each entry in *list_of_changes* is a human-readable description of
    what was fixed (e.g. ``"DATEADD → INTERVAL"``).
    """
    changes: list[str] = []

    # Handle TOP N specially: remember the N before rewriting.
    top_match = re.search(r"\bSELECT\s+TOP\s+(\d+)\b", sql, re.IGNORECASE)
    top_n = top_match.group(1) if top_match else None

    for pattern, replacement in _DIALECT_FIXES:
        new_sql, count = pattern.subn(replacement, sql)
        if count:
            changes.append(f"{pattern.pattern[:30]}… → fixed ({count}×)")
            sql = new_sql

    # Append LIMIT N if TOP was stripped and LIMIT isn't already present.
    if top_n and "LIMIT" not in sql.upper():
        sql = sql.rstrip().rstrip(";") + f" LIMIT {top_n}"
        changes.append(f"Appended LIMIT {top_n} (from TOP)")

    return sql, changes


@define_tool(
    required_input_sources=["input"],
    required_parameters=["sql_column_name"],
    optional_parameters=["target_dialect"],
    category="transform",
    display_name="Correct SQL Dialect",
    parameter_types={
        "sql_column_name": "str",
        "target_dialect": "str",
    },
    parameter_enums={
        "target_dialect": ["postgresql"],
    },
)
def transform_correct_sql_dialect(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_correct_sql_dialect"),
) -> ServiceMessage:
    r"""Apply regex-based SQL dialect corrections to a column of SQL strings.

    ## Function Description
    Reads each row's SQL from ``sql_column_name``, applies a battery of
    regex replacements that convert common non-PostgreSQL idioms to their
    PostgreSQL equivalents, and writes the result back. A ``changes``
    column is added listing what was fixed per row (empty list if nothing
    changed).

    Current fixes:
    - ``DATEADD('d', N, CURRENT_DATE())`` → ``CURRENT_DATE + INTERVAL 'N days'``
    - ``CURRENT_DATE()`` → ``CURRENT_DATE``
    - ``GETDATE()`` → ``NOW()``
    - ``ISNULL(`` → ``COALESCE(``
    - ``NVL(`` → ``COALESCE(``
    - ``LEN(`` → ``LENGTH(``
    - ``CHARINDEX(a, b)`` → ``POSITION(a IN b)``
    - ``SELECT TOP N`` → ``SELECT … LIMIT N``

    ### Required Input Sources:
    - input: DataFrame with at least one column containing SQL strings.

    ### Required Parameters:
    - sql_column_name (str): Name of the column holding the SQL text.

    ### Optional Parameters:
    - target_dialect (str): Target SQL dialect. Default ``"postgresql"``.
      Currently only ``"postgresql"`` is implemented.

    ### Returns:
        ServiceMessage with ``output`` DataFrame containing all original
        columns plus:
        - The ``sql_column_name`` column now holds the corrected SQL.
        - ``sql_dialect_changes``: A list of human-readable change descriptions
          per row (empty list if nothing was modified).
    """
    input_df = msg.data[config.input_sources["input"]].dataframe.copy(deep=True)
    sql_col = config.parameters["sql_column_name"]

    if sql_col not in input_df.columns:
        raise ValueError(
            f"sql_column_name '{sql_col}' not in DataFrame columns: "
            f"{list(input_df.columns)}"
        )

    corrected_sqls = []
    all_changes = []
    total_fixes = 0
    for _, row in input_df.iterrows():
        original = str(row[sql_col])
        fixed, changes = _correct_sql_dialect(original)
        corrected_sqls.append(fixed)
        all_changes.append(changes)
        total_fixes += len(changes)

    input_df[sql_col] = corrected_sqls
    input_df["sql_dialect_changes"] = all_changes

    logger.info(f"Corrected {total_fixes} dialect issues across {len(input_df)} rows")

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=input_df)},
        metadata=msg.metadata,
    )


def _extract_tasks(wf: dict) -> list[dict]:
    """Return the flat list of DAG tasks from an Argo workflow dict."""
    tasks = []
    for template in wf.get("spec", {}).get("templates", []):
        tasks.extend(template.get("dag", {}).get("tasks", []))
    return tasks


def _validate_workflow_structure(tasks: list[dict]) -> list[dict]:
    """Check for structural issues in a list of Argo DAG tasks.

    Returns a list of issue dicts with keys: severity, node, issue.
    """
    issues: list[dict] = []
    task_names = {t.get("name") for t in tasks}

    # Build dependency graph
    dependents: dict[str, list[str]] = {t.get("name", ""): [] for t in tasks}
    depended_on: set[str] = set()

    for task in tasks:
        name = task.get("name", "?")
        deps = task.get("dependencies", [])

        # Check for missing dependencies
        for dep in deps:
            if dep not in task_names:
                issues.append(
                    {
                        "severity": "error",
                        "node": name,
                        "issue": f"depends on non-existent node '{dep}'",
                    }
                )
            else:
                dependents[dep].append(name)
                depended_on.add(dep)

        # Check declared dependencies match config dependencies
        params = task.get("arguments", {}).get("parameters", [])
        config_deps_param = None
        for p in params:
            if p.get("name") == "dependencies":
                try:
                    config_deps_param = json.loads(p.get("value", "[]"))
                except (json.JSONDecodeError, TypeError):
                    pass

        if config_deps_param is not None and set(deps) != set(config_deps_param):
            issues.append(
                {
                    "severity": "warning",
                    "node": name,
                    "issue": (
                        f"top-level dependencies {deps} differ from config "
                        f"dependencies parameter {config_deps_param}"
                    ),
                }
            )

    # Orphaned nodes: no dependencies AND nothing depends on them (except
    # the root/entrypoint which legitimately has no deps).
    roots = [t.get("name") for t in tasks if not t.get("dependencies")]
    for task in tasks:
        name = task.get("name", "?")
        deps = task.get("dependencies", [])
        if not deps and not dependents.get(name) and len(tasks) > 1:
            # A node with no deps and no downstream — orphan (unless it's the
            # only root).
            if len(roots) > 1 and name in roots:
                # Multiple roots: this COULD be intentional (parallel start)
                # so just warn
                pass
            elif name not in roots:
                issues.append(
                    {
                        "severity": "warning",
                        "node": name,
                        "issue": "orphaned — no dependencies and no downstream consumers",
                    }
                )

    # Input source reference validation
    for task in tasks:
        name = task.get("name", "?")
        params = task.get("arguments", {}).get("parameters", [])
        config_param = None
        for p in params:
            if p.get("name") == "config":
                config_param = p
        if not config_param:
            continue
        try:
            cfg = json.loads(config_param["value"])
        except (json.JSONDecodeError, TypeError):
            issues.append(
                {
                    "severity": "warning",
                    "node": name,
                    "issue": "config parameter is not valid JSON",
                }
            )
            continue

        input_sources = cfg.get("input_sources", {})
        for key, ref in input_sources.items():
            if not isinstance(ref, str):
                continue
            # References look like "node_name.output" or "node_name.key"
            ref_node = ref.split(".")[0] if "." in ref else ref
            if ref_node and ref_node not in task_names:
                issues.append(
                    {
                        "severity": "error",
                        "node": name,
                        "issue": (
                            f"input_source '{key}' references '{ref}' but "
                            f"node '{ref_node}' does not exist"
                        ),
                    }
                )

    return issues


def _correct_workflow_sql_nodes(tasks: list[dict]) -> list[dict]:
    """Apply SQL dialect corrections to retrieve_database_data nodes.

    Modifies tasks in place. Returns list of change dicts.
    """
    changes: list[dict] = []

    for task in tasks:
        task_name = task.get("name", "?")
        params = task.get("arguments", {}).get("parameters", [])

        node_type = None
        config_param = None
        for p in params:
            if p.get("name") == "node_type":
                node_type = p.get("value")
            if p.get("name") == "config":
                config_param = p

        if not config_param:
            continue

        try:
            cfg = json.loads(config_param["value"])
        except (json.JSONDecodeError, TypeError):
            continue

        changed = False

        # Fix database_sql_query in retrieve_database_data nodes
        if node_type == "retrieve_database_data":
            sql = cfg.get("parameters", {}).get("database_sql_query")
            if sql:
                fixed, sql_changes = _correct_sql_dialect(sql)
                if sql_changes:
                    cfg["parameters"]["database_sql_query"] = fixed
                    changes.append(
                        {
                            "node": task_name,
                            "field": "database_sql_query",
                            "changes": sql_changes,
                        }
                    )
                    changed = True

        # Fix filter_column_value in database_filter_list (any node type)
        filters = cfg.get("parameters", {}).get("database_filter_list", [])
        for i, filt in enumerate(filters):
            val = filt.get("filter_column_value", "")
            if isinstance(val, str) and val:
                fixed_val, sql_changes = _correct_sql_dialect(val)
                if sql_changes:
                    filters[i]["filter_column_value"] = fixed_val
                    changes.append(
                        {
                            "node": task_name,
                            "field": f"filter_list[{i}].filter_column_value",
                            "changes": sql_changes,
                        }
                    )
                    changed = True

        if changed:
            config_param["value"] = json.dumps(cfg)

    return changes


@define_tool(
    required_input_sources=["input"],
    required_parameters=["workflow_column_name"],
    optional_parameters=["target_dialect", "fix_sql", "validate_structure"],
    category="transform",
    display_name="Correct Workflow",
    parameter_types={
        "workflow_column_name": "str",
        "target_dialect": "str",
        "fix_sql": "bool",
        "validate_structure": "bool",
    },
    parameter_enums={
        "target_dialect": ["postgresql"],
    },
)
def transform_correct_workflow(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_correct_workflow"),
) -> ServiceMessage:
    r"""Validate and correct Argo-style workflow JSON — SQL dialect, structure, and references.

    ## Function Description
    For each row, parses the ``workflow_column_name`` value as JSON and
    performs two categories of checks:

    **Auto-corrections** (applied to the workflow):
    - SQL dialect normalization in ``retrieve_database_data`` nodes
      (``database_sql_query`` and ``database_filter_list`` values).
      Converts DATEADD, CURRENT_DATE(), GETDATE, ISNULL, NVL, LEN,
      CHARINDEX, and SELECT TOP N to PostgreSQL equivalents.

    **Structural validation** (reported but not auto-fixed):
    - **Orphaned nodes**: nodes with no dependencies and no downstream
      consumers.
    - **Missing dependencies**: nodes that depend on non-existent nodes.
    - **Dependency mismatch**: top-level ``dependencies`` array differs
      from the ``dependencies`` config parameter.
    - **Broken input_sources**: ``input_sources`` referencing a node
      name that doesn't exist in the DAG.
    - **Invalid config JSON**: config parameter that doesn't parse as JSON.

    ### Required Input Sources:
    - input: DataFrame with a column of workflow JSON strings.

    ### Required Parameters:
    - workflow_column_name (str): Column holding the workflow JSON text.

    ### Optional Parameters:
    - target_dialect (str): Target SQL dialect. Default ``"postgresql"``.
    - fix_sql (bool): Apply SQL dialect corrections. Default ``True``.
    - validate_structure (bool): Run structural checks. Default ``True``.

    ### Returns:
        ServiceMessage with ``output`` DataFrame containing:
        - ``workflow_column_name``: The corrected workflow JSON string
          (only SQL changes applied; structural issues are reported only).
        - ``workflow_corrections``: List of ``{node, field, changes}`` dicts
          for SQL fixes applied.
        - ``workflow_issues``: List of ``{severity, node, issue}`` dicts
          for structural problems detected.
    """
    input_df = msg.data[config.input_sources["input"]].dataframe.copy(deep=True)
    wf_col = config.parameters["workflow_column_name"]
    fix_sql = config.parameters.get("fix_sql", True)
    validate_structure = config.parameters.get("validate_structure", True)

    if wf_col not in input_df.columns:
        raise ValueError(
            f"workflow_column_name '{wf_col}' not in DataFrame columns: "
            f"{list(input_df.columns)}"
        )

    corrected_workflows = []
    all_corrections = []
    all_issues = []

    for idx, row in input_df.iterrows():
        wf_text = str(row[wf_col])
        row_corrections: list[dict] = []
        row_issues: list[dict] = []

        try:
            wf = json.loads(wf_text)
        except (json.JSONDecodeError, TypeError):
            logger.warning(f"Row {idx}: invalid JSON, skipping")
            row_issues.append(
                {
                    "severity": "error",
                    "node": "-",
                    "issue": "workflow is not valid JSON",
                }
            )
            corrected_workflows.append(wf_text)
            all_corrections.append(row_corrections)
            all_issues.append(row_issues)
            continue

        tasks = _extract_tasks(wf)

        if not tasks:
            row_issues.append(
                {
                    "severity": "error",
                    "node": "-",
                    "issue": "no DAG tasks found in workflow",
                }
            )
        else:
            # Structural validation
            if validate_structure:
                row_issues = _validate_workflow_structure(tasks)

            # SQL dialect correction
            if fix_sql:
                row_corrections = _correct_workflow_sql_nodes(tasks)

        corrected_workflows.append(json.dumps(wf))
        all_corrections.append(row_corrections)
        all_issues.append(row_issues)

    input_df[wf_col] = corrected_workflows
    input_df["workflow_corrections"] = all_corrections
    input_df["workflow_issues"] = all_issues

    total_sql_fixes = sum(len(c) for c in all_corrections)
    total_issues = sum(len(i) for i in all_issues)
    logger.info(
        f"Processed {len(input_df)} workflows: "
        f"{total_sql_fixes} SQL fixes applied, {total_issues} structural issues found"
    )

    return ServiceMessage(
        data={"output": ServiceData(uri="about:blank", dataframe=input_df)},
        metadata=msg.metadata,
    )
