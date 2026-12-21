"""Test suite for SQL builder tools."""

# standard library
import re
import pytest
import pandas as pd

# local
from common_core.tools import calculate_sql_tools
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)


def assert_sql_fuzzy_match(
    actual: str, expected: str, match_uuids: bool = False
) -> None:
    """
    Assert that two SQL queries match, ignoring UUID differences in table aliases.

    Args:
        actual: The actual SQL query generated.
        expected: The expected SQL query pattern.
        match_uuids: If False (default), ignores UUID differences in table names.
                     If True, requires exact UUID matches (useful for joins with shared UUIDs).

    The function normalizes whitespace and optionally ignores UUIDs in table aliases
    like 't_where_XD728FA0', treating them as wildcards that match any 8-character UUID.
    For joins, it ensures that table aliases with the same base name share the same UUID.
    """
    # Normalize whitespace for comparison
    actual_normalized = re.sub(r"\s+", " ", actual.strip())
    expected_normalized = re.sub(r"\s+", " ", expected.strip())

    if match_uuids:
        # Exact match required
        assert actual_normalized == expected_normalized, (
            f"\nSQL queries do not match:\n"
            f"Expected: {expected_normalized}\n"
            f"Actual:   {actual_normalized}"
        )
    else:
        # Build pattern that handles shared UUIDs in joins
        # First, identify all unique table patterns in expected
        table_pattern = r"t_(\w+)_([A-Fa-f0-9]{8})"
        expected_tables = re.findall(table_pattern, expected_normalized)

        # Group tables by their UUID to identify which should share the same UUID
        uuid_groups: dict[str, list[str]] = {}
        for name, uuid in expected_tables:
            if uuid not in uuid_groups:
                uuid_groups[uuid] = []
            uuid_groups[uuid].append(name)

        # Create the pattern
        pattern = re.escape(expected_normalized)

        # For each UUID group, replace all occurrences with a capture group
        for i, (uuid, names) in enumerate(uuid_groups.items()):
            # Replace the first occurrence with a capture group
            first_replacement = True
            for name in names:
                old_pattern = re.escape(f"t_{name}_{uuid}")
                if first_replacement:
                    # First occurrence captures the UUID
                    new_pattern = f"t_{name}_([A-Fa-f0-9]{{8}})"
                    first_replacement = False
                else:
                    # Subsequent occurrences reference the captured UUID
                    new_pattern = f"t_{name}_\\{i + 1}"
                pattern = pattern.replace(old_pattern, new_pattern)

        # Check if the actual SQL matches the pattern
        if not re.fullmatch(pattern, actual_normalized):
            # For better error messages, show what didn't match
            assert False, (
                f"\nSQL queries do not match (ignoring UUIDs):\n"
                f"Expected pattern: {expected_normalized}\n"
                f"Actual:          {actual_normalized}\n"
                f"Pattern:         {pattern}"
            )


class TestCalculateSelectStatement:
    """Tests for calculate_select_statement tool."""

    def test_basic(self):
        """Test basic SELECT statement generation."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "customers",
                "database_column_names_list": [
                    "customer_id",
                    "name",
                    "email",
                    "city",
                    "status",
                ],
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        assert "output" in result.data
        df = result.data["output"].dataframe
        assert len(df) == 1
        assert "sql_query" in df.columns
        assert (
            df.iloc[0]["sql_query"]
            == "SELECT customer_id, name, email, city, status \nFROM public.customers"
        )

    def test_custom_output_column(self):
        """Test SELECT with custom output column name."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "orders",
                "database_column_names_list": ["order_id", "total"],
                "dataframe_response_column_name": "my_query",
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        df = result.data["output"].dataframe
        assert "my_query" in df.columns
        assert "sql_query" not in df.columns
        assert_sql_fuzzy_match(
            df.iloc[0]["my_query"], "SELECT order_id, total \nFROM public.orders"
        )

    def test_missing_table_name(self):
        """Test SELECT with missing table name."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_column_names_list": ["col1", "col2"],
            }
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_select_statement(msg, config)

        assert "Missing required parameter: database_table_name" in str(exc_info.value)

    def test_missing_columns(self):
        """Test SELECT with missing column list generates SELECT *."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "customers",
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        df = result.data["output"].dataframe
        assert len(df) == 1
        assert "sql_query" in df.columns
        # The query should use * without quotes
        assert_sql_fuzzy_match(
            df.iloc[0]["sql_query"], "SELECT * \nFROM public.customers"
        )

    def test_empty_columns(self):
        """Test SELECT with empty column list generates SELECT *."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "customers",
                "database_column_names_list": [],
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        df = result.data["output"].dataframe
        assert len(df) == 1
        assert "sql_query" in df.columns
        # The query should use * without quotes
        assert_sql_fuzzy_match(
            df.iloc[0]["sql_query"], "SELECT * \nFROM public.customers"
        )

    def test_invalid_columns_type(self):
        """Test SELECT with invalid column list type."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "customers",
                "database_column_names_list": "not_a_list",
            }
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_select_statement(msg, config)

        assert "database_column_names_list must be a list if provided" in str(
            exc_info.value
        )

    def test_with_limit(self):
        """Test SELECT statement with LIMIT clause."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "inventory",
                "database_table_name": "products",
                "database_column_names_list": ["product_id", "name", "price"],
                "database_limit": 10,
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        df = result.data["output"].dataframe
        assert len(df) == 1
        assert "sql_query" in df.columns
        assert (
            df.iloc[0]["sql_query"]
            == "SELECT product_id, name, price \nFROM inventory.products\n LIMIT 10"
        )

    def test_with_zero_limit(self):
        """Test SELECT statement with zero limit (should raise error)."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "inventory",
                "database_table_name": "products",
                "database_column_names_list": ["product_id", "name"],
                "database_limit": 0,
            }
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_select_statement(msg, config)

        assert "database_limit must be a positive integer" in str(exc_info.value)

    def test_with_negative_limit(self):
        """Test SELECT statement with negative limit (should raise error)."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "inventory",
                "database_table_name": "products",
                "database_column_names_list": ["product_id", "name"],
                "database_limit": -5,
            }
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_select_statement(msg, config)

        assert "database_limit must be a positive integer" in str(exc_info.value)

    def test_with_non_integer_limit(self):
        """Test SELECT statement with non-integer limit (should raise error)."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "inventory",
                "database_table_name": "products",
                "database_column_names_list": ["product_id", "name"],
                "database_limit": "10",
            }
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_select_statement(msg, config)

        assert "database_limit must be a positive integer" in str(exc_info.value)

    def test_with_limit_postgresql(self):
        """Test SELECT statement with LIMIT clause using PostgreSQL dialect."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "sales",
                "database_table_name": "orders",
                "database_column_names_list": ["order_id", "customer_id", "total"],
                "database_limit": 50,
                "database_dialect": "postgresql",
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        df = result.data["output"].dataframe
        assert len(df) == 1
        assert (
            df.iloc[0]["sql_query"]
            == "SELECT order_id, customer_id, total \nFROM sales.orders \n LIMIT 50"
        )

    def test_select_star_with_limit(self):
        """Test SELECT * with LIMIT clause."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "users",
                "database_limit": 25,
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        df = result.data["output"].dataframe
        assert len(df) == 1
        assert "sql_query" in df.columns
        # Verify * is used without quotes and LIMIT is applied
        assert_sql_fuzzy_match(
            df.iloc[0]["sql_query"], "SELECT * \nFROM public.users\n LIMIT 25"
        )

    def test_missing_schema(self):
        """Test SELECT with missing schema parameter."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_table_name": "customers",
                "database_column_names_list": ["customer_id", "name"],
            }
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_select_statement(msg, config)

        assert "Missing required parameter: database_schema" in str(exc_info.value)

    def test_with_different_schemas(self):
        """Test SELECT with different schema names."""
        msg = ServiceMessage()

        # Test with 'public' schema
        config1 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "users",
                "database_column_names_list": ["user_id", "username"],
            }
        )
        result1 = calculate_sql_tools.calculate_select_statement(msg, config1)
        df1 = result1.data["output"].dataframe
        assert (
            df1.iloc[0]["sql_query"] == "SELECT user_id, username \nFROM public.users"
        )

        # Test with 'analytics' schema
        config2 = ServiceConfig(
            parameters={
                "database_schema": "analytics",
                "database_table_name": "events",
                "database_column_names_list": ["event_id", "timestamp"],
            }
        )
        result2 = calculate_sql_tools.calculate_select_statement(msg, config2)
        df2 = result2.data["output"].dataframe
        assert (
            df2.iloc[0]["sql_query"]
            == "SELECT event_id, timestamp \nFROM analytics.events"
        )

        # Test with special characters in schema name (should be properly quoted)
        config3 = ServiceConfig(
            parameters={
                "database_schema": "user-data",
                "database_table_name": "profiles",
                "database_column_names_list": ["id", "name"],
            }
        )
        result3 = calculate_sql_tools.calculate_select_statement(msg, config3)
        df3 = result3.data["output"].dataframe
        assert df3.iloc[0]["sql_query"] == 'SELECT id, name \nFROM "user-data".profiles'

    def test_schema_with_postgresql_dialect(self):
        """Test SELECT with schema using PostgreSQL dialect."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "reporting",
                "database_table_name": "metrics",
                "database_column_names_list": ["metric_id", "value", "timestamp"],
                "database_dialect": "postgresql",
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)
        df = result.data["output"].dataframe

        assert (
            df.iloc[0]["sql_query"]
            == "SELECT metric_id, value, timestamp \nFROM reporting.metrics"
        )


class TestCalculateWhereClause:
    """Tests for calculate_where_clause tool."""

    def test_basic(self):
        """Test basic WHERE clause addition."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, name, city FROM customers"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "city = 'New York'",
            },
        )

        result = calculate_sql_tools.calculate_where_clause(msg, config)

        df = result.data["output"].dataframe
        expected = """SELECT *
        FROM (SELECT customer_id, name, city FROM customers) AS t_where_12345678
        WHERE city = 'New York'"""
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_complex_condition(self):
        """Test WHERE clause with complex condition."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM orders"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "total > 1000 AND status = 'active' OR priority = 'high'",
            },
        )

        result = calculate_sql_tools.calculate_where_clause(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT * FROM orders) AS t_where_12345678 \n"
            "WHERE total > 1000 AND status = 'active' OR priority = 'high'"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_chained(self):
        """Test chaining multiple filters."""
        # First filter
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM customers"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "city = 'New York'",
            },
        )

        result1 = calculate_sql_tools.calculate_where_clause(msg, config)

        # Second filter on the result
        msg2 = ServiceMessage(data={"input": result1.data["output"]})
        config2 = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "status = 'active'",
            },
        )

        result2 = calculate_sql_tools.calculate_where_clause(msg2, config2)

        df = result2.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT * \nFROM (SELECT * FROM customers) AS t_where_12345678 \n"
            "WHERE city = 'New York') AS t_where_87654321 \nWHERE status = 'active'"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_missing_input(self):
        """Test filter without input source."""
        msg = ServiceMessage()
        config = ServiceConfig(
            input_sources={},
            parameters={
                "dataframe_formula": "city = 'New York'",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_where_clause(msg, config)

        assert "Missing required input source: input" in str(exc_info.value)

    def test_wrong_column_name(self):
        """Test filter with wrong SQL query column name."""
        input_df = pd.DataFrame({"wrong_column": ["SELECT * FROM customers"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "city = 'New York'",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_where_clause(msg, config)

        assert "Column 'sql_query' not found" in str(exc_info.value)

    def test_empty_dataframe(self):
        """Test filter with empty input DataFrame."""
        input_df = pd.DataFrame({"sql_query": []})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "city = 'New York'",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_where_clause(msg, config)

        assert "Input DataFrame must have exactly 1 row, but has 0 rows" in str(
            exc_info.value
        )

    def test_null_query(self):
        """Test filter with null SQL query."""
        input_df = pd.DataFrame({"sql_query": [None]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "city = 'New York'",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_where_clause(msg, config)

        assert "SQL query in column 'sql_query' is empty or null" in str(exc_info.value)

    def test_with_quotes(self):
        """Test filter with special character handling using quotes."""
        input_df = pd.DataFrame(
            {"sql_query": ['SELECT "Name", "Status" FROM "Customers"']}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "\"Status\" = 'Active'",
            },
        )

        result = calculate_sql_tools.calculate_where_clause(msg, config)

        df = result.data["output"].dataframe
        expected = """SELECT *
        FROM (SELECT "Name", "Status" FROM "Customers") AS t_where_12345678
        WHERE "Status" = \'Active\'"""
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)


class TestCalculateOrderByClause:
    """Tests for calculate_order_by_clause tool."""

    def test_basic_single_column_asc(self):
        """Test basic ORDER BY with single column ascending."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT product_id, name, price FROM products"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price"],
            },
        )

        result = calculate_sql_tools.calculate_order_by_clause(msg, config)

        df = result.data["output"].dataframe
        expected = """SELECT *
        FROM (SELECT product_id, name, price FROM products) AS t_order_by_12345678 ORDER BY price"""
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_single_column_desc(self):
        """Test ORDER BY with single column descending."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, name, created_date FROM customers"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["created_date"],
                "dataframe_order_by_directions_list": ["DESC"],
            },
        )

        result = calculate_sql_tools.calculate_order_by_clause(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT customer_id, name, created_date FROM customers) AS t_order_by_12345678 "
            "ORDER BY created_date DESC"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_multiple_columns_mixed_directions(self):
        """Test ORDER BY with multiple columns and mixed sort directions."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT order_id, customer_id, total, status FROM orders"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["total", "customer_id", "order_id"],
                "dataframe_order_by_directions_list": ["DESC", "ASC", "DESC"],
            },
        )

        result = calculate_sql_tools.calculate_order_by_clause(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT order_id, customer_id, total, status FROM orders) AS t_order_by_12345678 "
            "ORDER BY total DESC, customer_id, order_id DESC"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_partial_directions_list(self):
        """Test ORDER BY when directions list is shorter than columns list."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM products"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["category", "price", "name"],
                "dataframe_order_by_directions_list": [
                    "DESC"
                ],  # Only one direction specified
            },
        )

        result = calculate_sql_tools.calculate_order_by_clause(msg, config)

        df = result.data["output"].dataframe
        # First column gets DESC, others default to ASC
        expected = "SELECT * \nFROM (SELECT * FROM products) AS t_order_by_12345678 ORDER BY category DESC, price, name"
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_custom_column_names(self):
        """Test ORDER BY with custom input/output column names."""
        input_df = pd.DataFrame({"my_query": ["SELECT user_id, username FROM users"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["username"],
                "dataframe_sql_query_column_name": "my_query",
                "dataframe_response_column_name": "result_query",
            },
        )

        result = calculate_sql_tools.calculate_order_by_clause(msg, config)

        df = result.data["output"].dataframe
        assert "result_query" in df.columns
        assert "sql_query" not in df.columns
        expected = "SELECT * \nFROM (SELECT user_id, username FROM users) AS t_order_by_12345678 ORDER BY username"
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_chained_with_where(self):
        """Test ORDER BY chained after WHERE clause."""
        # First apply WHERE
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM products"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        where_config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "price > 100",
            },
        )
        where_result = calculate_sql_tools.calculate_where_clause(msg, where_config)

        # Then apply ORDER BY
        order_msg = ServiceMessage(
            data={
                "filtered": ServiceData(
                    uri="", dataframe=where_result.data["output"].dataframe
                )
            }
        )
        order_config = ServiceConfig(
            input_sources={"input": "filtered"},
            parameters={
                "dataframe_order_by_columns_list": ["price", "name"],
                "dataframe_order_by_directions_list": ["DESC", "ASC"],
            },
        )
        order_result = calculate_sql_tools.calculate_order_by_clause(
            order_msg, order_config
        )

        df = order_result.data["output"].dataframe
        # FIXME: The nested FROM clauses should have different aliases to avoid collision and be valid SQL
        expected = """SELECT *
        FROM (SELECT *
        FROM (SELECT * FROM products) AS t_where_00000001
        WHERE price > 100) AS t_order_by_00000002
        ORDER BY price DESC, name"""
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_postgresql_dialect(self):
        """Test ORDER BY with PostgreSQL dialect for proper quoting."""
        input_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT "OrderId", "CustomerId", "TotalAmount" FROM "Orders"'
                ]
            }
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["TotalAmount", "OrderId"],
                "dataframe_order_by_directions_list": ["DESC", "ASC"],
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_order_by_clause(msg, config)

        df = result.data["output"].dataframe
        expected = (
            'SELECT * \nFROM (SELECT "OrderId", "CustomerId", "TotalAmount" FROM "Orders") AS t_order_by_12345678 '
            'ORDER BY "TotalAmount" DESC, "OrderId"'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_columns_with_underscores(self):
        """Test ORDER BY with columns containing underscores."""
        input_df = pd.DataFrame(
            {
                "sql_query": [
                    "SELECT user_id, first_name, last_name, created_at FROM users"
                ]
            }
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["created_at", "last_name"],
                "dataframe_order_by_directions_list": ["DESC", "ASC"],
            },
        )

        result = calculate_sql_tools.calculate_order_by_clause(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT user_id, first_name, last_name, created_at FROM users) AS t_order_by_00000001 "
            "ORDER BY created_at DESC, last_name"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_missing_input_source(self):
        """Test ORDER BY with missing input source."""
        msg = ServiceMessage()
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price"],
            },
        )

        with pytest.raises(KeyError):
            calculate_sql_tools.calculate_order_by_clause(msg, config)

    def test_missing_order_by_columns(self):
        """Test ORDER BY with missing required columns parameter."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM products"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        assert "Missing required parameter: dataframe_order_by_columns_list" in str(
            exc_info.value
        )

    def test_empty_order_by_columns(self):
        """Test ORDER BY with empty columns list."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM products"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": [],
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        # Note: Empty list is caught by "if not order_by_columns" check
        assert "dataframe_order_by_columns_list is required but not provided" in str(
            exc_info.value
        )

    def test_invalid_order_by_columns_type(self):
        """Test ORDER BY with non-list columns parameter."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM products"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": "price",  # String instead of list
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        assert "dataframe_order_by_columns_list must be a list" in str(exc_info.value)

    def test_invalid_direction(self):
        """Test ORDER BY with invalid sort direction."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM products"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price"],
                "dataframe_order_by_directions_list": [
                    "ASCENDING"
                ],  # Invalid direction
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        assert "Invalid sort direction 'ASCENDING'. Must be 'ASC' or 'DESC'" in str(
            exc_info.value
        )

    def test_invalid_directions_type(self):
        """Test ORDER BY with non-list directions parameter."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM products"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price"],
                "dataframe_order_by_directions_list": "DESC",  # String instead of list
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        assert "dataframe_order_by_directions_list must be a list if provided" in str(
            exc_info.value
        )

    def test_empty_input_dataframe(self):
        """Test ORDER BY with empty input DataFrame."""
        input_df = pd.DataFrame()
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price"],
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        assert "Column 'sql_query' not found in input DataFrame" in str(exc_info.value)

    def test_null_query_in_input(self):
        """Test ORDER BY with null query in input DataFrame."""
        input_df = pd.DataFrame({"sql_query": [None]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price"],
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        assert "SQL query in column 'sql_query' is empty or null" in str(exc_info.value)

    def test_empty_string_query_in_input(self):
        """Test ORDER BY with empty string query in input DataFrame."""
        input_df = pd.DataFrame({"sql_query": ["   "]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price"],
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        assert "SQL query in column 'sql_query' is empty or null" in str(exc_info.value)

    def test_multiple_rows_in_input(self):
        """Test ORDER BY with multiple rows in input DataFrame."""
        input_df = pd.DataFrame(
            {
                "sql_query": [
                    "SELECT * FROM products",
                    "SELECT * FROM customers",
                ]
            }
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price"],
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_order_by_clause(msg, config)

        assert "Input DataFrame must have exactly 1 row, but has 2 rows" in str(
            exc_info.value
        )

    def test_case_insensitive_directions(self):
        """Test ORDER BY accepts directions in any case."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM products"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_order_by_columns_list": ["price", "name"],
                "dataframe_order_by_directions_list": ["desc", "asc"],  # Lowercase
            },
        )

        result = calculate_sql_tools.calculate_order_by_clause(msg, config)

        df = result.data["output"].dataframe
        expected = "SELECT * \nFROM (SELECT * FROM products) AS t_order_by_00000001 ORDER BY price DESC, name"
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)


class TestCalculateComputedColumn:
    """Tests for calculate_computed_column tool."""

    def test_basic(self):
        """Test basic calculated column addition."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT order_id, price, quantity FROM sales"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_column_name": "total_price",
                "dataframe_formula": "price * quantity",
            },
        )

        result = calculate_sql_tools.calculate_computed_column(msg, config)

        df = result.data["output"].dataframe
        expected = """SELECT *, price * quantity AS total_price
        FROM (SELECT order_id, price, quantity FROM sales) AS t_computed_12345678"""
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_string_concat(self):
        """Test calculated column with string concatenation."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT first_name, last_name FROM users"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_column_name": "full_name",
                "dataframe_formula": "CONCAT(first_name, ' ', last_name)",
            },
        )

        result = calculate_sql_tools.calculate_computed_column(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT *, CONCAT(first_name, ' ', last_name) AS full_name \n"
            "FROM (SELECT first_name, last_name FROM users) AS t_computed_12345678"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_missing_column_name(self):
        """Test apply with missing column name."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM customers"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "city = 'New York'",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_computed_column(msg, config)

        assert "Missing required parameter: dataframe_column_name" in str(
            exc_info.value
        )

    def test_missing_formula(self):
        """Test apply with missing formula."""
        input_df = pd.DataFrame({"sql_query": ["SELECT * FROM customers"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_column_name": "calculated",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_computed_column(msg, config)

        assert "Missing required parameter: dataframe_formula" in str(exc_info.value)


class TestCalculateGroupByStatement:
    """Tests for calculate_group_by_statement tool."""

    def test_basic(self):
        """Test basic GROUP BY with single aggregation."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT city, order_id, total FROM orders"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["city"],
                "dataframe_aggregation_functions_dict": {"total": "SUM"},
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            'SELECT city, SUM(total) AS "total_SUM" \n'
            "FROM (SELECT city, order_id, total FROM orders) AS t_group_by_12345678 GROUP BY city"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_multiple_functions(self):
        """Test GROUP BY with multiple aggregation functions."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT department, salary FROM employees"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["department"],
                "dataframe_aggregation_functions_dict": {
                    "avg_salary": "AVG(salary)",
                    "max_salary": "MAX(salary)",
                    "min_salary": "MIN(salary)",
                    "total_count": "COUNT(*)",
                },
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT department, AVG(salary) AS avg_salary, MAX(salary) AS max_salary, "
            "MIN(salary) AS min_salary, COUNT(*) AS total_count \n"
            "FROM (SELECT department, salary FROM employees) AS t_group_by_12345678 GROUP BY department"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_multiple_groupby(self):
        """Test GROUP BY with multiple columns."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT country, city, sales FROM data"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["country", "city"],
                "dataframe_aggregation_functions_dict": {"total_sales": "SUM(sales)"},
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT country, city, SUM(sales) AS total_sales \n"
            "FROM (SELECT country, city, sales FROM data) AS t_group_by_12345678 GROUP BY country, city"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_invalid_function(self):
        """Test GROUP BY with invalid aggregation function."""
        input_df = pd.DataFrame({"sql_query": ["SELECT city, total FROM orders"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["city"],
                "dataframe_aggregation_functions_dict": {"total": "INVALID_FUNC"},
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_group_by_statement(msg, config)

        assert "Invalid aggregation function" in str(exc_info.value)

    def test_missing_groupby(self):
        """Test aggregate with missing group by columns."""
        input_df = pd.DataFrame({"sql_query": ["SELECT city, total FROM orders"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_aggregation_functions_dict": {"total": "SUM"},
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_group_by_statement(msg, config)

        assert "Missing required parameter: dataframe_groupby_column_names_list" in str(
            exc_info.value
        )

    def test_invalid_dict_type(self):
        """Test aggregate with invalid aggregations dict type."""
        input_df = pd.DataFrame({"sql_query": ["SELECT city, total FROM orders"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["city"],
                "dataframe_aggregation_functions_dict": "not_a_dict",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_group_by_statement(msg, config)

        assert "dataframe_aggregation_functions_dict must be a dictionary" in str(
            exc_info.value
        )

    def test_count_distinct(self):
        """Test COUNT(DISTINCT ...) aggregation."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT department, user_id, project_id FROM assignments"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["department"],
                "dataframe_aggregation_functions_dict": {
                    "unique_users": "COUNT(DISTINCT user_id)",
                    "unique_projects": "COUNT(DISTINCT project_id)",
                    "total_assignments": "COUNT(*)",
                },
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT department, COUNT(DISTINCT user_id) AS unique_users, "
            "COUNT(DISTINCT project_id) AS unique_projects, COUNT(*) AS total_assignments \n"
            "FROM (SELECT department, user_id, project_id FROM assignments) AS t_group_by_00000001 "
            "GROUP BY department"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_sum_distinct(self):
        """Test SUM(DISTINCT ...) aggregation."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT category, product_id, price FROM sales"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["category"],
                "dataframe_aggregation_functions_dict": {
                    "unique_price_sum": "SUM(DISTINCT price)",
                    "total_price_sum": "SUM(price)",
                },
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT category, SUM(DISTINCT price) AS unique_price_sum, "
            "SUM(price) AS total_price_sum \n"
            "FROM (SELECT category, product_id, price FROM sales) AS t_group_by_00000001 "
            "GROUP BY category"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_avg_distinct(self):
        """Test AVG(DISTINCT ...) aggregation."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT team, player_id, score FROM game_scores"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["team"],
                "dataframe_aggregation_functions_dict": {
                    "avg_unique_scores": "AVG(DISTINCT score)",
                    "max_score": "MAX(score)",
                    "min_score": "MIN(score)",
                },
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT team, AVG(DISTINCT score) AS avg_unique_scores, "
            "MAX(score) AS max_score, MIN(score) AS min_score \n"
            "FROM (SELECT team, player_id, score FROM game_scores) AS t_group_by_00000001 "
            "GROUP BY team"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_nested_functions(self):
        """Test nested functions in aggregation."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT department, salary, bonus FROM employees"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["department"],
                "dataframe_aggregation_functions_dict": {
                    "total_compensation": "SUM(salary + bonus)",
                    "avg_abs_bonus": "AVG(ABS(bonus))",
                    "max_ratio": "MAX(bonus / salary)",
                },
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT department, SUM(salary + bonus) AS total_compensation, "
            "AVG(ABS(bonus)) AS avg_abs_bonus, MAX(bonus / salary) AS max_ratio \n"
            "FROM (SELECT department, salary, bonus FROM employees) AS t_group_by_00000001 "
            "GROUP BY department"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_count_all(self):
        """Test COUNT(ALL ...) aggregation."""
        input_df = pd.DataFrame(
            {"sql_query": ["SELECT region, store_id, sales FROM stores"]}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["region"],
                "dataframe_aggregation_functions_dict": {
                    "all_stores": "COUNT(ALL store_id)",
                    "distinct_stores": "COUNT(DISTINCT store_id)",
                },
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT region, COUNT(ALL store_id) AS all_stores, "
            "COUNT(DISTINCT store_id) AS distinct_stores \n"
            "FROM (SELECT region, store_id, sales FROM stores) AS t_group_by_00000001 "
            "GROUP BY region"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_nested_subquery_with_existing_alias(self):
        """Test that nested subqueries with existing 't' alias don't conflict."""
        # Input query already has a subquery with alias 't'
        input_df = pd.DataFrame(
            {
                "sql_query": [
                    "SELECT *, price * quantity AS total_price "
                    "FROM (SELECT region, customer_id, price, quantity FROM sales) AS t_computed_00000001"
                ]
            }
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["region"],
                "dataframe_aggregation_functions_dict": {
                    "total_sales": "SUM(total_price)",
                    "unique_customers": "COUNT(DISTINCT customer_id)",
                    "avg_price": "AVG(price)",
                },
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)

        df = result.data["output"].dataframe
        # Should use 'aggregate_subquery' as outer alias to avoid conflict with inner 't'
        expected = (
            "SELECT region, SUM(total_price) AS total_sales, "
            "COUNT(DISTINCT customer_id) AS unique_customers, AVG(price) AS avg_price \n"
            "FROM (SELECT *, price * quantity AS total_price "
            "FROM (SELECT region, customer_id, price, quantity FROM sales) AS t_computed_00000001) "
            "AS t_group_by_00000002 "
            "GROUP BY region"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)


class TestCalculateInnerJoinStatement:
    """Tests for calculate_inner_join_statement tool."""

    def test_basic(self):
        """Test basic INNER JOIN operation."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, name FROM customers"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, order_id, total FROM orders"]}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["customer_id"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )

        result = calculate_sql_tools.calculate_inner_join_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT customer_id, name FROM customers) AS t_inner_left_12345678 "
            "JOIN (SELECT customer_id, order_id, total FROM orders) AS t_inner_right_12345678 "
            "ON t_inner_left_12345678.customer_id = t_inner_right_12345678.customer_id"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_multiple_keys(self):
        """Test INNER JOIN with multiple join keys."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT country, city, sales FROM sales_data"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT country, city, population FROM city_data"]}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["country", "city"],
                "dataframe_right_on_list": ["country", "city"],
            },
        )

        result = calculate_sql_tools.calculate_inner_join_statement(msg, config)

        df = result.data["output"].dataframe
        expected = """SELECT *
        FROM (SELECT country, city, sales FROM sales_data) AS t_inner_left_12345678
        JOIN (SELECT country, city, population FROM city_data) AS t_inner_right_12345678
        ON t_inner_left_12345678.country = t_inner_right_12345678.country
        AND t_inner_left_12345678.city = t_inner_right_12345678.city"""
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    # Note: test_invalid_type doesn't apply to specific join functions since they don't accept join_type parameter

    def test_missing_input(self):
        """Test INNER JOIN with missing input source."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM customers"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left"},
            parameters={
                "dataframe_left_on_list": ["customer_id"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_inner_join_statement(msg, config)

        assert "Missing required input source: right" in str(exc_info.value)

    def test_mismatched_keys(self):
        """Test INNER JOIN with mismatched number of join keys."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM customers"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM orders"]})
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["customer_id", "region"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )

        # Should raise an error for mismatched key lengths
        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_inner_join_statement(msg, config)

        assert "Join key lists must have same length" in str(exc_info.value)

    def test_missing_left_input(self):
        """Test join with missing left input."""
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM orders"]})
        msg = ServiceMessage(
            data={
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"right": "right"},
            parameters={
                "dataframe_left_on_list": ["customer_id"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_inner_join_statement(msg, config)

        assert "Missing required input source: left" in str(exc_info.value)

    def test_missing_right_input(self):
        """Test join with missing right input."""
        pass  # Will be implemented with proper handling

    def test_missing_join_keys(self):
        """Test join with missing join keys."""
        pass  # Will be implemented with proper handling

    def test_empty_join_keys(self):
        """Test join with empty join keys list."""
        pass  # Will be implemented with proper handling

    def test_mismatched_key_counts(self):
        """Test join with different number of keys in left and right."""
        pass  # Will be implemented with proper handling

    def test_empty_dataframes(self):
        """Test join with empty DataFrames."""
        pass  # Will be implemented with proper handling

    def test_multiple_rows(self):
        """Test join with DataFrames containing multiple rows."""
        pass  # Will be implemented with proper handling

    def test_null_sql_query(self):
        """Test join with null SQL query."""
        pass  # Will be implemented with proper handling

    def test_empty_sql_query(self):
        """Test join with empty SQL query."""
        pass  # Will be implemented with proper handling

    def test_whitespace_only_query(self):
        """Test join with whitespace-only SQL query."""
        pass  # Will be implemented with proper handling

    def test_invalid_parameter_type(self):
        """Test join with invalid parameter types."""
        pass  # Will be implemented with proper handling


class TestCalculateLeftJoinStatement:
    """Tests for calculate_left_join_statement tool."""

    def test_basic(self):
        """Test basic LEFT JOIN operation."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, name FROM customers"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, order_id, total FROM orders"]}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["customer_id"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )

        result = calculate_sql_tools.calculate_left_join_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT customer_id, name FROM customers) AS t_left_left_12345678 "
            "LEFT OUTER JOIN (SELECT customer_id, order_id, total FROM orders) AS t_left_right_12345678 "
            "ON t_left_left_12345678.customer_id = t_left_right_12345678.customer_id"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)


class TestCalculateRightJoinStatement:
    """Tests for calculate_right_join_statement tool."""

    def test_basic(self):
        """Test basic RIGHT JOIN operation."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, name FROM customers"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, order_id, total FROM orders"]}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["customer_id"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )

        result = calculate_sql_tools.calculate_right_join_statement(msg, config)

        df = result.data["output"].dataframe
        # RIGHT JOIN is now implemented as LEFT OUTER JOIN with swapped tables
        expected = (
            "SELECT * \nFROM (SELECT customer_id, order_id, total FROM orders) AS t_right_left_00000001 "
            "LEFT OUTER JOIN (SELECT customer_id, name FROM customers) AS t_right_right_00000001 "
            "ON t_right_left_00000001.customer_id = t_right_right_00000001.customer_id"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_multiple_keys(self):
        """Test RIGHT JOIN with multiple join keys."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT country, city, sales FROM sales_data"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT country, city, population FROM city_data"]}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["country", "city"],
                "dataframe_right_on_list": ["country", "city"],
            },
        )

        result = calculate_sql_tools.calculate_right_join_statement(msg, config)

        df = result.data["output"].dataframe
        # RIGHT JOIN is now implemented as LEFT OUTER JOIN with swapped tables
        expected = """SELECT *
        FROM (SELECT country, city, population FROM city_data) AS t_right_left_00000001
        LEFT OUTER JOIN (SELECT country, city, sales FROM sales_data) AS t_right_right_00000001
        ON t_right_left_00000001.country = t_right_right_00000001.country
        AND t_right_left_00000001.city = t_right_right_00000001.city"""
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)


class TestCalculateOuterJoinStatement:
    """Tests for calculate_outer_join_statement tool."""

    def test_basic(self):
        """Test basic OUTER JOIN operation."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, name FROM customers"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT customer_id, order_id, total FROM orders"]}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["customer_id"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )

        result = calculate_sql_tools.calculate_outer_join_statement(msg, config)

        df = result.data["output"].dataframe
        # SQLAlchemy puts the ON clause on the same line for FULL OUTER JOIN
        expected = (
            "SELECT * \nFROM (SELECT customer_id, name FROM customers) AS t_full_outer_left_00000001 "
            "FULL OUTER JOIN (SELECT customer_id, order_id, total FROM orders) AS t_full_outer_right_00000001 "
            "ON t_full_outer_left_00000001.customer_id = t_full_outer_right_00000001.customer_id"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_multiple_keys(self):
        """Test OUTER JOIN with multiple join keys."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT country, city, sales FROM sales_data"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT country, city, population FROM city_data"]}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["country", "city"],
                "dataframe_right_on_list": ["country", "city"],
            },
        )

        result = calculate_sql_tools.calculate_outer_join_statement(msg, config)

        df = result.data["output"].dataframe
        # SQLAlchemy puts the ON clause on the same line for FULL OUTER JOIN
        expected = """SELECT *
        FROM (SELECT country, city, sales FROM sales_data) AS t_full_outer_left_00000001
        FULL OUTER JOIN (SELECT country, city, population FROM city_data) AS t_full_outer_right_00000001
        ON t_full_outer_left_00000001.country = t_full_outer_right_00000001.country
        AND t_full_outer_left_00000001.city = t_full_outer_right_00000001.city"""
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)


class TestCalculateCrossJoinStatement:
    """Tests for calculate_cross_join_statement tool."""

    def test_basic(self):
        """Test basic CROSS JOIN operation."""
        left_df = pd.DataFrame({"sql_query": ["SELECT product_id, name FROM products"]})
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT store_id, location FROM stores"]}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
        )

        result = calculate_sql_tools.calculate_cross_join_statement(msg, config)

        df = result.data["output"].dataframe
        # SQLAlchemy uses comma notation for cross join (Cartesian product)
        expected = (
            "SELECT * \nFROM (SELECT product_id, name FROM products) AS t_cross_left_00000001, "
            "(SELECT store_id, location FROM stores) AS t_cross_right_00000001"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_with_quoted_columns(self):
        """Test CROSS JOIN with quoted column names."""
        left_df = pd.DataFrame(
            {"sql_query": ['SELECT "Product ID", "Product Name" FROM "Products"']}
        )
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "Store ID", "Location" FROM "Stores"']}
        )
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
        )

        result = calculate_sql_tools.calculate_cross_join_statement(msg, config)

        df = result.data["output"].dataframe
        # SQLAlchemy uses comma notation for cross join (Cartesian product)
        expected = (
            'SELECT * \nFROM (SELECT "Product ID", "Product Name" FROM "Products") AS t_cross_left_00000001, '
            '(SELECT "Store ID", "Location" FROM "Stores") AS t_cross_right_00000001'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_with_dialect(self):
        """Test CROSS JOIN with specific dialect."""
        left_df = pd.DataFrame({"sql_query": ["SELECT id, name FROM products"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT id, region FROM regions"]})
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={"database_dialect": "postgresql"},
        )

        result = calculate_sql_tools.calculate_cross_join_statement(msg, config)

        df = result.data["output"].dataframe
        # SQLAlchemy uses comma notation for cross join (Cartesian product)
        expected = (
            "SELECT * \nFROM (SELECT id, name FROM products) AS t_cross_left_00000001, "
            "(SELECT id, region FROM regions) AS t_cross_right_00000001"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_empty_input(self):
        """Test CROSS JOIN with empty input DataFrame."""
        left_df = pd.DataFrame({"sql_query": []})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM stores"]})
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_cross_join_statement(msg, config)

        assert "Input DataFrames cannot be empty" in str(exc_info.value)

    def test_null_query(self):
        """Test CROSS JOIN with null SQL query."""
        left_df = pd.DataFrame({"sql_query": [None]})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM stores"]})
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_cross_join_statement(msg, config)

        assert "SQL query in left DataFrame column 'sql_query' is empty or null" in str(
            exc_info.value
        )

    def test_custom_column_names(self):
        """Test CROSS JOIN with custom column names."""
        left_df = pd.DataFrame({"my_query": ["SELECT * FROM products"]})
        right_df = pd.DataFrame({"my_query": ["SELECT * FROM stores"]})
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_sql_query_column_name": "my_query",
                "dataframe_response_column_name": "my_query",
            },
        )

        result = calculate_sql_tools.calculate_cross_join_statement(msg, config)

        df = result.data["output"].dataframe
        assert "my_query" in df.columns
        # SQLAlchemy uses comma notation for cross join (Cartesian product)
        expected = (
            "SELECT * \nFROM (SELECT * FROM products) AS t_cross_left_00000001, "
            "(SELECT * FROM stores) AS t_cross_right_00000001"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)


class TestCalculateUnionAllStatement:
    """Tests for calculate_union_all_statement tool."""

    def test_basic(self):
        """Test basic UNION ALL operation."""
        left_df = pd.DataFrame({"sql_query": ["SELECT id, name FROM employees_2022"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT id, name FROM employees_2023"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_union_all_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT id, name FROM employees_2022) AS t_union_all_0_12345678 "
            "UNION ALL SELECT * \nFROM (SELECT id, name FROM employees_2023) AS t_union_all_1_12345678"
        )
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], expected)

    def test_with_complex_queries(self):
        """Test UNION ALL with complex SELECT queries."""
        left_df = pd.DataFrame(
            {
                "sql_query": [
                    "SELECT customer_id, SUM(amount) AS total FROM sales WHERE year = 2022 GROUP BY customer_id"
                ]
            }
        )
        right_df = pd.DataFrame(
            {
                "sql_query": [
                    "SELECT customer_id, SUM(amount) AS total FROM sales WHERE year = 2023 GROUP BY customer_id"
                ]
            }
        )
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_union_all_statement(msg, config)

        df = result.data["output"].dataframe
        assert "UNION ALL" in df.iloc[0]["sql_query"]
        assert "GROUP BY" in df.iloc[0]["sql_query"]
        assert "SUM(amount)" in df.iloc[0]["sql_query"]

    def test_with_postgresql_dialect(self):
        """Test UNION ALL with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM public.table1"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM public.table2"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={"database_dialect": "postgresql"},
        )

        result = calculate_sql_tools.calculate_union_all_statement(msg, config)

        df = result.data["output"].dataframe
        assert "UNION ALL" in df.iloc[0]["sql_query"]
        assert "public.table1" in df.iloc[0]["sql_query"]
        assert "public.table2" in df.iloc[0]["sql_query"]

    def test_custom_column_names(self):
        """Test UNION ALL with custom column names."""
        left_df = pd.DataFrame({"custom_query": ["SELECT * FROM products"]})
        right_df = pd.DataFrame({"custom_query": ["SELECT * FROM archived_products"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_sql_query_column_name": "custom_query",
                "dataframe_response_column_name": "result_query",
            },
        )

        result = calculate_sql_tools.calculate_union_all_statement(msg, config)

        df = result.data["output"].dataframe
        assert "result_query" in df.columns
        assert "UNION ALL" in df.iloc[0]["result_query"]

    def test_empty_dataframe(self):
        """Test UNION ALL with empty DataFrames."""
        left_df = pd.DataFrame({"sql_query": []})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_union_all_statement(msg, config)

        assert "Input DataFrame from source 'left' cannot be empty" in str(
            exc_info.value
        )

    def test_null_query(self):
        """Test UNION ALL with null SQL query."""
        left_df = pd.DataFrame({"sql_query": [None]})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_union_all_statement(msg, config)

        assert (
            "SQL query in DataFrame from source 'left' column 'sql_query' is empty or null"
            in str(exc_info.value)
        )

    def test_missing_left_input(self):
        """Test UNION ALL with single input (should passthrough)."""
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"right": "right"},
        )

        # Single input should passthrough
        result = calculate_sql_tools.calculate_union_all_statement(msg, config)
        df = result.data["output"].dataframe
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], "SELECT * FROM table2")

    def test_whitespace_queries(self):
        """Test that UNION ALL raises errors with whitespace-only queries."""
        left_df = pd.DataFrame({"sql_query": ["   "]})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM users"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_union_all_statement(msg, config)

        assert "is empty or null" in str(exc_info.value)

    def test_preserves_duplicates_in_query(self):
        """Test that UNION ALL preserves duplicates (query structure test)."""
        left_df = pd.DataFrame({"sql_query": ["SELECT 1 as num FROM dual"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT 1 as num FROM dual"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        # UNION ALL should keep duplicates
        result_all = calculate_sql_tools.calculate_union_all_statement(msg, config)
        query_all = result_all.data["output"].dataframe.iloc[0]["sql_query"]
        assert "UNION ALL" in query_all


class TestCalculateUnionStatement:
    """Tests for calculate_union_statement tool."""

    def test_basic(self):
        """Test basic UNION operation."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT id, name FROM current_employees"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT id, name FROM former_employees"]}
        )
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_union_statement(msg, config)

        df = result.data["output"].dataframe
        expected = (
            "SELECT * \nFROM (SELECT id, name FROM current_employees) AS t_union_0_00000001 "
            "UNION SELECT * \nFROM (SELECT id, name FROM former_employees) AS t_union_1_00000001"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_with_complex_queries(self):
        """Test UNION with complex SELECT queries."""
        left_df = pd.DataFrame(
            {
                "sql_query": [
                    (
                        "SELECT product_id, MAX(price) AS max_price FROM products "
                        "WHERE category = 'Electronics' GROUP BY product_id"
                    )
                ]
            }
        )
        right_df = pd.DataFrame(
            {
                "sql_query": [
                    (
                        "SELECT product_id, MAX(price) AS max_price FROM archived_products "
                        "WHERE category = 'Electronics' GROUP BY product_id"
                    )
                ]
            }
        )
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_union_statement(msg, config)

        df = result.data["output"].dataframe
        # UNION (without ALL) should be present
        assert "UNION SELECT" in df.iloc[0]["sql_query"]
        assert "UNION ALL" not in df.iloc[0]["sql_query"]
        assert "GROUP BY" in df.iloc[0]["sql_query"]
        assert "MAX(price)" in df.iloc[0]["sql_query"]

    def test_with_postgresql_dialect(self):
        """Test UNION with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ["SELECT id FROM public.active_users"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT id FROM public.inactive_users"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={"database_dialect": "postgresql"},
        )

        result = calculate_sql_tools.calculate_union_statement(msg, config)

        df = result.data["output"].dataframe
        assert "UNION SELECT" in df.iloc[0]["sql_query"]
        assert "public.active_users" in df.iloc[0]["sql_query"]
        assert "public.inactive_users" in df.iloc[0]["sql_query"]

    def test_custom_column_names(self):
        """Test UNION with custom column names."""
        left_df = pd.DataFrame({"my_query": ["SELECT * FROM customers_us"]})
        right_df = pd.DataFrame({"my_query": ["SELECT * FROM customers_eu"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_sql_query_column_name": "my_query",
                "dataframe_response_column_name": "combined_query",
            },
        )

        result = calculate_sql_tools.calculate_union_statement(msg, config)

        df = result.data["output"].dataframe
        assert "combined_query" in df.columns
        assert "UNION SELECT" in df.iloc[0]["combined_query"]

    def test_empty_dataframe(self):
        """Test UNION with empty DataFrames."""
        left_df = pd.DataFrame({"sql_query": []})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_union_statement(msg, config)

        assert "Input DataFrame from source 'left' cannot be empty" in str(
            exc_info.value
        )

    def test_null_query(self):
        """Test UNION with null SQL query."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM table1"]})
        right_df = pd.DataFrame({"sql_query": [None]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_union_statement(msg, config)

        assert (
            "SQL query in DataFrame from source 'right' column 'sql_query' is empty or null"
            in str(exc_info.value)
        )

    def test_missing_right_input(self):
        """Test UNION with single input (should passthrough)."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM table1"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left"},
        )

        # Single input should passthrough
        result = calculate_sql_tools.calculate_union_statement(msg, config)
        df = result.data["output"].dataframe
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], "SELECT * FROM table1")

    def test_missing_left_input(self):
        """Test UNION with single input (should passthrough)."""
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"right": "right"},
        )

        # Single input should passthrough
        result = calculate_sql_tools.calculate_union_statement(msg, config)
        df = result.data["output"].dataframe
        assert_sql_fuzzy_match(df.iloc[0]["sql_query"], "SELECT * FROM table2")

    def test_whitespace_queries(self):
        """Test that UNION raises errors with whitespace-only queries."""
        left_df = pd.DataFrame({"sql_query": ["   "]})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM users"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_union_statement(msg, config)

        assert "is empty or null" in str(exc_info.value)

    def test_union_removes_duplicates_vs_union_all(self):
        """Test that UNION removes duplicates vs UNION ALL."""
        left_df = pd.DataFrame({"sql_query": ["SELECT 1 as num FROM dual"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT 1 as num FROM dual"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        # UNION should remove duplicates
        result_distinct = calculate_sql_tools.calculate_union_statement(msg, config)
        query_distinct = result_distinct.data["output"].dataframe.iloc[0]["sql_query"]
        assert "UNION" in query_distinct
        assert "UNION ALL" not in query_distinct


class TestCalculateIntersectStatement:
    """Tests for calculate_intersect_statement tool."""

    def test_basic_intersect(self):
        """Test basic INTERSECT operation."""
        left_df = pd.DataFrame({"sql_query": ["SELECT id FROM users"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT id FROM active_users"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_intersect_statement(msg, config)

        output_df = result.data["output"].dataframe
        assert len(output_df) == 1
        sql_query = output_df.iloc[0]["sql_query"]
        # Remove newlines for easier assertion
        sql_normalized = sql_query.replace("\n", " ")
        assert "SELECT *" in sql_normalized
        assert "(SELECT id FROM users) AS t_intersect_left_" in sql_normalized
        assert "INTERSECT" in sql_normalized
        assert "(SELECT id FROM active_users) AS t_intersect_right_" in sql_normalized

    def test_complex_queries_intersect(self):
        """Test INTERSECT with complex SELECT queries."""
        left_df = pd.DataFrame(
            {"sql_query": ["SELECT name, age, city FROM employees WHERE age > 25"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["SELECT name, age, city FROM managers WHERE city = 'NYC'"]}
        )
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_intersect_statement(msg, config)

        output_df = result.data["output"].dataframe
        sql_query = output_df.iloc[0]["sql_query"]
        assert "WHERE age > 25" in sql_query
        assert "WHERE city = 'NYC'" in sql_query
        assert "INTERSECT" in sql_query

    def test_custom_column_name_intersect(self):
        """Test INTERSECT with custom column names."""
        left_df = pd.DataFrame({"query": ["SELECT * FROM table1"]})
        right_df = pd.DataFrame({"query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_sql_query_column_name": "query",
                "dataframe_response_column_name": "result_query",
            },
        )

        result = calculate_sql_tools.calculate_intersect_statement(msg, config)

        output_df = result.data["output"].dataframe
        assert "result_query" in output_df.columns
        sql_query = output_df.iloc[0]["result_query"]
        assert "INTERSECT" in sql_query

    def test_postgresql_dialect_intersect(self):
        """Test INTERSECT with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ["SELECT id FROM users"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT id FROM admins"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={"database_dialect": "postgresql"},
        )

        result = calculate_sql_tools.calculate_intersect_statement(msg, config)

        output_df = result.data["output"].dataframe
        sql_query = output_df.iloc[0]["sql_query"]
        assert "INTERSECT" in sql_query
        # PostgreSQL specific formatting might appear here

    def test_nested_subqueries_intersect(self):
        """Test INTERSECT with already nested subqueries."""
        left_df = pd.DataFrame(
            {"sql_query": ["(SELECT * FROM (SELECT id FROM users) AS inner_q)"]}
        )
        right_df = pd.DataFrame(
            {"sql_query": ["(SELECT id FROM accounts WHERE active = true)"]}
        )
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_intersect_statement(msg, config)

        output_df = result.data["output"].dataframe
        sql_query = output_df.iloc[0]["sql_query"]
        assert "INTERSECT" in sql_query
        assert "inner_q" in sql_query
        assert "active = true" in sql_query

    def test_empty_dataframes(self):
        """Test INTERSECT with empty DataFrames."""
        left_df = pd.DataFrame({"sql_query": []})
        right_df = pd.DataFrame({"sql_query": []})
        msg = ServiceMessage(
            data={
                "left_input": ServiceData(uri="", dataframe=left_df),
                "right_input": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_intersect_statement(msg, config)

        assert "Input DataFrames cannot be empty" in str(exc_info.value)

    def test_null_query_intersect(self):
        """Test INTERSECT with null SQL query."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM table1"]})
        right_df = pd.DataFrame({"sql_query": [None]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_intersect_statement(msg, config)

        assert (
            "SQL query in right DataFrame column 'sql_query' is empty or null"
            in str(exc_info.value)
        )

    def test_empty_string_query_intersect(self):
        """Test INTERSECT with empty string SQL query."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM table1"]})
        right_df = pd.DataFrame({"sql_query": ["   "]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_intersect_statement(msg, config)

        assert (
            "SQL query in right DataFrame column 'sql_query' is empty or null"
            in str(exc_info.value)
        )

    def test_missing_input_intersect(self):
        """Test INTERSECT with missing input source."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM table1"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_intersect_statement(msg, config)

        assert "Missing required input source: right" in str(exc_info.value)

    def test_complex_set_operation_chain(self):
        """Test chaining multiple set operations."""
        # First UNION
        df1 = pd.DataFrame({"sql_query": ["SELECT id FROM table1"]})
        df2 = pd.DataFrame({"sql_query": ["SELECT id FROM table2"]})
        msg1 = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=df1),
                "right": ServiceData(uri="", dataframe=df2),
            }
        )
        result1 = calculate_sql_tools.calculate_union_statement(
            msg1,
            ServiceConfig(
                input_sources={"left": "left", "right": "right"},
            ),
        )

        # Second UNION with the result
        df3 = pd.DataFrame({"sql_query": ["SELECT id FROM table3"]})
        msg2 = ServiceMessage(
            data={
                "left": result1.data["output"],
                "right": ServiceData(uri="", dataframe=df3),
            }
        )
        result2 = calculate_sql_tools.calculate_union_statement(
            msg2,
            ServiceConfig(
                input_sources={"left": "left", "right": "right"},
            ),
        )

        # Now EXCEPT with another table
        df4 = pd.DataFrame({"sql_query": ["SELECT id FROM excluded"]})
        msg3 = ServiceMessage(
            data={
                "left": result2.data["output"],
                "right": ServiceData(uri="", dataframe=df4),
            }
        )
        result3 = calculate_sql_tools.calculate_except_statement(
            msg3,
            ServiceConfig(
                input_sources={"left": "left", "right": "right"},
            ),
        )

        final_query = result3.data["output"].dataframe.iloc[0]["sql_query"]

        # Verify the query has been built correctly with nested operations
        assert "UNION" in final_query
        assert "EXCEPT" in final_query
        assert "table1" in final_query
        assert "table2" in final_query
        assert "table3" in final_query
        assert "excluded" in final_query


class TestCalculateExceptStatement:
    """Tests for calculate_except_statement tool."""

    def test_basic_except(self):
        """Test basic EXCEPT operation."""
        left_df = pd.DataFrame({"sql_query": ["SELECT id FROM all_users"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT id FROM blocked_users"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_except_statement(msg, config)

        output_df = result.data["output"].dataframe
        assert len(output_df) == 1
        sql_query = output_df.iloc[0]["sql_query"]
        # Remove newlines for easier assertion
        sql_normalized = sql_query.replace("\n", " ")
        assert "SELECT *" in sql_normalized
        assert "(SELECT id FROM all_users)" in sql_normalized
        assert "EXCEPT" in sql_normalized
        assert "(SELECT id FROM blocked_users)" in sql_normalized

    def test_complex_queries_except(self):
        """Test EXCEPT with complex SELECT queries."""
        left_df = pd.DataFrame(
            {
                "sql_query": [
                    "SELECT name, department, salary FROM employees WHERE department = 'Engineering'"
                ]
            }
        )
        right_df = pd.DataFrame(
            {
                "sql_query": [
                    "SELECT name, department, salary FROM managers WHERE salary > 100000"
                ]
            }
        )
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_except_statement(msg, config)

        output_df = result.data["output"].dataframe
        sql_query = output_df.iloc[0]["sql_query"]
        assert "WHERE department = 'Engineering'" in sql_query
        assert "WHERE salary > 100000" in sql_query
        assert "EXCEPT" in sql_query

    def test_custom_column_name_except(self):
        """Test EXCEPT with custom column names."""
        left_df = pd.DataFrame({"custom_query": ["SELECT * FROM products"]})
        right_df = pd.DataFrame(
            {"custom_query": ["SELECT * FROM discontinued_products"]}
        )
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_sql_query_column_name": "custom_query",
                "dataframe_response_column_name": "output_query",
            },
        )

        result = calculate_sql_tools.calculate_except_statement(msg, config)

        output_df = result.data["output"].dataframe
        assert "output_query" in output_df.columns
        sql_query = output_df.iloc[0]["output_query"]
        assert "EXCEPT" in sql_query
        assert "products" in sql_query
        assert "discontinued_products" in sql_query

    def test_postgresql_dialect_except(self):
        """Test EXCEPT with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ["SELECT email FROM subscribers"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT email FROM unsubscribed"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={"database_dialect": "postgresql"},
        )

        result = calculate_sql_tools.calculate_except_statement(msg, config)

        output_df = result.data["output"].dataframe
        sql_query = output_df.iloc[0]["sql_query"]
        assert "EXCEPT" in sql_query
        # PostgreSQL specific formatting might appear here

    def test_nested_subqueries_except(self):
        """Test EXCEPT with already nested subqueries."""
        left_df = pd.DataFrame(
            {
                "sql_query": [
                    "(SELECT * FROM "
                    "(SELECT user_id, score FROM high_scores ORDER BY score DESC LIMIT 100) "
                    "AS top_scores)"
                ]
            }
        )
        right_df = pd.DataFrame(
            {"sql_query": ["(SELECT user_id, score FROM cheaters)"]}
        )
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result = calculate_sql_tools.calculate_except_statement(msg, config)

        output_df = result.data["output"].dataframe
        sql_query = output_df.iloc[0]["sql_query"]
        assert "EXCEPT" in sql_query
        assert "top_scores" in sql_query
        assert "cheaters" in sql_query

    def test_except_order_matters(self):
        """Test that EXCEPT order matters (A EXCEPT B != B EXCEPT A)."""
        # First case: all_items EXCEPT sold_items
        left_df = pd.DataFrame({"sql_query": ["SELECT item_id FROM all_items"]})
        right_df = pd.DataFrame({"sql_query": ["SELECT item_id FROM sold_items"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        result1 = calculate_sql_tools.calculate_except_statement(msg, config)
        sql_query1 = result1.data["output"].dataframe.iloc[0]["sql_query"]

        # Second case: sold_items EXCEPT all_items (reversed)
        msg_reversed = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=right_df),
                "right": ServiceData(uri="", dataframe=left_df),
            }
        )

        result2 = calculate_sql_tools.calculate_except_statement(msg_reversed, config)
        sql_query2 = result2.data["output"].dataframe.iloc[0]["sql_query"]

        # The queries should be different because order matters
        assert sql_query1 != sql_query2
        assert "all_items" in sql_query1 and sql_query1.index(
            "all_items"
        ) < sql_query1.index("EXCEPT")
        assert "sold_items" in sql_query2 and sql_query2.index(
            "sold_items"
        ) < sql_query2.index("EXCEPT")

    def test_empty_dataframes_except(self):
        """Test EXCEPT with empty DataFrames."""
        left_df = pd.DataFrame({"sql_query": []})
        right_df = pd.DataFrame({"sql_query": []})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_except_statement(msg, config)

        assert "Input DataFrames cannot be empty" in str(exc_info.value)

    def test_null_query_except(self):
        """Test EXCEPT with null SQL query in left DataFrame."""
        left_df = pd.DataFrame({"sql_query": [None]})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_except_statement(msg, config)

        assert "SQL query in left DataFrame column 'sql_query' is empty or null" in str(
            exc_info.value
        )

    def test_empty_string_query_except(self):
        """Test EXCEPT with empty string SQL query."""
        left_df = pd.DataFrame({"sql_query": [""]})
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_except_statement(msg, config)

        assert "SQL query in left DataFrame column 'sql_query' is empty or null" in str(
            exc_info.value
        )

    def test_missing_right_input_except(self):
        """Test EXCEPT with missing right input source."""
        left_df = pd.DataFrame({"sql_query": ["SELECT * FROM table1"]})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_except_statement(msg, config)

        assert "Missing required input source: right" in str(exc_info.value)

    def test_missing_left_input_except(self):
        """Test EXCEPT with missing left input source."""
        right_df = pd.DataFrame({"sql_query": ["SELECT * FROM table2"]})
        msg = ServiceMessage(
            data={
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"right": "right"},
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_except_statement(msg, config)

        assert "Missing required input source: left" in str(exc_info.value)


class TestSetOperationsWithDialect:
    """Tests for set operations with different database dialects."""

    def test_set_operations_with_postgresql_dialect(self):
        """Test set operations with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "id", "name" FROM "users"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT "id", "name" FROM "admins"']})
        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )
        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "database_dialect": "postgresql",
            },
        )

        # Test UNION ALL
        result = calculate_sql_tools.calculate_union_all_statement(msg, config)
        df = result.data["output"].dataframe
        assert "UNION ALL" in df.iloc[0]["sql_query"]

        # Test UNION
        result = calculate_sql_tools.calculate_union_statement(msg, config)
        df = result.data["output"].dataframe
        assert "UNION" in df.iloc[0]["sql_query"]

        # Test INTERSECT
        result = calculate_sql_tools.calculate_intersect_statement(msg, config)
        df = result.data["output"].dataframe
        assert "INTERSECT" in df.iloc[0]["sql_query"]

        # Test EXCEPT
        result = calculate_sql_tools.calculate_except_statement(msg, config)
        df = result.data["output"].dataframe
        assert "EXCEPT" in df.iloc[0]["sql_query"]


class TestIntegration:
    """Integration tests combining multiple SQL tools."""

    def test_select_filter_apply_aggregate(self):
        """Test integration: SELECT -> FILTER -> APPLY -> AGGREGATE."""
        msg1 = ServiceMessage()
        config1 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "sales",
                "database_column_names_list": [
                    "product_id",
                    "category",
                    "price",
                    "quantity",
                    "discount",
                ],
            }
        )
        result1 = calculate_sql_tools.calculate_select_statement(msg1, config1)

        # 2. Filter for specific category
        msg2 = ServiceMessage(data={"input": result1.data["output"]})
        config2 = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "category = 'Electronics'",
            },
        )
        result2 = calculate_sql_tools.calculate_where_clause(msg2, config2)

        # 3. Apply formula to calculate total
        msg3 = ServiceMessage(data={"input": result2.data["output"]})
        config3 = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_column_name": "total",
                "dataframe_formula": "price * quantity * (1 - discount)",
            },
        )
        result3 = calculate_sql_tools.calculate_computed_column(msg3, config3)

        # 4. Aggregate by product_id
        msg4 = ServiceMessage(data={"input": result3.data["output"]})
        config4 = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["product_id"],
                "dataframe_aggregation_functions_dict": {"total": "SUM"},
            },
        )
        result4 = calculate_sql_tools.calculate_group_by_statement(msg4, config4)

        # Check final SQL query structure
        df = result4.data["output"].dataframe
        assert "SELECT" in df.iloc[0]["sql_query"]
        assert "GROUP BY" in df.iloc[0]["sql_query"]
        assert "product_id" in df.iloc[0]["sql_query"]

    def test_join_then_filter(self):
        """Test integration: JOIN -> FILTER."""
        # 1. SELECT from first table
        msg1 = ServiceMessage()
        config1 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "customers",
                "database_column_names_list": ["customer_id", "name", "country"],
            }
        )
        left_result = calculate_sql_tools.calculate_select_statement(msg1, config1)

        # 2. SELECT from second table
        config2 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "orders",
                "database_column_names_list": [
                    "order_id",
                    "customer_id",
                    "total",
                    "status",
                ],
            }
        )
        right_result = calculate_sql_tools.calculate_select_statement(msg1, config2)

        # 3. JOIN the tables
        msg3 = ServiceMessage(
            data={
                "left_input": left_result.data["output"],
                "right_input": right_result.data["output"],
            }
        )
        config3 = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["customer_id"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )
        join_result = calculate_sql_tools.calculate_inner_join_statement(msg3, config3)

        # 4. Filter the joined result
        msg4 = ServiceMessage(data={"input": join_result.data["output"]})
        config4 = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "country = 'USA' AND status = 'completed'",
            },
        )
        filter_result = calculate_sql_tools.calculate_where_clause(msg4, config4)

        df = filter_result.data["output"].dataframe
        assert (
            "JOIN" in df.iloc[0]["sql_query"]
        )  # SQLAlchemy uses JOIN instead of INNER JOIN
        assert "WHERE" in df.iloc[0]["sql_query"]

    def test_with_retrieve_database_data(self):
        """Test integration with database retrieval (using fixtures)."""
        # This would use actual database connections in a real test
        pass

    def test_complex_workflow(self):
        """Test complex workflow with multiple operations."""
        # Implementation for complex workflow testing
        pass

    def test_union_then_filter(self):
        """Test integration: UNION -> FILTER."""
        # Implementation for union then filter
        pass

    def test_intersect_then_aggregate(self):
        """Test integration: INTERSECT -> AGGREGATE."""
        # Implementation for intersect then aggregate
        pass

    def test_complex_set_operations(self):
        """Test complex set operations workflow."""
        # Implementation for complex set operations
        pass

    def test_set_operation_with_join(self):
        """Test set operations combined with joins."""
        # Implementation for set operations with joins
        pass

    def test_union_all_with_database(self):
        """Test UNION ALL with database operations."""
        # Implementation for union all with database
        pass

    def test_union_with_database(self):
        """Test UNION with database operations."""
        # Implementation for union with database
        pass

    def test_except_with_database(self):
        """Test EXCEPT with database operations."""
        # Implementation for except with database
        pass

    def test_special_characters_comprehensive(self):
        """Test comprehensive special character handling."""
        # Test with tables/columns containing special characters
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "test-schema",
                "database_table_name": "User-Data",
                "database_column_names_list": [
                    "User ID",
                    "Full Name",
                    "E-Mail",
                    "Phone#",
                    "Address Line 1",
                ],
            }
        )
        result = calculate_sql_tools.calculate_select_statement(msg, config)
        df = result.data["output"].dataframe

        # Check that special characters are properly quoted
        assert '"User ID"' in df.iloc[0]["sql_query"]
        assert '"Full Name"' in df.iloc[0]["sql_query"]
        assert '"test-schema"."User-Data"' in df.iloc[0]["sql_query"]

    def test_mixed_case_identifiers(self):
        """Test handling of mixed case identifiers."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "MySchema",
                "database_table_name": "MyTable",
                "database_column_names_list": ["UserId", "UserName", "EmailAddress"],
            }
        )
        result = calculate_sql_tools.calculate_select_statement(msg, config)
        df = result.data["output"].dataframe

        # Check case preservation
        assert '"UserId"' in df.iloc[0]["sql_query"]
        assert '"UserName"' in df.iloc[0]["sql_query"]
        assert '"MySchema"."MyTable"' in df.iloc[0]["sql_query"]

    def test_multi_level_joins(self):
        """Test multiple levels of joins."""
        # Create first SELECT
        msg = ServiceMessage()
        config1 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "customers",
                "database_column_names_list": ["customer_id", "name"],
            }
        )
        result1 = calculate_sql_tools.calculate_select_statement(msg, config1)

        # Create second SELECT
        config2 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "orders",
                "database_column_names_list": ["order_id", "customer_id", "product_id"],
            }
        )
        result2 = calculate_sql_tools.calculate_select_statement(msg, config2)

        # Create third SELECT
        config3 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "products",
                "database_column_names_list": ["product_id", "product_name", "price"],
            }
        )
        result3 = calculate_sql_tools.calculate_select_statement(msg, config3)

        # First join: customers with orders
        msg_join1 = ServiceMessage(
            data={
                "left_input": result1.data["output"],
                "right_input": result2.data["output"],
            }
        )
        config_join1 = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["customer_id"],
                "dataframe_right_on_list": ["customer_id"],
            },
        )
        join_result1 = calculate_sql_tools.calculate_inner_join_statement(
            msg_join1, config_join1
        )

        # Second join: result with products
        msg_join2 = ServiceMessage(
            data={
                "left_input": join_result1.data["output"],
                "right_input": result3.data["output"],
            }
        )
        config_join2 = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
            parameters={
                "dataframe_left_on_list": ["product_id"],
                "dataframe_right_on_list": ["product_id"],
            },
        )
        join_result2 = calculate_sql_tools.calculate_inner_join_statement(
            msg_join2, config_join2
        )

        df = join_result2.data["output"].dataframe
        query = df.iloc[0]["sql_query"]

        # Verify multiple joins are present
        assert query.count(" JOIN ") == 2  # SQLAlchemy uses JOIN instead of INNER JOIN
        assert "customers" in query
        assert "orders" in query
        assert "products" in query

    def test_cross_join_product_generation(self):
        """Test CROSS JOIN for Cartesian product generation."""
        # Create tables for cross join
        msg = ServiceMessage()
        config1 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "sizes",
                "database_column_names_list": ["size_code", "size_name"],
            }
        )
        result1 = calculate_sql_tools.calculate_select_statement(msg, config1)

        config2 = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "colors",
                "database_column_names_list": ["color_code", "color_name"],
            }
        )
        result2 = calculate_sql_tools.calculate_select_statement(msg, config2)

        # Perform cross join
        msg_cross = ServiceMessage(
            data={
                "left_input": result1.data["output"],
                "right_input": result2.data["output"],
            }
        )
        config_cross = ServiceConfig(
            input_sources={"left": "left_input", "right": "right_input"},
        )
        cross_result = calculate_sql_tools.calculate_cross_join_statement(
            msg_cross, config_cross
        )

        df = cross_result.data["output"].dataframe
        query = df.iloc[0]["sql_query"]

        # Verify cross join structure (SQLAlchemy uses comma for cartesian product)
        assert ", " in query  # Comma indicates cartesian product
        assert "sizes" in query
        assert "colors" in query


# ==================== Dialect Tests ====================


class TestDialectSupport:

    def test_calculate_select_statement_postgresql_dialect(self):
        """Test SELECT with PostgreSQL dialect."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "customers",
                "database_column_names_list": ["customer_id", "name", "email"],
                "database_dialect": "postgresql",
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        df = result.data["output"].dataframe
        # PostgreSQL dialect should produce similar output for basic SELECT
        assert (
            df.iloc[0]["sql_query"]
            == "SELECT customer_id, name, email \nFROM public.customers"
        )

    def test_calculate_select_statement_ansi_dialect(self):
        """Test SELECT with explicit ANSI dialect."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "orders",
                "database_column_names_list": ["order_id", "total"],
                "database_dialect": "ansi",
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        df = result.data["output"].dataframe
        assert_sql_fuzzy_match(
            df.iloc[0]["sql_query"], "SELECT order_id, total \nFROM public.orders"
        )

    def test_calculate_where_clause_with_dialect(self):
        """Test filter with dialect parameter."""
        input_df = pd.DataFrame({"sql_query": ['SELECT "id","name" FROM "users"']})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        # Test with PostgreSQL dialect
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "active = true",
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_where_clause(msg, config)
        df = result.data["output"].dataframe

        # The dialect doesn't affect the wrapping, just passed through
        expected = 'SELECT * \nFROM (SELECT "id","name" FROM "users") AS t_where_00000001 \nWHERE active = true'
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_calculate_computed_column_with_dialect(self):
        """Test apply with dialect parameter."""
        input_df = pd.DataFrame(
            {"sql_query": ['SELECT "price","quantity" FROM "items"']}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_column_name": "total",
                "dataframe_formula": "price * quantity",
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_computed_column(msg, config)
        df = result.data["output"].dataframe

        expected = """SELECT *, price * quantity AS total
        FROM (SELECT "price","quantity" FROM "items") AS t_computed_00000001"""
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_calculate_group_by_statement_with_dialect(self):
        """Test aggregate with dialect parameter."""
        input_df = pd.DataFrame(
            {"sql_query": ['SELECT "region","sales" FROM "sales_data"']}
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["region"],
                "dataframe_aggregation_functions_dict": {"sales": "SUM"},
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_group_by_statement(msg, config)
        df = result.data["output"].dataframe

        expected = (
            'SELECT region, SUM(sales) AS "sales_SUM" \nFROM '
            '(SELECT "region","sales" FROM "sales_data") AS t_group_by_00000001 GROUP BY region'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_calculate_sql_join_with_dialect(self):
        """Test join with dialect parameter."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "id","name" FROM "users"']})
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "user_id","score" FROM "scores"']}
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "join_type": "LEFT",
                "dataframe_left_on_list": ["id"],
                "dataframe_right_on_list": ["user_id"],
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_left_join_statement(msg, config)
        df = result.data["output"].dataframe

        expected = (
            'SELECT * \nFROM (SELECT "id","name" FROM "users") AS t_left_left_00000001 '
            'LEFT OUTER JOIN (SELECT "user_id","score" FROM "scores") AS t_left_right_00000001 '
            "ON t_left_left_00000001.id = t_left_right_00000001.user_id"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    # ==================== Empty Input Tests ====================

    def test_calculate_where_clause_empty_formula(self):
        """Test filter with empty formula."""
        input_df = pd.DataFrame({"sql_query": ['SELECT * FROM "users"']})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "",  # Empty formula
            },
        )

        # This should actually work but produce invalid SQL
        result = calculate_sql_tools.calculate_where_clause(msg, config)
        df = result.data["output"].dataframe

        # It will produce SQL without WHERE clause when formula is empty
        assert "SELECT * FROM" in df.iloc[0]["sql_query"]

    def test_calculate_computed_column_empty_column_name(self):
        """Test apply with empty column name."""
        input_df = pd.DataFrame({"sql_query": ['SELECT * FROM "items"']})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_column_name": "",  # Empty column name
                "dataframe_formula": "price * 2",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_computed_column(msg, config)

        assert "dataframe_column_name is required" in str(exc_info.value)

    def test_calculate_computed_column_empty_formula(self):
        """Test apply with empty formula."""
        input_df = pd.DataFrame({"sql_query": ['SELECT * FROM "items"']})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_column_name": "new_col",
                "dataframe_formula": "",  # Empty formula
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_computed_column(msg, config)

        assert "dataframe_formula is required" in str(exc_info.value)

    def test_calculate_group_by_statement_empty_groupby(self):
        """Test aggregate with empty group by list."""
        input_df = pd.DataFrame({"sql_query": ['SELECT * FROM "sales"']})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": [],  # Empty list
                "dataframe_aggregation_functions_dict": {"sales": "SUM"},
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_group_by_statement(msg, config)

        assert "dataframe_groupby_column_names_list is required" in str(exc_info.value)

    def test_calculate_group_by_statement_empty_aggregations(self):
        """Test aggregate with empty aggregation dict."""
        input_df = pd.DataFrame({"sql_query": ['SELECT * FROM "sales"']})
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["region"],
                "dataframe_aggregation_functions_dict": {},  # Empty dict
            },
        )

        # Empty dict is treated as "not provided" by the validation
        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_group_by_statement(msg, config)

        assert "dataframe_aggregation_functions_dict is required" in str(exc_info.value)

    def test_calculate_sql_join_empty_join_keys(self):
        """Test join with empty join key lists."""
        left_df = pd.DataFrame({"sql_query": ['SELECT * FROM "users"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT * FROM "scores"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "join_type": "INNER",
                "dataframe_left_on_list": [],  # Empty list
                "dataframe_right_on_list": [],  # Empty list
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_inner_join_statement(msg, config)

        assert "dataframe_left_on_list is required" in str(exc_info.value)

    def test_calculate_sql_with_whitespace_only_query(self):
        """Test handling of whitespace-only SQL query in input."""
        input_df = pd.DataFrame({"sql_query": ["   \n\t  "]})  # Only whitespace
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "id > 0",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_where_clause(msg, config)

        assert "empty or null" in str(exc_info.value)

    def test_calculate_sql_multiple_row_input(self):
        """Test that multiple row input is rejected."""
        input_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT * FROM "table1"',
                    'SELECT * FROM "table2"',
                ]
            }
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "active = true",
            },
        )

        with pytest.raises(ValueError) as exc_info:
            calculate_sql_tools.calculate_where_clause(msg, config)

        assert "must have exactly 1 row" in str(exc_info.value)
        assert "has 2 rows" in str(exc_info.value)

    # ==================== Chain Tests with Dialects ====================

    def test_chain_operations_with_postgresql_dialect(self):
        """Test chaining multiple operations with PostgreSQL dialect."""
        # Step 1: SELECT with PostgreSQL
        msg1 = ServiceMessage()
        config1 = ServiceConfig(
            parameters={
                "database_schema": "inventory",
                "database_table_name": "products",
                "database_column_names_list": ["id", "name", "price", "category"],
                "database_dialect": "postgresql",
            }
        )
        result1 = calculate_sql_tools.calculate_select_statement(msg1, config1)

        # Step 2: FILTER
        msg2 = ServiceMessage(data={"input": result1.data["output"]})
        config2 = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_formula": "category = 'electronics'",
                "database_dialect": "postgresql",
            },
        )
        result2 = calculate_sql_tools.calculate_where_clause(msg2, config2)

        # Step 3: APPLY
        msg3 = ServiceMessage(data={"input": result2.data["output"]})
        config3 = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_column_name": "discounted_price",
                "dataframe_formula": "price * 0.9",
                "database_dialect": "postgresql",
            },
        )
        result3 = calculate_sql_tools.calculate_computed_column(msg3, config3)

        # Verify the final chained query
        final_query = result3.data["output"].dataframe.iloc[0]["sql_query"]

        # Should have all operations chained
        assert "SELECT *" in final_query
        assert "discounted_price" in final_query
        assert "price * 0.9" in final_query
        assert "category = 'electronics'" in final_query
        assert "FROM inventory.products" in final_query

    def test_default_dialect_is_ansi(self):
        """Test that default dialect is ANSI when not specified."""
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_schema": "public",
                "database_table_name": "test_table",
                "database_column_names_list": ["col1", "col2"],
                # No database_dialect specified - should default to 'ansi'
            }
        )

        result = calculate_sql_tools.calculate_select_statement(msg, config)

        # Should work fine with default dialect
        df = result.data["output"].dataframe
        assert_sql_fuzzy_match(
            df.iloc[0]["sql_query"], "SELECT col1, col2 \nFROM public.test_table"
        )

    # ==================== Join Tool Dialect Tests ====================

    def test_join_inner_postgresql_dialect(self):
        """Test inner join with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "id","name" FROM "users"']})
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "user_id","score" FROM "scores"']}
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_left_on_list": ["id"],
                "dataframe_right_on_list": ["user_id"],
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_inner_join_statement(msg, config)
        df = result.data["output"].dataframe

        expected = (
            'SELECT * \nFROM (SELECT "id","name" FROM "users") AS t_inner_left_00000001 '
            'JOIN (SELECT "user_id","score" FROM "scores") AS t_inner_right_00000001 '
            "ON t_inner_left_00000001.id = t_inner_right_00000001.user_id"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_left_ansi_dialect(self):
        """Test left join with ANSI dialect."""
        left_df = pd.DataFrame(
            {"sql_query": ['SELECT "order_id","total" FROM "orders"']}
        )
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "id","discount" FROM "discounts"']}
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_left_on_list": ["order_id"],
                "dataframe_right_on_list": ["id"],
                "database_dialect": "ansi",
            },
        )

        result = calculate_sql_tools.calculate_left_join_statement(msg, config)
        df = result.data["output"].dataframe

        expected = (
            'SELECT * \nFROM (SELECT "order_id","total" FROM "orders") AS t_left_left_00000001 '
            'LEFT OUTER JOIN (SELECT "id","discount" FROM "discounts") AS t_left_right_00000001 '
            "ON t_left_left_00000001.order_id = t_left_right_00000001.id"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_right_postgresql_dialect(self):
        """Test right join with PostgreSQL dialect."""
        left_df = pd.DataFrame(
            {"sql_query": ['SELECT "emp_id","dept_id" FROM "employees"']}
        )
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "id","name" FROM "departments"']}
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_left_on_list": ["dept_id"],
                "dataframe_right_on_list": ["id"],
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_right_join_statement(msg, config)
        df = result.data["output"].dataframe

        # SQLAlchemy converts RIGHT JOIN to LEFT JOIN with swapped tables
        expected = (
            'SELECT * \nFROM (SELECT "id","name" FROM "departments") AS t_right_left_00000001 '
            'LEFT OUTER JOIN (SELECT "emp_id","dept_id" FROM "employees") AS t_right_right_00000001 '
            "ON t_right_left_00000001.id = t_right_right_00000001.dept_id"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_outer_ansi_dialect(self):
        """Test outer join with ANSI dialect."""
        left_df = pd.DataFrame(
            {"sql_query": ['SELECT "student_id","name" FROM "students"']}
        )
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "student_id","course" FROM "enrollments"']}
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_left_on_list": ["student_id"],
                "dataframe_right_on_list": ["student_id"],
                "database_dialect": "ansi",
            },
        )

        result = calculate_sql_tools.calculate_outer_join_statement(msg, config)
        df = result.data["output"].dataframe

        expected = (
            'SELECT * \nFROM (SELECT "student_id","name" FROM "students") AS t_full_outer_left_00000001 '
            'FULL OUTER JOIN (SELECT "student_id","course" FROM "enrollments") AS t_full_outer_right_00000001 '
            "ON t_full_outer_left_00000001.student_id = t_full_outer_right_00000001.student_id"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_inner_multiple_keys_postgresql(self):
        """Test inner join with multiple join keys using PostgreSQL dialect."""
        left_df = pd.DataFrame(
            {"sql_query": ['SELECT "year","month","sales" FROM "sales_data"']}
        )
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "year","month","target" FROM "targets"']}
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_left_on_list": ["year", "month"],
                "dataframe_right_on_list": ["year", "month"],
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_inner_join_statement(msg, config)
        df = result.data["output"].dataframe

        expected = """SELECT *
        FROM (SELECT "year","month","sales" FROM "sales_data") AS t_inner_left_00000001
        JOIN (SELECT "year","month","target" FROM "targets") AS t_inner_right_00000001
        ON t_inner_left_00000001.year = t_inner_right_00000001.year
        AND t_inner_left_00000001.month = t_inner_right_00000001.month"""
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_left_default_dialect(self):
        """Test left join with no dialect specified (should use ANSI)."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "a","b" FROM "table1"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT "c","d" FROM "table2"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            input_sources={"left": "left", "right": "right"},
            parameters={
                "dataframe_left_on_list": ["a"],
                "dataframe_right_on_list": ["c"],
                # No dialect specified - should default to ANSI
            },
        )

        result = calculate_sql_tools.calculate_left_join_statement(msg, config)
        df = result.data["output"].dataframe

        # Should use ANSI dialect by default
        expected = (
            'SELECT * \nFROM (SELECT "a","b" FROM "table1") AS t_left_left_00000001 '
            'LEFT OUTER JOIN (SELECT "c","d" FROM "table2") AS t_left_right_00000001 '
            "ON t_left_left_00000001.a = t_left_right_00000001.c"
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_cross_postgresql_dialect(self):
        """Test CROSS JOIN with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "color", "shade" FROM "colors"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT "size", "label" FROM "sizes"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            parameters={
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_cross_join_statement(msg, config)
        df = result.data["output"].dataframe

        # SQLAlchemy renders CROSS JOIN as comma-separated tables
        expected = (
            'SELECT * \nFROM (SELECT "color", "shade" FROM "colors") AS t_cross_left_00000001, '
            '(SELECT "size", "label" FROM "sizes") AS t_cross_right_00000001'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_cross_ansi_dialect(self):
        """Test CROSS JOIN with ANSI dialect."""
        left_df = pd.DataFrame(
            {"sql_query": ['SELECT "product_id", "name" FROM "products"']}
        )
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "store_id", "location" FROM "stores"']}
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            parameters={
                "database_dialect": "ansi",
            },
        )

        result = calculate_sql_tools.calculate_cross_join_statement(msg, config)
        df = result.data["output"].dataframe

        # SQLAlchemy renders CROSS JOIN as comma-separated tables
        expected = (
            'SELECT * \nFROM (SELECT "product_id", "name" FROM "products") AS t_cross_left_00000001, '
            '(SELECT "store_id", "location" FROM "stores") AS t_cross_right_00000001'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_cross_default_dialect(self):
        """Test CROSS JOIN with no dialect specified (should use ANSI)."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "x" FROM "table_x"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT "y" FROM "table_y"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig()  # No dialect specified

        result = calculate_sql_tools.calculate_cross_join_statement(msg, config)
        df = result.data["output"].dataframe

        # Should use ANSI dialect by default
        # SQLAlchemy renders CROSS JOIN as comma-separated tables
        expected = (
            'SELECT * \nFROM (SELECT "x" FROM "table_x") AS t_cross_left_00000001, '
            '(SELECT "y" FROM "table_y") AS t_cross_right_00000001'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_join_cross_complex_queries(self):
        """Test CROSS JOIN with complex queries containing WHERE and GROUP BY."""
        left_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT "category", COUNT(*) as "count" FROM "products" WHERE "active" = true GROUP BY "category"'
                ]
            }
        )
        right_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT "region", AVG("sales") as "avg_sales" FROM "sales_data" GROUP BY "region"'
                ]
            }
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            parameters={
                "database_dialect": "postgresql",
            },
        )

        result = calculate_sql_tools.calculate_cross_join_statement(msg, config)
        df = result.data["output"].dataframe

        # Check that the complex queries are properly wrapped as comma-separated (CROSS JOIN)
        query = df.iloc[0]["sql_query"]
        assert "t_cross_left_" in query  # Table alias for left side
        assert "t_cross_right_" in query  # Table alias for right side
        assert ", " in query  # Comma separation for CROSS JOIN
        assert "GROUP BY" in query
        assert "WHERE" in query

    # ==================== Set Operation Dialect Tests ====================

    def test_union_all_postgresql_dialect(self):
        """Test UNION ALL with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "id","name" FROM "users_2023"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT "id","name" FROM "users_2024"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            parameters={
                "database_dialect": "postgresql",
            }
        )

        result = calculate_sql_tools.calculate_union_all_statement(msg, config)
        df = result.data["output"].dataframe

        # Should produce UNION ALL with PostgreSQL formatting
        expected = (
            'SELECT * \nFROM (SELECT "id","name" FROM "users_2023") AS t_union_all_0_00000001 '
            'UNION ALL SELECT * \nFROM (SELECT "id","name" FROM "users_2024") AS t_union_all_1_00000001'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_union_ansi_dialect(self):
        """Test UNION (without duplicates) with ANSI dialect."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "email" FROM "customers_us"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT "email" FROM "customers_eu"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            parameters={
                "database_dialect": "ansi",
            }
        )

        result = calculate_sql_tools.calculate_union_statement(msg, config)
        df = result.data["output"].dataframe

        # Should produce UNION with ANSI formatting
        expected = (
            'SELECT * \nFROM (SELECT "email" FROM "customers_us") AS t_union_0_00000001 '
            'UNION SELECT * \nFROM (SELECT "email" FROM "customers_eu") AS t_union_1_00000001'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_intersect_postgresql_dialect(self):
        """Test INTERSECT with PostgreSQL dialect."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "user_id" FROM "active_users"']})
        right_df = pd.DataFrame(
            {"sql_query": ['SELECT "user_id" FROM "premium_users"']}
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            parameters={
                "database_dialect": "postgresql",
            }
        )

        result = calculate_sql_tools.calculate_intersect_statement(msg, config)
        df = result.data["output"].dataframe

        # Should produce INTERSECT with PostgreSQL formatting
        expected = (
            'SELECT * \nFROM (SELECT "user_id" FROM "active_users") AS t_intersect_left_00000001 '
            'INTERSECT SELECT * \nFROM (SELECT "user_id" FROM "premium_users") AS t_intersect_right_00000001'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_except_ansi_dialect(self):
        """Test EXCEPT with ANSI dialect."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "user_id" FROM "all_users"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT "user_id" FROM "banned_users"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            parameters={
                "database_dialect": "ansi",
            }
        )

        result = calculate_sql_tools.calculate_except_statement(msg, config)
        df = result.data["output"].dataframe

        # Should produce EXCEPT with ANSI formatting
        expected = (
            'SELECT * \nFROM (SELECT "user_id" FROM "all_users") AS t_except_left_00000001 '
            'EXCEPT SELECT * \nFROM (SELECT "user_id" FROM "banned_users") AS t_except_right_00000001'
        )
        assert_sql_fuzzy_match(df.iloc[0][df.columns[0]], expected)

    def test_set_operations_default_dialect(self):
        """Test that set operations default to ANSI dialect when not specified."""
        left_df = pd.DataFrame({"sql_query": ['SELECT "id" FROM "table1"']})
        right_df = pd.DataFrame({"sql_query": ['SELECT "id" FROM "table2"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig()  # No dialect specified

        # Test all set operations default to ANSI
        result = calculate_sql_tools.calculate_union_all_statement(msg, config)
        assert "UNION ALL" in result.data["output"].dataframe.iloc[0]["sql_query"]

        result = calculate_sql_tools.calculate_union_statement(msg, config)
        assert "UNION" in result.data["output"].dataframe.iloc[0]["sql_query"]

        result = calculate_sql_tools.calculate_intersect_statement(msg, config)
        assert "INTERSECT" in result.data["output"].dataframe.iloc[0]["sql_query"]

        result = calculate_sql_tools.calculate_except_statement(msg, config)
        assert "EXCEPT" in result.data["output"].dataframe.iloc[0]["sql_query"]

    def test_chain_set_operations_with_dialect(self):
        """Test chaining multiple set operations with dialects."""
        # First UNION ALL
        df1 = pd.DataFrame({"sql_query": ['SELECT "id" FROM "table1"']})
        df2 = pd.DataFrame({"sql_query": ['SELECT "id" FROM "table2"']})

        msg1 = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=df1),
                "right": ServiceData(uri="", dataframe=df2),
            }
        )

        config1 = ServiceConfig(
            parameters={
                "database_dialect": "postgresql",
            }
        )

        result1 = calculate_sql_tools.calculate_union_all_statement(msg1, config1)

        # Then INTERSECT with the result
        df3 = pd.DataFrame({"sql_query": ['SELECT "id" FROM "table3"']})

        msg2 = ServiceMessage(
            data={
                "left": result1.data["output"],
                "right": ServiceData(uri="", dataframe=df3),
            }
        )

        config2 = ServiceConfig(
            parameters={
                "database_dialect": "postgresql",
            }
        )

        result2 = calculate_sql_tools.calculate_intersect_statement(msg2, config2)

        final_query = result2.data["output"].dataframe.iloc[0]["sql_query"]

        # Should have both operations with proper nesting
        assert "UNION ALL" in final_query
        assert "INTERSECT" in final_query
        assert "table1" in final_query
        assert "table2" in final_query
        assert "table3" in final_query

    def test_set_operations_with_custom_column_names_and_dialect(self):
        """Test set operations with custom column names and dialect."""
        left_df = pd.DataFrame({"my_query": ['SELECT "id" FROM "table1"']})
        right_df = pd.DataFrame({"my_query": ['SELECT "id" FROM "table2"']})

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        config = ServiceConfig(
            parameters={
                "dataframe_sql_query_column_name": "my_query",
                "dataframe_response_column_name": "result_query",
                "database_dialect": "postgresql",
            }
        )

        result = calculate_sql_tools.calculate_union_statement(msg, config)
        df = result.data["output"].dataframe

        # Check that the output uses the custom column name
        assert "result_query" in df.columns
        assert "UNION" in df.iloc[0]["result_query"]
        assert "table1" in df.iloc[0]["result_query"]
        assert "table2" in df.iloc[0]["result_query"]

    def test_set_operations_with_mixed_special_cases(self):
        """Test set operations with mixed case and special characters in both ANSI and PostgreSQL dialects."""
        # Create queries with mixed case and special characters
        left_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT "UserId", "First-Name", "Email@Address" FROM "User.Profiles" WHERE "Status" = \'Active\''
                ]
            }
        )
        right_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT "UserId", "First-Name", "Email@Address" FROM "Admin#Users" WHERE "Role" = \'Super-Admin\''
                ]
            }
        )

        msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=left_df),
                "right": ServiceData(uri="", dataframe=right_df),
            }
        )

        # Test 1: UNION with PostgreSQL dialect
        config_pg = ServiceConfig(
            parameters={
                "database_dialect": "postgresql",
            }
        )

        result_union_pg = calculate_sql_tools.calculate_union_statement(msg, config_pg)
        query_union_pg = result_union_pg.data["output"].dataframe.iloc[0]["sql_query"]

        # Verify special characters and case are preserved in PostgreSQL
        assert '"UserId"' in query_union_pg
        assert '"First-Name"' in query_union_pg
        assert '"Email@Address"' in query_union_pg
        assert '"User.Profiles"' in query_union_pg
        assert '"Admin#Users"' in query_union_pg
        assert "UNION" in query_union_pg

        # Test 2: INTERSECT with ANSI dialect
        config_ansi = ServiceConfig(
            parameters={
                "database_dialect": "ansi",
            }
        )

        result_intersect_ansi = calculate_sql_tools.calculate_intersect_statement(
            msg, config_ansi
        )
        query_intersect_ansi = result_intersect_ansi.data["output"].dataframe.iloc[0][
            "sql_query"
        ]

        # Verify special characters and case are preserved in ANSI
        assert '"UserId"' in query_intersect_ansi
        assert '"First-Name"' in query_intersect_ansi
        assert '"Email@Address"' in query_intersect_ansi
        assert "INTERSECT" in query_intersect_ansi

        # Test 3: Complex chain with special characters
        # First create a more complex left query with aggregation
        complex_left_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT "Product#ID", "Product-Name", COUNT("Order@ID") as "Order Count" '
                    'FROM "Sales.Data" GROUP BY "Product#ID", "Product-Name"'
                ]
            }
        )
        complex_right_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT "Product#ID", "Product-Name", COUNT("Return@ID") as "Return Count" '
                    'FROM "Returns.Data" GROUP BY "Product#ID", "Product-Name"'
                ]
            }
        )

        complex_msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=complex_left_df),
                "right": ServiceData(uri="", dataframe=complex_right_df),
            }
        )

        # EXCEPT with special characters and aggregated data
        result_except = calculate_sql_tools.calculate_except_statement(
            complex_msg, config_pg
        )
        query_except = result_except.data["output"].dataframe.iloc[0]["sql_query"]

        # Verify complex special characters are handled
        assert '"Product#ID"' in query_except
        assert '"Product-Name"' in query_except
        assert '"Order@ID"' in query_except or '"Order Count"' in query_except
        assert '"Sales.Data"' in query_except
        assert '"Returns.Data"' in query_except
        assert "EXCEPT" in query_except

        # Test 4: UNION ALL with table names containing multiple special characters
        extreme_left_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT * FROM "Table-Name@2024.Q1" WHERE "Price$USD" > 100'
                ]
            }
        )
        extreme_right_df = pd.DataFrame(
            {
                "sql_query": [
                    'SELECT * FROM "Table-Name@2024.Q2" WHERE "Price$USD" > 100'
                ]
            }
        )

        extreme_msg = ServiceMessage(
            data={
                "left": ServiceData(uri="", dataframe=extreme_left_df),
                "right": ServiceData(uri="", dataframe=extreme_right_df),
            }
        )

        result_union_all = calculate_sql_tools.calculate_union_all_statement(
            extreme_msg, config_ansi
        )
        query_union_all = result_union_all.data["output"].dataframe.iloc[0]["sql_query"]

        # Verify extreme special characters are handled
        assert '"Table-Name@2024.Q1"' in query_union_all
        assert '"Table-Name@2024.Q2"' in query_union_all
        assert '"Price$USD"' in query_union_all
        assert "UNION ALL" in query_union_all
