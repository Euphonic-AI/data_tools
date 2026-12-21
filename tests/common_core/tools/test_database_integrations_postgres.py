# standard library
import pytest
import logging
from io import StringIO

# third party
import pandas as pd

# local
from common_core.tools import tools
import os
import base64
import json
from tests.common_core.tools.conftest import quick_sql

from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)

# Apply the set_postgres_secrets fixture to all tests in this module
pytestmark = pytest.mark.usefixtures("set_postgres_secrets")


def test_transform_database_raw_sql():
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "DROP TABLE IF EXISTS people",
        },
    )
    results = tools["transform_database_raw_sql"](msg, config)
    assert results.data["output"].dataframe["status_code"].values[0] == 200


def test_transform_database_raw_sql_fail():
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "alksdfjlkasdjf",
        },
    )
    with pytest.raises(Exception):
        tools["transform_database_raw_sql"](msg, config)


def test_retrieve_database_simple_with_parameters():
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "information_schema.tables",
            "database_column_names_list": [
                "table_catalog",
                "table_schema",
                "table_name",
                "table_type",
            ],
            "database_record_limit_int": 10,
            "database_filter_list": [
                {
                    "filter_column_name": "table_schema",
                    "filter_column_value": "'pg_catalog'",
                    "filter_operator": "=",
                    "filter_condition_str": "AND",
                },
                {
                    "filter_column_name": "table_name",
                    "filter_column_value": "'pg_settings'",
                    "filter_operator": "=",
                },
            ],
            "database_sort_list": [
                {"sort_column_name": "table_name", "sort_order": "ASC"},
                {"sort_column_name": "table_schema", "sort_order": "ASC"},
            ],
        },
    )
    results = tools["retrieve_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.columns.tolist() == [
        "table_catalog",
        "table_schema",
        "table_name",
        "table_type",
    ]
    assert results.data["output"].dataframe.shape[0] == 1


def test_retrieve_database_simple_minimum():
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "information_schema.tables",
        },
    )
    results = tools["retrieve_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape[0] > 0
    assert results.data["output"].dataframe.columns.tolist() == [
        "table_catalog",
        "table_schema",
        "table_name",
        "table_type",
        "self_referencing_column_name",
        "reference_generation",
        "user_defined_type_catalog",
        "user_defined_type_schema",
        "user_defined_type_name",
        "is_insertable_into",
        "is_typed",
        "commit_action",
    ]


def test_retrieve_database_data_raw_sql():
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": 'SELECT "table_catalog" FROM information_schema.tables LIMIT 10',
        },
    )
    results = tools["retrieve_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape[0] == 10
    assert results.data["output"].dataframe.columns.tolist() == [
        "table_catalog",
    ]


def test_store_database_data_append_to_existing_table():
    # Drop the table if it exists and create it
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE people (name VARCHAR(255), age INT, city VARCHAR(255))",
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "name": ["John", "Doe", "Jane"],
                        "age": [23, 34, 45],
                        "city": ["New York", "San Francisco", "Los Angeles"],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "people",
        },
    )

    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe["status_code"].values[0] == 200

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")


def test_store_database_data_existing_table():
    # Drop the table if it exists
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE people (name VARCHAR(255), age INT, city VARCHAR(255))",
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "name": ["John", "Doe", "Jane"],
                        "age": [23, 34, 45],
                        "city": ["New York", "San Francisco", "Los Angeles"],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "people",
        },
    )

    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe is not None

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")


def test_store_database_data_create_table_vector():
    # Drop the table if it exists
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")
    quick_sql("POSTGRES", "CREATE EXTENSION IF NOT EXISTS vector;")
    # Set the schema to public otherwise it will default to knowledge_store
    quick_sql("POSTGRES", "ALTER EXTENSION vector SET SCHEMA public;")

    quick_sql(
        "POSTGRES",
        "CREATE TABLE public.people (name VARCHAR(255), age INT, city VARCHAR(255), location_vector vector(3))",
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "name": ["John", "Doe", "Jane"],
                        "age": [23, 34, 45],
                        "city": ["New York", "San Francisco", "Los Angeles"],
                        "location_vector": [
                            [1, 2, 3],
                            [4, 5, 6],
                            [7, 8, 9],
                        ],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "public.people",
        },
    )

    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe is not None

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")


def test_retrieve_database_data_raw_sql_vector_search():
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")
    quick_sql("POSTGRES", "CREATE EXTENSION IF NOT EXISTS vector;")
    # Set the schema to public otherwise it will default to knowledge_store
    quick_sql("POSTGRES", "ALTER EXTENSION vector SET SCHEMA public;")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE people (name VARCHAR(255), age INT, city VARCHAR(255), location_vector vector(3))",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO people (name, age, city, location_vector) VALUES ('John', 23, 'New York', '[1, 2, 3]')",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO people (name, age, city, location_vector) VALUES ('Doe', 34, 'San Francisco', '[4, 5, 6]')",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO people (name, age, city, location_vector) VALUES ('Jane', 45, 'Los Angeles', '[7, 8, 9]')",
    )

    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM people WHERE 1-(location_vector <=> '[1, 2, 3]') = 1",
        },
    )
    results = tools["retrieve_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape[0] == 1
    assert results.data["output"].dataframe.columns.tolist() == [
        "name",
        "age",
        "city",
        "location_vector",
    ]
    assert results.data["output"].dataframe["name"].values[0] == "John"

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")


def test_store_database_data_with_schema():
    # Drop the table if it exists
    quick_sql("POSTGRES", "CREATE SCHEMA IF NOT EXISTS test")
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test.people")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test.people (name VARCHAR(255), age INT, city VARCHAR(255))",
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "name": ["John", "Doe", "Jane"],
                        "age": [23, 34, 45],
                        "city": ["New York", "San Francisco", "Los Angeles"],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "test.people",
        },
    )

    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe is not None

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test.people")


def test_store_database_data_alternate_mapping():
    # Drop the table if it exists and create it
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE people (name VARCHAR(255), age INT, city VARCHAR(255))",
    )

    msg = ServiceMessage(
        data={
            "output": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "name": ["John", "Doe", "Jane"],
                        "age": [23, 34, 45],
                        "city": ["New York", "San Francisco", "Los Angeles"],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "output"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "people",
        },
    )

    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe is not None

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")


def test_store_database_data_with_primary_keys():
    # Drop the table if it exists and create it with primary key
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS customers")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name VARCHAR(255), email VARCHAR(255))",
    )

    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "customer_id": [1, 2, 3],
                        "name": ["Alice", "Bob", "Charlie"],
                        "email": [
                            "alice@example.com",
                            "bob@example.com",
                            "charlie@example.com",
                        ],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "customers",
        },
    )

    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe["status_code"].values[0] == 200

    # Verify the primary key was created
    try:
        quick_sql(
            "POSTGRES",
            "INSERT INTO customers (customer_id, name, email) VALUES (1, 'Alice2', 'alice2@example.com')",
        )
        # This should fail due to primary key constraint
        assert False, "Expected primary key constraint violation"
    except Exception as e:
        # This is expected - primary key constraint is working
        assert "duplicate key" in str(e) or "UNIQUE constraint" in str(e)

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS customers")


def test_retrieve_database_data_in_value():
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")
    quick_sql("POSTGRES", "CREATE EXTENSION IF NOT EXISTS vector;")
    # Set the schema to public otherwise it will default to knowledge_store
    quick_sql("POSTGRES", "ALTER EXTENSION vector SET SCHEMA public;")

    quick_sql(
        "POSTGRES",
        "CREATE TABLE people (name VARCHAR(255), age INT, city VARCHAR(255), location_vector vector(3))",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO people (name, age, city, location_vector) VALUES ('John', 23, 'New York', '[1, 2, 3]')",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO people (name, age, city, location_vector) VALUES ('Doe', 34, 'San Francisco', '[4, 5, 6]')",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO people (name, age, city, location_vector) VALUES ('Jane', 45, 'Los Angeles', '[7, 8, 9]')",
    )

    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "people",
            "database_column_names_list": ["name", "age", "city", "location_vector"],
            "database_filter_list": [
                {
                    "filter_column_name": "location_vector",
                    "filter_column_value": "'[1, 2, 3]'",
                    "filter_operator": "IN",
                }
            ],
        },
    )
    results = tools["retrieve_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape[0] == 1
    assert results.data["output"].dataframe.columns.tolist() == [
        "name",
        "age",
        "city",
        "location_vector",
    ]
    assert results.data["output"].dataframe["name"].values[0] == "John"

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS people")


def test_transform_database_raw_sql_dynamic_queries():
    # Setup: Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_orders")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_orders (order_id VARCHAR(10) PRIMARY KEY, status VARCHAR(50), amount DECIMAL(10,2))",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO test_orders (order_id, status, amount) VALUES ('ORD001', 'pending', 100.00)",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO test_orders (order_id, status, amount) VALUES ('ORD002', 'pending', 200.00)",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO test_orders (order_id, status, amount) VALUES ('ORD003', 'shipped', 300.00)",
    )

    # Create DataFrame with SQL queries
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002", "REQ003"],
            "sql_query": [
                "UPDATE test_orders SET status = 'processed' WHERE order_id = 'ORD001'",
                "UPDATE test_orders SET status = 'processed' WHERE order_id = 'ORD002'",
                "DELETE FROM test_orders WHERE order_id = 'ORD003'",
            ],
            "other_data": ["data1", "data2", "data3"],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
        },
    )

    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify results
    assert len(result_df) == 3
    assert "record_id" in result_df.columns
    assert "status_code" in result_df.columns
    assert "status_message" in result_df.columns
    assert all(result_df["status_code"] == 200)
    assert result_df["record_id"].tolist() == [0, 1, 2]

    # Verify database changes
    verify_msg = ServiceMessage()
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM test_orders ORDER BY order_id",
        },
    )
    verify_results = tools["retrieve_database_data"](verify_msg, verify_config)
    verify_df = verify_results.data["output"].dataframe

    assert len(verify_df) == 2  # One record deleted
    assert all(verify_df["status"] == "processed")

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_orders")


def test_transform_database_raw_sql_dynamic_queries_with_record_id():
    # Setup: Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_products")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_products (product_id INT PRIMARY KEY, name VARCHAR(100), price DECIMAL(10,2))",
    )

    # Create DataFrame with record_id column
    input_df = pd.DataFrame(
        {
            "record_id": ["PROD001", "PROD002", "PROD003"],
            "sql_query": [
                "INSERT INTO test_products (product_id, name, price) VALUES (1, 'Product A', 10.99)",
                "INSERT INTO test_products (product_id, name, price) VALUES (2, 'Product B', 20.99)",
                "INSERT INTO test_products (product_id, name, price) VALUES (3, 'Product C', 30.99)",
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
        },
    )

    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify results use the provided record_id
    assert result_df["record_id"].tolist() == ["PROD001", "PROD002", "PROD003"]
    assert all(result_df["status_code"] == 200)

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_products")


def test_transform_database_raw_sql_dynamic_missing_column():
    # Create DataFrame without the specified column
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002"],
            "wrong_column": ["query1", "query2"],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",  # This column doesn't exist
        },
    )

    with pytest.raises(ValueError) as exc_info:
        tools["transform_database_raw_sql"](msg, config)

    assert "Column 'sql_query' does not exist" in str(exc_info.value)
    assert "Available columns: ['request_id', 'wrong_column']" in str(exc_info.value)


def test_transform_database_raw_sql_dynamic_empty_queries():
    # Setup: Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_table")
    quick_sql(
        "POSTGRES", "CREATE TABLE test_table (id INT PRIMARY KEY, value VARCHAR(50))"
    )

    # Create DataFrame with empty and null queries
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002", "REQ003", "REQ004"],
            "sql_query": [
                "INSERT INTO test_table (id, value) VALUES (1, 'test')",
                "",  # Empty string
                None,  # Null value
                "INSERT INTO test_table (id, value) VALUES (2, 'test2')",
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
        },
    )

    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify results
    assert len(result_df) == 4
    assert result_df.iloc[0]["status_code"] == 200  # Valid query
    assert result_df.iloc[1]["status_code"] == 400  # Empty string
    assert result_df.iloc[1]["status_message"] == "Empty or null SQL query"
    assert result_df.iloc[2]["status_code"] == 400  # Null value
    assert result_df.iloc[2]["status_message"] == "Empty or null SQL query"
    assert result_df.iloc[3]["status_code"] == 200  # Valid query

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_table")


def test_transform_database_raw_sql_dynamic_sql_errors():
    # Create DataFrame with invalid SQL queries
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002", "REQ003"],
            "sql_query": [
                "INSERT INTO nonexistent_table VALUES (1)",  # Table doesn't exist
                "INVALID SQL SYNTAX",  # Invalid syntax
                "SELECT * FROM another_nonexistent_table",  # Table doesn't exist
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
            "database_ignore_errors_bool": False,  # Should raise on first error
        },
    )

    with pytest.raises(Exception):
        tools["transform_database_raw_sql"](msg, config)


def test_transform_database_raw_sql_dynamic_ignore_errors():
    # Setup: Create one valid table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_valid_table")
    quick_sql("POSTGRES", "CREATE TABLE test_valid_table (id INT PRIMARY KEY)")

    # Create DataFrame with mix of valid and invalid queries
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002", "REQ003", "REQ004"],
            "sql_query": [
                "INSERT INTO test_valid_table (id) VALUES (1)",  # Valid
                "INSERT INTO nonexistent_table VALUES (1)",  # Invalid - table doesn't exist
                "INVALID SQL SYNTAX",  # Invalid syntax
                "INSERT INTO test_valid_table (id) VALUES (2)",  # Valid
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
            "database_ignore_errors_bool": True,  # Continue on errors
        },
    )

    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify results
    assert len(result_df) == 4
    assert result_df.iloc[0]["status_code"] == 200  # Valid query
    assert result_df.iloc[1]["status_code"] == 500  # Invalid query
    assert "Error executing SQL query (ignored)" in result_df.iloc[1]["status_message"]
    assert result_df.iloc[2]["status_code"] == 500  # Invalid query
    assert result_df.iloc[3]["status_code"] == 200  # Valid query

    # Verify that valid queries were executed
    verify_msg = ServiceMessage()
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT COUNT(*) as count FROM test_valid_table",
        },
    )
    verify_results = tools["retrieve_database_data"](verify_msg, verify_config)
    assert verify_results.data["output"].dataframe["count"].iloc[0] == 2

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_valid_table")


def test_transform_database_raw_sql_no_parameters_provided():
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            # Neither database_sql_query nor dataframe_sql_query_column_name provided
        },
    )

    with pytest.raises(ValueError) as exc_info:
        tools["transform_database_raw_sql"](msg, config)

    assert "Either 'database_sql_query' or 'dataframe_sql_query_column_name'" in str(
        exc_info.value
    )


def test_transform_database_raw_sql_dynamic_without_input_source():
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},  # No input source provided
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
        },
    )

    with pytest.raises(ValueError) as exc_info:
        tools["transform_database_raw_sql"](msg, config)

    assert "Either 'database_sql_query' or 'dataframe_sql_query_column_name'" in str(
        exc_info.value
    )


def test_transform_database_raw_sql_dynamic_with_index_as_record_id():
    # Setup: Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_index_table")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_index_table (id INT PRIMARY KEY, value VARCHAR(50))",
    )

    # Create DataFrame without record_id column (should use index)
    input_df = pd.DataFrame(
        {
            "sql_query": [
                "INSERT INTO test_index_table (id, value) VALUES (1, 'first')",
                "INSERT INTO test_index_table (id, value) VALUES (2, 'second')",
                "INSERT INTO test_index_table (id, value) VALUES (3, 'third')",
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
        },
    )

    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify results use index as record_id
    assert result_df["record_id"].tolist() == [0, 1, 2]
    assert all(result_df["status_code"] == 200)

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_index_table")


def test_fetch_connection_unsupported_database_type():
    """Test that _fetch_connection raises ValueError for unsupported database types."""
    from common_core.tools.database_integrations import _fetch_connection

    with pytest.raises(ValueError) as exc_info:
        _fetch_connection({"type": "mysql", "database": "test"})

    assert "ODBC connection type 'mysql' is not supported by this tool." in str(
        exc_info.value
    )


def test_fetch_connection_pyodbc_error():
    """Test that _fetch_connection handles pyodbc.Error properly."""
    from common_core.tools.database_integrations import _fetch_connection
    from unittest.mock import patch
    import pyodbc

    with patch(
        "common_core.tools.database_integrations.pyodbc.connect"
    ) as mock_connect:
        # Make pyodbc.connect raise a pyodbc.Error
        mock_connect.side_effect = pyodbc.Error("Connection failed")

        with pytest.raises(ValueError) as exc_info:
            _fetch_connection(
                {
                    "type": "postgres",
                    "database": "test",
                    "user": "user",
                    "password": "pass",
                    "host": "bad_host",
                    "port": "5432",
                }
            )

        assert "Error fetching connection: Connection failed" in str(exc_info.value)


def test_retrieve_database_data_like_ilike_operators():
    """Test LIKE and ILIKE operators in retrieve_database_data."""
    # Setup: Create test table with text data
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_like_table")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_like_table (
            id SERIAL PRIMARY KEY,
            name VARCHAR(100),
            description TEXT
        )
    """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_like_table (name, description) VALUES
        ('Apple', 'A red fruit'),
        ('Banana', 'A yellow fruit'),
        ('Cherry', 'A small red fruit'),
        ('Date', 'A sweet brown fruit')
    """,
    )

    # Test LIKE operator
    msg = ServiceMessage()
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "test_like_table",
            "database_filter_list": [
                {
                    "filter_column_name": "name",
                    "filter_operator": "LIKE",
                    "filter_column_value": "%a%",
                }
            ],
        }
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Should match 'Banana' and 'Date' (case-sensitive)
    assert len(result_df) == 2
    assert set(result_df["name"]) == {"Banana", "Date"}

    # Test ILIKE operator (case-insensitive)
    config.parameters["database_filter_list"] = [
        {
            "filter_column_name": "name",
            "filter_operator": "ILIKE",
            "filter_column_value": "%A%",
        }
    ]

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Should match 'Apple', 'Banana', and 'Date' (case-insensitive)
    assert len(result_df) == 3
    assert set(result_df["name"]) == {"Apple", "Banana", "Date"}

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_like_table")


def test_retrieve_database_data_like_without_wildcards():
    """Test LIKE and ILIKE operators without wildcards - should auto-add %."""
    # Setup: Create test table with text data
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_wildcard_table")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_wildcard_table (
            id SERIAL PRIMARY KEY,
            name VARCHAR(100),
            code VARCHAR(50)
        )
    """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_wildcard_table (name, code) VALUES
        ('Apple', 'APP_001'),
        ('Banana', 'BAN_002'),
        ('Cherry', 'CHE_003'),
        ('Date', 'DAT_004'),
        ('Elderberry', 'ELD_005')
    """,
    )

    msg = ServiceMessage()

    # Test 1: LIKE without wildcards - should auto-add %
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "test_wildcard_table",
            "database_filter_list": [
                {
                    "filter_column_name": "name",
                    "filter_operator": "LIKE",
                    "filter_column_value": "err",  # No wildcards
                }
            ],
        }
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Should match 'Cherry' and 'Elderberry' (contains 'err')
    assert len(result_df) == 2
    assert set(result_df["name"]) == {"Cherry", "Elderberry"}

    # Test 2: ILIKE without wildcards - should auto-add %
    config.parameters["database_filter_list"] = [
        {
            "filter_column_name": "name",
            "filter_operator": "ILIKE",
            "filter_column_value": "APP",  # No wildcards, different case
        }
    ]

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Should match 'Apple' (case-insensitive contains 'APP')
    assert len(result_df) == 1
    assert result_df["name"].iloc[0] == "Apple"

    # Test 3: LIKE with underscore wildcard - should not add %
    config.parameters["database_filter_list"] = [
        {
            "filter_column_name": "code",
            "filter_operator": "LIKE",
            "filter_column_value": "APP_00_",  # Has underscore wildcard
        }
    ]

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Should match only 'APP_001' (exact pattern match with _ as wildcard)
    assert len(result_df) == 1
    assert result_df["code"].iloc[0] == "APP_001"

    # Test 4: LIKE with existing % - should not add more %
    config.parameters["database_filter_list"] = [
        {
            "filter_column_name": "name",
            "filter_operator": "LIKE",
            "filter_column_value": "D%",  # Already has %
        }
    ]

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Should match only 'Date' (starts with 'D')
    assert len(result_df) == 1
    assert result_df["name"].iloc[0] == "Date"

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_wildcard_table")


def test_store_database_data_table_not_exists():
    """Test store_database_data when table doesn't exist."""
    # Ensure table doesn't exist
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS non_existent_table")

    input_df = pd.DataFrame({"id": [1, 2], "name": ["test1", "test2"]})

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "non_existent_table",
        },
    )

    # Should raise error about table not existing
    with pytest.raises(Exception) as exc_info:
        tools["store_database_data"](msg, config)

    assert "does not exist" in str(exc_info.value)


def test_transform_database_raw_sql_static_ignore_errors():
    """Test static SQL with ignore_errors=True (lines 1213-1217)."""
    # Setup: Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_error_table")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_error_table (id INT PRIMARY KEY, value VARCHAR(50))",
    )

    msg = ServiceMessage()
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "INVALID SQL STATEMENT",
            "database_ignore_errors_bool": True,
        }
    )

    # With ignore_errors=True, should return result with error info
    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Should have one row with error status
    assert len(result_df) == 1
    assert result_df.iloc[0]["status_code"] == 500
    assert "error" in result_df.iloc[0]["status_message"].lower()

    # Test without ignore_errors (should raise exception)
    config.parameters["database_ignore_errors_bool"] = False

    with pytest.raises(Exception):
        tools["transform_database_raw_sql"](msg, config)

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_error_table")


def test_transform_database_raw_sql_dynamic_engine_error():
    """Test dynamic SQL with engine errors and ignore_errors (lines 1477-1486)."""
    # Create input dataframe with invalid SQL
    input_df = pd.DataFrame(
        {
            "sql_query": [
                "SELECT 1",  # Valid
                "INVALID SQL STATEMENT",  # Invalid
                "SELECT 2",  # Valid
            ],
            "record_id": [1, 2, 3],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
            "dataframe_record_id_column_name": "record_id",
            "database_ignore_errors_bool": True,
        },
    )

    # With ignore_errors=True, should handle errors gracefully
    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Should have 3 rows
    assert len(result_df) == 3

    # First and third should succeed
    assert result_df.iloc[0]["status_code"] == 200
    assert result_df.iloc[2]["status_code"] == 200

    # Second should have error
    assert result_df.iloc[1]["status_code"] == 500
    assert "error" in result_df.iloc[1]["status_message"].lower()

    # Test without ignore_errors
    config.parameters["database_ignore_errors_bool"] = False

    # Should raise exception on invalid SQL
    with pytest.raises(Exception):
        tools["transform_database_raw_sql"](msg, config)


def test_transform_database_raw_sql_static_error_output():
    """Test static mode error output format (line 1507)."""
    msg = ServiceMessage()
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM absolutely_non_existent_table_12345",
            "database_ignore_errors_bool": True,
        }
    )

    # Execute with ignore_errors to capture error output
    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Check error output format
    assert len(result_df) == 1
    assert result_df.iloc[0]["status_code"] == 500

    # Error output should be a string containing error info
    error_output = result_df.iloc[0]["status_message"]
    assert isinstance(error_output, str)
    assert "error" in error_output.lower()
    assert "absolutely_non_existent_table_12345" in error_output


def test_transform_database_raw_sql_static_sql_error_ignore():
    """Test static SQL with SQL execution error and ignore_errors=True"""
    msg = ServiceMessage()
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM non_existent_table_xyz123",  # Query that will fail
            "database_ignore_errors_bool": True,
        }
    )

    # With ignore_errors=True, should return error DataFrame instead of raising
    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Should have one row with error status
    assert len(result_df) == 1
    assert result_df.iloc[0]["status_code"] == 500
    assert "Error executing SQL query (ignored)" in result_df.iloc[0]["status_message"]
    assert "non_existent_table_xyz123" in result_df.iloc[0]["status_message"]


def test_transform_database_raw_sql_dynamic_mixed_errors_ignore():
    """Test dynamic SQL with mixed valid and invalid queries and ignore_errors=True"""
    # Create a valid table first
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_ignore_errors_table")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_ignore_errors_table (id INT PRIMARY KEY, value TEXT)",
    )

    # Create input dataframe with mix of valid and invalid queries
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002", "REQ003", "REQ004", "REQ005"],
            "sql_query": [
                "INSERT INTO test_ignore_errors_table (id, value) VALUES (1, 'test1')",  # Valid
                "SELECT * FROM non_existent_table_abc456",  # Invalid - table doesn't exist
                "INSERT INTO test_ignore_errors_table (id, value) VALUES (2, 'test2')",  # Valid
                "INVALID SQL SYNTAX HERE",  # Invalid syntax
                "INSERT INTO test_ignore_errors_table (id, value) VALUES (3, 'test3')",  # Valid
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
            "database_ignore_errors_bool": True,
        },
    )

    # With ignore_errors=True, should process all queries and return status for each
    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Should have 5 rows with mixed success/error statuses
    assert len(result_df) == 5
    assert result_df.iloc[0]["status_code"] == 200  # Valid query
    assert result_df.iloc[1]["status_code"] == 500  # Invalid query
    assert "Error executing SQL query (ignored)" in result_df.iloc[1]["status_message"]
    assert "non_existent_table_abc456" in result_df.iloc[1]["status_message"]
    assert result_df.iloc[2]["status_code"] == 200  # Valid query
    assert result_df.iloc[3]["status_code"] == 500  # Invalid syntax
    assert result_df.iloc[4]["status_code"] == 200  # Valid query

    # Verify that valid queries were executed
    verify_msg = ServiceMessage()
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT COUNT(*) as count FROM test_ignore_errors_table",
        },
    )
    verify_results = tools["retrieve_database_data"](verify_msg, verify_config)
    assert verify_results.data["output"].dataframe["count"].iloc[0] == 3

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_ignore_errors_table")


def test_transform_database_raw_sql_invalid_port():
    """Test transform_database_raw_sql with invalid port connection."""
    msg = ServiceMessage()
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES_INVALID_PORT",
            "database_sql_query": "SELECT 1",
        }
    )

    # Should raise exception due to connection refused (port 5555)
    with pytest.raises(Exception) as exc_info:
        tools["transform_database_raw_sql"](msg, config)

    # The error message should indicate connection failure
    error_message = str(exc_info.value)
    assert (
        "connection" in error_message.lower()
        or "could not connect" in error_message.lower()
    )


def test_transform_database_raw_sql_invalid_user():
    """Test transform_database_raw_sql with invalid user credentials."""
    msg = ServiceMessage()
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES_INVALID_USER",
            "database_sql_query": "SELECT 1",
        }
    )

    # Should raise exception due to authentication failure
    with pytest.raises(Exception) as exc_info:
        tools["transform_database_raw_sql"](msg, config)

    # The error message should indicate authentication failure
    error_message = str(exc_info.value)
    assert (
        "authentication" in error_message.lower()
        or "password" in error_message.lower()
        or "user" in error_message.lower()
    )


def test_transform_database_raw_sql_invalid_connection_with_ignore_errors():
    """Test transform_database_raw_sql with invalid connections and ignore_errors=True."""
    # Test 1: Invalid port with ignore_errors=True
    msg = ServiceMessage()
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES_INVALID_PORT",
            "database_sql_query": "SELECT 1",
            "database_ignore_errors_bool": True,
        }
    )

    # With ignore_errors=True, should return error DataFrame instead of raising
    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Should have one row with error status
    assert len(result_df) == 1
    assert result_df.iloc[0]["status_code"] == 500
    # Check for connection error in the message
    assert "Error" in result_df.iloc[0]["status_message"]
    assert (
        "connection" in result_df.iloc[0]["status_message"].lower()
        or "refused" in result_df.iloc[0]["status_message"].lower()
    )

    # Test 2: Invalid port with ignore_errors=True
    config.parameters["database_connection_name"] = "POSTGRES_INVALID_PORT"

    # With ignore_errors=True, should return error DataFrame instead of raising
    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Should have one row with error status
    assert len(result_df) == 1
    assert result_df.iloc[0]["status_code"] == 500
    # Check for authentication error in the message
    assert "Error" in result_df.iloc[0]["status_message"]
    assert (
        "connection" in result_df.iloc[0]["status_message"].lower()
        or "refused" in result_df.iloc[0]["status_message"].lower()
    )


def test_retrieve_database_data_missing_type_field(monkeypatch):
    """Test retrieve_database_data when ODBC connection JSON is missing 'type' field."""
    # Create a test secret without 'type' field
    # Create connection JSON without 'type' field
    postgres_no_type = {
        "host": "localhost",
        "port": 5432,
        "database": "default",
        "user": "postgres",
        "password": "postgres",
    }
    postgres_secret_no_type = json.dumps(postgres_no_type)
    encoded_no_type = base64.b64encode(postgres_secret_no_type.encode("utf-8")).decode(
        "utf-8"
    )

    monkeypatch.setenv("POSTGRES_NO_TYPE", encoded_no_type)

    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES_NO_TYPE",
            "database_table_name": "INFORMATION_SCHEMA.tables",
        },
    )

    # Should raise ValueError about missing 'type' field
    with pytest.raises(ValueError) as exc_info:
        tools["retrieve_database_data"](msg, config)

    assert "No connection type found in the ODBC connection JSON" in str(exc_info.value)
    assert "Please provide a valid 'type' key" in str(exc_info.value)


def test_store_database_data_with_nan_null_values():
    """Test store_database_data where the result contains nan/null values."""
    # Drop the table if it exists and create it
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_null_values")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_null_values (id INT PRIMARY KEY, name VARCHAR(255), value FLOAT, description TEXT)",
    )

    # Create DataFrame with nan/null values
    import numpy as np

    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "id": [1, 2, 3, 4, 5],
                        "name": ["Item1", None, "Item3", "Item4", "Item5"],
                        "value": [10.5, np.nan, 30.0, np.nan, 50.5],
                        "description": ["Test1", "Test2", None, np.nan, "Test5"],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "test_null_values",
        },
    )

    # Should successfully insert data with nulls
    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe["status_code"].values[0] == 200

    # Verify the data was inserted correctly with nulls
    verify_msg = ServiceMessage()
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM test_null_values ORDER BY id",
        },
    )
    verify_results = tools["retrieve_database_data"](verify_msg, verify_config)
    verify_df = verify_results.data["output"].dataframe

    # Check that the data was inserted correctly
    assert len(verify_df) == 5
    assert verify_df.iloc[0]["name"] == "Item1"
    assert pd.isna(verify_df.iloc[1]["name"])  # NULL should be read as NaN
    assert verify_df.iloc[0]["value"] == 10.5
    assert pd.isna(verify_df.iloc[1]["value"])  # NaN should remain NaN
    assert pd.isna(verify_df.iloc[3]["value"])  # NaN should remain NaN
    assert verify_df.iloc[0]["description"] == "Test1"
    assert pd.isna(verify_df.iloc[2]["description"])  # NULL should be read as NaN
    assert pd.isna(verify_df.iloc[3]["description"])  # NaN should remain NaN

    # cleanup after test
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_null_values")


def test_extra_parameters_in_connection():
    """Test that extra_parameters are added to the connection string."""
    from common_core.tools.database_integrations import _fetch_connection
    from unittest.mock import patch, MagicMock
    import pyodbc

    # Create a mock connection object
    mock_connection = MagicMock(spec=pyodbc.Connection)

    # Test 1: Basic extra_parameters with postgres connection
    with patch(
        "common_core.tools.database_integrations.pyodbc.connect"
    ) as mock_connect:
        mock_connect.return_value = mock_connection

        conn_json = {
            "type": "postgres",
            "host": "localhost",
            "port": "5432",
            "database": "testdb",
            "user": "testuser",
            "password": "testpass",
            "extra_parameters": {
                "sslmode": "require",
                "connect_timeout": "10",
                "application_name": "my_app",
            },
        }

        # Call _fetch_connection
        _fetch_connection(conn_json)

        # Verify pyodbc.connect was called with the correct connection string
        mock_connect.assert_called_once()
        connection_string = mock_connect.call_args[0][0]

        # Check that extra parameters are in the connection string
        assert "sslmode=require;" in connection_string
        assert "connect_timeout=10;" in connection_string
        assert "application_name=my_app;" in connection_string

    # Test 3: No extra_parameters should work normally
    with patch(
        "common_core.tools.database_integrations.pyodbc.connect"
    ) as mock_connect:
        mock_connect.return_value = mock_connection

        conn_json = {
            "type": "postgres",
            "host": "localhost",
            "port": "5432",
            "database": "testdb",
            "user": "testuser",
            "password": "testpass",
        }

        # Call _fetch_connection
        _fetch_connection(conn_json)

        # Verify pyodbc.connect was called
        mock_connect.assert_called_once()
        connection_string = mock_connect.call_args[0][0]

        # Check that no extra parameters are in the connection string
        assert "sslmode=" not in connection_string
        assert "connect_timeout=" not in connection_string

    # Test 4: Extra parameters with special characters in values
    with patch(
        "common_core.tools.database_integrations.pyodbc.connect"
    ) as mock_connect:
        mock_connect.return_value = mock_connection

        conn_json = {
            "type": "postgres",
            "host": "localhost",
            "port": "5432",
            "database": "testdb",
            "user": "testuser",
            "password": "testpass",
            "extra_parameters": {
                "application_name": "My App v2.0",
                "options": "-c statement_timeout=5000",
                "search_path": "public,myschema",
            },
        }

        # Call _fetch_connection
        _fetch_connection(conn_json)

        # Verify pyodbc.connect was called with the correct connection string
        mock_connect.assert_called_once()
        connection_string = mock_connect.call_args[0][0]

        # Check that extra parameters are in the connection string with special characters
        assert "application_name=My App v2.0;" in connection_string
        assert "options=-c statement_timeout=5000;" in connection_string
        assert "search_path=public,myschema;" in connection_string

    # Test 5: Empty extra_parameters dictionary should be handled
    with patch(
        "common_core.tools.database_integrations.pyodbc.connect"
    ) as mock_connect:
        mock_connect.return_value = mock_connection

        conn_json = {
            "type": "postgres",
            "host": "localhost",
            "port": "5432",
            "database": "testdb",
            "user": "testuser",
            "password": "testpass",
            "extra_parameters": {},  # Empty dict
        }

        # Call _fetch_connection - should work without adding any parameters
        _fetch_connection(conn_json)

        # Verify pyodbc.connect was called
        mock_connect.assert_called_once()


def test_extra_parameters_integration(monkeypatch, disable_db_cache):
    """Test that extra_parameters are correctly passed through in integration scenario."""
    # This test verifies the integration without requiring actual database connection
    # It uses mocking to validate that parameters would be passed correctly
    from unittest.mock import patch, MagicMock
    import pyodbc

    # Create the mock secret value as a JSON string (as expected by the code)
    mock_secret_value = json.dumps(
        {
            "type": "postgres",
            "host": "localhost",
            "port": 5432,
            "database": "default",
            "user": "postgres",
            "password": "postgres",
            "extra_parameters": {
                "application_name": "test_suite",
                "connect_timeout": "30",
            },
        }
    )
    monkeypatch.setenv(
        "POSTGRES_WITH_EXTRA",
        base64.b64encode(mock_secret_value.encode("utf-8")).decode("utf-8"),
    )

    with patch(
        "common_core.tools.database_integrations.pyodbc.connect"
    ) as mock_connect:
        # Create a mock connection and cursor
        mock_connection = MagicMock(spec=pyodbc.Connection)
        mock_cursor = MagicMock()
        mock_connection.cursor.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [("test_suite",)]
        mock_cursor.description = [("app_name",)]
        mock_connect.return_value = mock_connection

        # Now test using the retrieve_database_data function
        msg = ServiceMessage()
        config = ServiceConfig(
            input_sources={},
            parameters={
                "database_connection_name": "POSTGRES_WITH_EXTRA",
                "database_sql_query": "SELECT current_setting('application_name') as app_name",
            },
        )

        # Execute - this should use our mocked connection with extra_parameters
        results = tools["retrieve_database_data"](msg, config)

        # Verify the connection was created with extra_parameters
        mock_connect.assert_called_once()
        connection_string = mock_connect.call_args[0][0]

        # Check that extra parameters are in the connection string
        assert "application_name=test_suite;" in connection_string
        assert "connect_timeout=30;" in connection_string

        # Verify the result
        result_df = results.data["output"].dataframe
        assert len(result_df) == 1
        assert result_df["app_name"].iloc[0] == "test_suite"


def test_database_objects_with_special_characters():
    """Test creating and using database objects with special characters in names."""
    # Test table names with special characters
    special_table_names = [
        '"table-with-dashes"',
        '"table_with_underscores"',
        '"table.with.dots"',
        '"table with spaces"',
        '"table@with@at@signs"',
        '"table#with#hash"',
        '"table$with$dollar"',
    ]

    for table_name in special_table_names:
        # Drop table if exists
        quick_sql("POSTGRES", f"DROP TABLE IF EXISTS {table_name}")

        # Create table with special characters
        quick_sql(
            "POSTGRES",
            f"CREATE TABLE {table_name} (id INT PRIMARY KEY, value VARCHAR(100))",
        )

        # Insert data
        quick_sql(
            "POSTGRES", f"INSERT INTO {table_name} (id, value) VALUES (1, 'test_value')"
        )

        # Test retrieve_database_data with special table name
        msg = ServiceMessage()
        config = ServiceConfig(
            input_sources={},
            parameters={
                "database_connection_name": "POSTGRES",
                "database_table_name": table_name,
                "database_column_names_list": ["id", "value"],
            },
        )

        results = tools["retrieve_database_data"](msg, config)
        assert results.data["output"].dataframe is not None
        assert len(results.data["output"].dataframe) == 1
        assert results.data["output"].dataframe.iloc[0]["value"] == "test_value"

        # Cleanup
        quick_sql("POSTGRES", f"DROP TABLE IF EXISTS {table_name}")

    # Test column names with special characters
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_special_columns")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_special_columns (
            id INT PRIMARY KEY,
            "column-with-dashes" VARCHAR(50),
            "column with spaces" VARCHAR(50),
            "column.with.dots" VARCHAR(50),
            "column@special" VARCHAR(50)
        )
        """,
    )

    # Store data with special column names
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "id": [1, 2],
                        "column-with-dashes": ["value1", "value2"],
                        "column with spaces": ["space1", "space2"],
                        "column.with.dots": ["dot1", "dot2"],
                        "column@special": ["special1", "special2"],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "test_special_columns",
        },
    )

    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe["status_code"].values[0] == 200

    # Retrieve and verify
    verify_msg = ServiceMessage()
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM test_special_columns ORDER BY id",
        },
    )
    verify_results = tools["retrieve_database_data"](verify_msg, verify_config)
    verify_df = verify_results.data["output"].dataframe

    assert len(verify_df) == 2
    assert verify_df.iloc[0]["column-with-dashes"] == "value1"
    assert verify_df.iloc[0]["column with spaces"] == "space1"
    assert verify_df.iloc[0]["column.with.dots"] == "dot1"
    assert verify_df.iloc[0]["column@special"] == "special1"

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_special_columns")


def test_store_database_data_with_single_quotes():
    """Test storing data where input columns contain single quotes."""
    # Drop and create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_single_quotes")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_single_quotes (id INT PRIMARY KEY, name VARCHAR(255), description TEXT, notes TEXT)",
    )

    # Create DataFrame with single quotes in values
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="",
                dataframe=pd.DataFrame(
                    {
                        "id": [1, 2, 3, 4, 5],
                        "name": [
                            "O'Brien",
                            "McDonald's Restaurant",
                            "It's a test",
                            "John's and Mary's Place",
                            "Quote's everywhere's",
                        ],
                        "description": [
                            "Customer O'Brien's order",
                            "Location: McDonald's on 5th",
                            "Testing single quote's handling",
                            "Owner's name is O'Connor",
                            "Multiple quote's in text's",
                        ],
                        "notes": [
                            "Don't forget the apostrophe",
                            "Can't wait to test this",
                            "Shouldn't be a problem",
                            "Won't cause issues",
                            "Couldn't be easier",
                        ],
                    }
                ),
            )
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "test_single_quotes",
        },
    )

    # Store the data
    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe["status_code"].values[0] == 200

    # Verify data was stored correctly
    verify_msg = ServiceMessage()
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM test_single_quotes ORDER BY id",
        },
    )
    verify_results = tools["retrieve_database_data"](verify_msg, verify_config)
    verify_df = verify_results.data["output"].dataframe

    # Check all rows were inserted correctly with single quotes preserved
    assert len(verify_df) == 5
    assert verify_df.iloc[0]["name"] == "O'Brien"
    assert verify_df.iloc[1]["name"] == "McDonald's Restaurant"
    assert verify_df.iloc[2]["name"] == "It's a test"
    assert verify_df.iloc[3]["name"] == "John's and Mary's Place"
    assert verify_df.iloc[4]["name"] == "Quote's everywhere's"

    assert verify_df.iloc[0]["description"] == "Customer O'Brien's order"
    assert verify_df.iloc[1]["description"] == "Location: McDonald's on 5th"
    assert verify_df.iloc[2]["description"] == "Testing single quote's handling"
    assert verify_df.iloc[3]["description"] == "Owner's name is O'Connor"
    assert verify_df.iloc[4]["description"] == "Multiple quote's in text's"

    assert verify_df.iloc[0]["notes"] == "Don't forget the apostrophe"
    assert verify_df.iloc[1]["notes"] == "Can't wait to test this"
    assert verify_df.iloc[2]["notes"] == "Shouldn't be a problem"
    assert verify_df.iloc[3]["notes"] == "Won't cause issues"
    assert verify_df.iloc[4]["notes"] == "Couldn't be easier"

    # Test with SQL queries containing single quotes
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_quotes_query")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_quotes_query (id INT PRIMARY KEY, status VARCHAR(50))",
    )
    quick_sql(
        "POSTGRES",
        "INSERT INTO test_quotes_query (id, status) VALUES (1, 'pending'), (2, 'pending')",
    )

    # Test transform_database_raw_sql with single quotes in dynamic queries
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002"],
            "sql_query": [
                "UPDATE test_quotes_query SET status = 'O''Brien''s order' WHERE id = 1",
                "UPDATE test_quotes_query SET status = 'McDonald''s complete' WHERE id = 2",
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
        },
    )

    results = tools["transform_database_raw_sql"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify queries executed successfully
    assert len(result_df) == 2
    assert all(result_df["status_code"] == 200)

    # Verify the updates worked correctly
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM test_quotes_query ORDER BY id",
        },
    )
    verify_results = tools["retrieve_database_data"](ServiceMessage(), verify_config)
    verify_df = verify_results.data["output"].dataframe

    assert verify_df.iloc[0]["status"] == "O'Brien's order"
    assert verify_df.iloc[1]["status"] == "McDonald's complete"

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_single_quotes")
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_quotes_query")


def test_column_name_auto_quoting():
    """Test that column names are automatically quoted to handle special characters and reserved words."""
    # Test with column names that are PostgreSQL reserved words and special characters
    test_table_name = "test_auto_quoting"

    # Drop table if exists
    quick_sql("POSTGRES", f'DROP TABLE IF EXISTS "{test_table_name}"')

    # Create table with columns that need quoting:
    # - Reserved words: "user", "order", "group", "select"
    # - Special characters: spaces, dashes, dots
    # - Mixed case that needs preserving
    quick_sql(
        "POSTGRES",
        f"""
        CREATE TABLE "{test_table_name}" (
            id INT PRIMARY KEY,
            "user" VARCHAR(50),
            "order" INT,
            "group" VARCHAR(50),
            "select" VARCHAR(50),
            "First Name" VARCHAR(50),
            "last-name" VARCHAR(50),
            "email.address" VARCHAR(100),
            "Age(Years)" INT,
            "Salary$Amount" DECIMAL(10,2)
        )
        """,
    )

    # Test 1: Store data with auto-quoting of column names
    test_data = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "user": ["admin", "guest", "moderator"],
            "order": [1, 2, 3],
            "group": ["admins", "users", "mods"],
            "select": ["all", "some", "none"],
            "First Name": ["John", "Jane", "Bob"],
            "last-name": ["Doe", "Smith", "Johnson"],
            "email.address": [
                "john@example.com",
                "jane@example.com",
                "bob@example.com",
            ],
            "Age(Years)": [30, 25, 35],
            "Salary$Amount": [75000.50, 65000.75, 85000.00],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=test_data)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": test_table_name,
        },
    )

    # Store the data - column names should be auto-quoted
    results = tools["store_database_data"](msg, config)
    assert results.data["output"].dataframe["status_code"].values[0] == 200

    # Test 2: Retrieve data with specific columns - should auto-quote column names
    retrieve_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": test_table_name,
            "database_column_names_list": [
                "user",
                "order",
                "First Name",
                "email.address",
            ],
        },
    )

    retrieve_results = tools["retrieve_database_data"](
        ServiceMessage(), retrieve_config
    )
    retrieved_df = retrieve_results.data["output"].dataframe

    assert len(retrieved_df) == 3
    assert "user" in retrieved_df.columns
    assert "order" in retrieved_df.columns
    assert "First Name" in retrieved_df.columns
    assert "email.address" in retrieved_df.columns
    assert retrieved_df["user"].tolist() == ["admin", "guest", "moderator"]

    # Test 3: Retrieve with filter on reserved word column - should auto-quote
    filter_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": test_table_name,
            "database_filter_list": [
                {
                    "filter_column_name": "group",
                    "filter_operator": "=",
                    "filter_column_value": "'admins'",
                }
            ],
        },
    )

    filter_results = tools["retrieve_database_data"](ServiceMessage(), filter_config)
    filtered_df = filter_results.data["output"].dataframe

    assert len(filtered_df) == 1
    assert filtered_df["user"].iloc[0] == "admin"

    # Test 4: Retrieve with sort on special character column - should auto-quote
    sort_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": test_table_name,
            "database_sort_list": [
                {"sort_column_name": "Salary$Amount", "sort_order": "DESC"}
            ],
        },
    )

    sort_results = tools["retrieve_database_data"](ServiceMessage(), sort_config)
    sorted_df = sort_results.data["output"].dataframe

    assert len(sorted_df) == 3
    assert sorted_df["First Name"].iloc[0] == "Bob"  # Highest salary
    assert sorted_df["First Name"].iloc[2] == "Jane"  # Lowest salary

    # Test 5: Test with schema-qualified table name
    schema_table_name = "public.test_schema_quoting"
    # The tool should handle schema.table format automatically
    quick_sql("POSTGRES", 'DROP TABLE IF EXISTS "public"."test_schema_quoting"')
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE "public"."test_schema_quoting" (
            id INT PRIMARY KEY,
            "column-with-dash" VARCHAR(50)
        )
        """,
    )

    schema_data = pd.DataFrame({"id": [1], "column-with-dash": ["test value"]})

    schema_msg = ServiceMessage(
        data={"input": ServiceData(uri="", dataframe=schema_data)}
    )
    schema_config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": schema_table_name,
        },
    )

    schema_results = tools["store_database_data"](schema_msg, schema_config)
    assert schema_results.data["output"].dataframe["status_code"].values[0] == 200

    # Verify the data was stored correctly
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": 'SELECT * FROM "public"."test_schema_quoting"',
        },
    )
    verify_results = tools["retrieve_database_data"](ServiceMessage(), verify_config)
    verify_df = verify_results.data["output"].dataframe

    assert len(verify_df) == 1
    assert verify_df["column-with-dash"].iloc[0] == "test value"

    # Test 6: Test that already-quoted names are handled correctly
    already_quoted_table = '"already_quoted_table"'
    quick_sql("POSTGRES", f"DROP TABLE IF EXISTS {already_quoted_table}")
    quick_sql(
        "POSTGRES",
        f"""
        CREATE TABLE {already_quoted_table} (
            id INT PRIMARY KEY,
            name VARCHAR(50)
        )
        """,
    )

    quoted_data = pd.DataFrame({"id": [1], "name": ["test"]})

    quoted_msg = ServiceMessage(
        data={"input": ServiceData(uri="", dataframe=quoted_data)}
    )
    quoted_config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": already_quoted_table,
        },
    )

    quoted_results = tools["store_database_data"](quoted_msg, quoted_config)
    assert quoted_results.data["output"].dataframe["status_code"].values[0] == 200

    # Cleanup
    quick_sql("POSTGRES", f'DROP TABLE IF EXISTS "{test_table_name}"')
    quick_sql("POSTGRES", 'DROP TABLE IF EXISTS "public"."test_schema_quoting"')
    quick_sql("POSTGRES", f"DROP TABLE IF EXISTS {already_quoted_table}")


def test_retrieve_database_data_from_dataframe_column():
    """Test retrieve_database_data using SQL query from DataFrame column."""
    # Setup: Create test table with data
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_query_column")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_query_column (
            id INT PRIMARY KEY,
            name VARCHAR(100),
            category VARCHAR(50),
            value INT
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_query_column (id, name, category, value) VALUES
        (1, 'Item1', 'A', 100),
        (2, 'Item2', 'B', 200),
        (3, 'Item3', 'A', 300),
        (4, 'Item4', 'C', 400),
        (5, 'Item5', 'B', 500)
        """,
    )

    # Create DataFrame with SQL query in a column
    query_df = pd.DataFrame(
        {
            "query_text": [
                "SELECT * FROM test_query_column WHERE category = 'A' ORDER BY id"
            ]
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
        },
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify results - single row without record_id_column should NOT add record_id
    # This maintains backward compatibility
    assert len(result_df) == 2
    assert "record_id" not in result_df.columns  # No record_id for single-row queries
    assert result_df["id"].tolist() == [1, 3]
    assert result_df["name"].tolist() == ["Item1", "Item3"]
    assert result_df["category"].tolist() == ["A", "A"]
    assert result_df["value"].tolist() == [100, 300]

    # No sql_status when ignore_errors is not set
    assert "sql_status" not in results.data

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_query_column")


def test_retrieve_database_data_from_dataframe_column_empty_dataframe():
    """Test retrieve_database_data with empty DataFrame - returns empty output."""
    # Create empty DataFrame
    empty_df = pd.DataFrame({"query_text": []})

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=empty_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
        },
    )

    # Empty input should return empty output (no queries to execute)
    results = tools["retrieve_database_data"](msg, config)
    output_df = results.data["output"].dataframe
    assert output_df.shape[0] == 0


def test_retrieve_database_data_from_dataframe_column_multiple_rows():
    """Test retrieve_database_data with multiple rows - executes all queries."""
    # Setup: Create test tables with data
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_multi_a")
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_multi_b")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_multi_a (
            id INT PRIMARY KEY,
            name VARCHAR(100)
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_multi_b (
            id INT PRIMARY KEY,
            name VARCHAR(100)
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_multi_a (id, name) VALUES
        (1, 'A1'),
        (2, 'A2')
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_multi_b (id, name) VALUES
        (3, 'B1'),
        (4, 'B2')
        """,
    )

    # Create DataFrame with multiple queries
    multi_df = pd.DataFrame(
        {
            "query_text": [
                "SELECT id, name FROM test_multi_a ORDER BY id",
                "SELECT id, name FROM test_multi_b ORDER BY id",
            ]
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=multi_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
        },
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify combined results - no record_id since no record_id_column provided
    assert len(result_df) == 4
    assert (
        "record_id" not in result_df.columns
    )  # Only added when record_id_column is specified
    assert result_df["id"].tolist() == [1, 2, 3, 4]
    assert result_df["name"].tolist() == ["A1", "A2", "B1", "B2"]

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_multi_a")
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_multi_b")


def test_retrieve_database_data_zero_records_with_ignore_errors_true():
    """Test retrieve_database_data with empty DataFrame and ignore_errors=True.

    When ignore_errors is True, the tool should return empty output and empty sql_status
    since there are no queries to execute.
    """
    # Create empty DataFrame
    empty_df = pd.DataFrame({"query_text": []})

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=empty_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
            "database_ignore_errors_bool": True,
        },
    )

    # Empty input should return empty output (no queries to execute)
    results = tools["retrieve_database_data"](msg, config)

    # Verify output DataFrame is empty
    output_df = results.data["output"].dataframe
    assert output_df.shape[0] == 0

    # Verify sql_status DataFrame is empty (no queries = no status)
    sql_status = results.data["sql_status"].dataframe
    assert sql_status.shape[0] == 0


def test_retrieve_database_data_from_dataframe_column_missing_column():
    """Test retrieve_database_data with missing column - should raise error."""
    # Create DataFrame without the specified column
    wrong_df = pd.DataFrame({"wrong_column": ["SELECT * FROM table1"]})

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=wrong_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
        },
    )

    with pytest.raises(ValueError) as exc_info:
        tools["retrieve_database_data"](msg, config)

    assert "Column 'query_text' does not exist" in str(exc_info.value)
    assert "Available columns: ['wrong_column']" in str(exc_info.value)


def test_retrieve_database_data_from_dataframe_column_null_query():
    """Test retrieve_database_data with null/empty query - raises error without ignore_errors."""
    # Test with None/null value - should raise error when ignore_errors is False
    null_df = pd.DataFrame({"query_text": [None]})

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=null_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
        },
    )

    with pytest.raises(ValueError) as exc_info:
        tools["retrieve_database_data"](msg, config)

    assert "empty or null" in str(exc_info.value).lower()

    # Test with empty string - should also raise error
    empty_str_df = pd.DataFrame({"query_text": [""]})

    msg2 = ServiceMessage(data={"input": ServiceData(uri="", dataframe=empty_str_df)})
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
        },
    )

    with pytest.raises(ValueError) as exc_info2:
        tools["retrieve_database_data"](msg2, config2)

    assert "empty or null" in str(exc_info2.value).lower()


def test_retrieve_database_data_multi_row_with_record_id_column():
    """Test multi-row queries using custom record_id column."""
    # Setup: Create test table with data
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_record_id")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_record_id (
            id INT PRIMARY KEY,
            region VARCHAR(50),
            value INT
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_record_id (id, region, value) VALUES
        (1, 'east', 100),
        (2, 'east', 200),
        (3, 'west', 300),
        (4, 'west', 400)
        """,
    )

    # Create DataFrame with custom record_id column
    query_df = pd.DataFrame(
        {
            "query_id": ["east_query", "west_query"],
            "query_text": [
                "SELECT id, region, value FROM test_record_id WHERE region = 'east' ORDER BY id",
                "SELECT id, region, value FROM test_record_id WHERE region = 'west' ORDER BY id",
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
            "database_record_id_column_name": "query_id",
        },
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify results use custom record_id values
    assert len(result_df) == 4
    assert "record_id" in result_df.columns
    assert result_df["record_id"].tolist() == [
        "east_query",
        "east_query",
        "west_query",
        "west_query",
    ]
    # Verify actual data content
    assert result_df["id"].tolist() == [1, 2, 3, 4]
    assert result_df["region"].tolist() == ["east", "east", "west", "west"]
    assert result_df["value"].tolist() == [100, 200, 300, 400]

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_record_id")


def test_retrieve_database_data_multi_row_missing_record_id_column():
    """Test multi-row queries with non-existent record_id column falls back to index."""
    # Setup: Create test table with data
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_missing_record_id")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_missing_record_id (
            id INT PRIMARY KEY,
            name VARCHAR(100)
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_missing_record_id (id, name) VALUES
        (1, 'First'),
        (2, 'Second')
        """,
    )

    # Create DataFrame WITHOUT the specified record_id column
    query_df = pd.DataFrame(
        {
            "query_text": [
                "SELECT id, name FROM test_missing_record_id WHERE id = 1",
                "SELECT id, name FROM test_missing_record_id WHERE id = 2",
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
            "database_record_id_column_name": "non_existent_column",  # Column doesn't exist
        },
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Should fall back to using index as record_id
    assert len(result_df) == 2
    assert "record_id" in result_df.columns
    assert result_df["record_id"].tolist() == [0, 1]  # Index values
    assert result_df["id"].tolist() == [1, 2]
    assert result_df["name"].tolist() == ["First", "Second"]

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_missing_record_id")


def test_retrieve_database_data_multi_row_schema_mismatch():
    """Test multi-row queries with incompatible schemas raises error."""
    # Setup: Create two tables with different schemas
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_schema_a")
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_schema_b")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_schema_a (
            id INT PRIMARY KEY,
            name VARCHAR(100)
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_schema_b (
            id INT PRIMARY KEY,
            value INT
        )
        """,
    )
    quick_sql("POSTGRES", "INSERT INTO test_schema_a (id, name) VALUES (1, 'A1')")
    quick_sql("POSTGRES", "INSERT INTO test_schema_b (id, value) VALUES (1, 100)")

    # Create DataFrame with queries returning different schemas
    query_df = pd.DataFrame(
        {
            "query_text": [
                "SELECT id, name FROM test_schema_a",
                "SELECT id, value FROM test_schema_b",  # Different columns!
            ]
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
        },
    )

    # Should raise error due to schema mismatch
    with pytest.raises(ValueError) as exc_info:
        tools["retrieve_database_data"](msg, config)

    assert (
        "schema" in str(exc_info.value).lower()
        or "column" in str(exc_info.value).lower()
    )

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_schema_a")
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_schema_b")


def test_retrieve_database_data_multi_row_mixed_errors():
    """Test multi-row with mix of valid/invalid queries using ignore_errors=True."""
    # Setup: Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_mixed_errors")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_mixed_errors (
            id INT PRIMARY KEY,
            name VARCHAR(100)
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_mixed_errors (id, name) VALUES
        (1, 'Valid1'),
        (2, 'Valid2')
        """,
    )

    # Create DataFrame with mix of valid and invalid queries
    query_df = pd.DataFrame(
        {
            "query_id": ["valid_query", "invalid_query", "valid_query_2"],
            "query_text": [
                "SELECT id, name FROM test_mixed_errors WHERE id = 1",
                "SELECT * FROM non_existent_table_xyz",  # Invalid - table doesn't exist
                "SELECT id, name FROM test_mixed_errors WHERE id = 2",
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
            "database_record_id_column_name": "query_id",
            "database_ignore_errors_bool": True,
        },
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe
    status_df = results.data["sql_status"].dataframe

    # Verify valid results are returned
    assert len(result_df) == 2
    assert result_df["record_id"].tolist() == ["valid_query", "valid_query_2"]
    assert result_df["id"].tolist() == [1, 2]
    assert result_df["name"].tolist() == ["Valid1", "Valid2"]

    # Verify sql_status shows all 3 queries
    assert len(status_df) == 3
    assert status_df["record_id"].tolist() == [
        "valid_query",
        "invalid_query",
        "valid_query_2",
    ]
    assert status_df["status"].tolist() == ["success", "error", "success"]
    # Error message should be present for the invalid query
    assert pd.notna(
        status_df.loc[
            status_df["record_id"] == "invalid_query", "error_message"
        ].values[0]
    )

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_mixed_errors")


def test_retrieve_database_data_multi_row_null_query_with_ignore_errors():
    """Test multi-row handles null/empty queries with ignore_errors=True."""
    # Setup: Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_null_mixed")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_null_mixed (
            id INT PRIMARY KEY,
            name VARCHAR(100)
        )
        """,
    )
    quick_sql("POSTGRES", "INSERT INTO test_null_mixed (id, name) VALUES (1, 'Test1')")

    # Create DataFrame with mix of valid, null, and empty queries
    query_df = pd.DataFrame(
        {
            "query_id": ["valid", "null_query", "empty_query"],
            "query_text": [
                "SELECT id, name FROM test_null_mixed",
                None,  # Null query
                "",  # Empty query
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
            "database_record_id_column_name": "query_id",
            "database_ignore_errors_bool": True,
        },
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe
    status_df = results.data["sql_status"].dataframe

    # Verify only valid query results are returned
    assert len(result_df) == 1
    assert result_df["record_id"].tolist() == ["valid"]
    assert result_df["id"].tolist() == [1]

    # Verify sql_status shows errors for null/empty queries
    assert len(status_df) == 3
    valid_status = status_df[status_df["record_id"] == "valid"]["status"].values[0]
    null_status = status_df[status_df["record_id"] == "null_query"]["status"].values[0]
    empty_status = status_df[status_df["record_id"] == "empty_query"]["status"].values[
        0
    ]
    assert valid_status == "success"
    assert null_status == "error"
    assert empty_status == "error"

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_null_mixed")


def test_retrieve_database_data_from_dataframe_column_overrides_parameter():
    """Test that column query overrides parameter query with warning."""
    # Setup: Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_override")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_override (
            id INT PRIMARY KEY,
            type VARCHAR(50)
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_override (id, type) VALUES
        (1, 'from_column'),
        (2, 'from_parameter')
        """,
    )

    # Create DataFrame with query that selects 'from_column'
    query_df = pd.DataFrame(
        {"sql_query": ["SELECT * FROM test_override WHERE type = 'from_column'"]}
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM test_override WHERE type = 'from_parameter'",  # This should be ignored
            "dataframe_sql_query_column_name": "sql_query",
        },
    )

    # Capture logs to verify warning is issued
    log_stream = StringIO()
    handler = logging.StreamHandler(log_stream)
    logger = logging.getLogger("retrieve_postgres_simple")
    original_level = logger.level
    logger.setLevel(logging.WARNING)
    logger.addHandler(handler)
    try:
        results = tools["retrieve_database_data"](msg, config)
        result_df = results.data["output"].dataframe

        # Verify that the column query was used (not the parameter query)
        assert len(result_df) == 1
        assert result_df["type"].iloc[0] == "from_column"

        # Check that warning was logged
        log_contents = log_stream.getvalue()
        assert "Both 'database_sql_query' parameter and" in log_contents
        assert "Using the queries from the column" in log_contents
    finally:
        logger.removeHandler(handler)
        logger.setLevel(original_level)

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_override")


def test_retrieve_database_data_from_dataframe_complex_query():
    """Test retrieve_database_data with complex query from DataFrame column."""
    # Setup: Create multiple test tables
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS orders")
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS customers")

    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE customers (
            customer_id INT PRIMARY KEY,
            customer_name VARCHAR(100),
            city VARCHAR(50)
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE orders (
            order_id INT PRIMARY KEY,
            customer_id INT,
            order_date DATE,
            amount DECIMAL(10,2),
            status VARCHAR(20)
        )
        """,
    )

    quick_sql(
        "POSTGRES",
        """
        INSERT INTO customers (customer_id, customer_name, city) VALUES
        (1, 'Alice', 'New York'),
        (2, 'Bob', 'Los Angeles'),
        (3, 'Charlie', 'New York'),
        (4, 'Diana', 'Chicago')
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO orders (order_id, customer_id, order_date, amount, status) VALUES
        (101, 1, '2024-01-15', 250.00, 'completed'),
        (102, 1, '2024-01-20', 150.00, 'completed'),
        (103, 2, '2024-01-18', 300.00, 'pending'),
        (104, 3, '2024-01-22', 450.00, 'completed'),
        (105, 3, '2024-01-25', 200.00, 'completed')
        """,
    )

    # Create DataFrame with complex query
    complex_query = """
        SELECT
            c.customer_name,
            c.city,
            COUNT(o.order_id) as order_count,
            SUM(o.amount) as total_amount,
            AVG(o.amount) as avg_amount
        FROM customers c
        LEFT JOIN orders o ON c.customer_id = o.customer_id
        WHERE c.city = 'New York'
            AND o.status = 'completed'
        GROUP BY c.customer_id, c.customer_name, c.city
        HAVING SUM(o.amount) > 300
        ORDER BY total_amount DESC
    """

    query_df = pd.DataFrame({"complex_sql": [complex_query]})

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "complex_sql",
        },
    )

    results = tools["retrieve_database_data"](msg, config)
    result_df = results.data["output"].dataframe

    # Verify results
    assert len(result_df) == 2
    assert result_df["customer_name"].tolist() == ["Charlie", "Alice"]
    assert result_df["city"].tolist() == ["New York", "New York"]
    assert result_df["order_count"].tolist() == [2, 2]
    assert result_df["total_amount"].tolist() == [650.00, 400.00]

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS orders")
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS customers")


def test_retrieve_database_data_ignore_errors_false_success():
    """Test successful query with ignore_errors=False returns data without sql_status."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": 'SELECT "table_catalog" FROM information_schema.tables LIMIT 5',
            "database_ignore_errors_bool": False,
        },
    )
    results = tools["retrieve_database_data"](msg, config)

    # Verify output DataFrame
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape[0] == 5
    assert results.data["output"].dataframe.columns.tolist() == ["table_catalog"]

    # Verify sql_status DataFrame is NOT present when ignore_errors=False
    assert "sql_status" not in results.data


def test_retrieve_database_data_ignore_errors_true_success():
    """Test successful query with ignore_errors=True returns data and success status."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": 'SELECT "table_catalog" FROM information_schema.tables LIMIT 3',
            "database_ignore_errors_bool": True,
        },
    )
    results = tools["retrieve_database_data"](msg, config)

    # Verify output DataFrame
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape[0] == 3

    # Verify sql_status DataFrame IS present when ignore_errors=True
    assert "sql_status" in results.data
    sql_status = results.data["sql_status"].dataframe
    assert sql_status["status"].values[0] == "success"


def test_retrieve_database_data_ignore_errors_false_fail():
    """Test failed query with ignore_errors=False raises exception."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM non_existent_table_xyz",
            "database_ignore_errors_bool": False,
        },
    )

    # Should raise exception
    with pytest.raises(Exception):
        tools["retrieve_database_data"](msg, config)


def test_retrieve_database_data_ignore_errors_true_fail():
    """Test failed query with ignore_errors=True returns empty DataFrame and error status."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM non_existent_table_xyz",
            "database_ignore_errors_bool": True,
        },
    )

    results = tools["retrieve_database_data"](msg, config)

    # Verify output DataFrame is empty
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape[0] == 0
    assert len(results.data["output"].dataframe.columns) == 0

    # Verify sql_status DataFrame contains error information
    sql_status = results.data["sql_status"].dataframe
    assert sql_status.shape[0] == 1
    assert sql_status["status"].values[0] == "error"
    assert "non_existent_table_xyz" in sql_status["sql_query"].values[0]
    assert "error_message" in sql_status.columns
    assert len(sql_status["error_message"].values[0]) > 0


def test_retrieve_database_data_ignore_errors_default_behavior():
    """Test that ignore_errors defaults to False when not specified."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT * FROM non_existent_table_default",
        },
    )

    # Should raise exception with default behavior
    with pytest.raises(Exception):
        tools["retrieve_database_data"](msg, config)


def test_retrieve_database_data_ignore_errors_with_constructed_query():
    """Test ignore_errors with a constructed query (not raw SQL)."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_table_name": "non_existent_table_constructed",
            "database_column_names_list": ["col1", "col2"],
            "database_ignore_errors_bool": True,
        },
    )

    results = tools["retrieve_database_data"](msg, config)

    # Verify output DataFrame is empty
    assert results.data["output"].dataframe.shape[0] == 0

    # Verify sql_status DataFrame contains error information
    sql_status = results.data["sql_status"].dataframe
    assert sql_status["status"].values[0] == "error"
    assert "non_existent_table_constructed" in sql_status["sql_query"].values[0]
    assert "error_message" in sql_status.columns


def test_retrieve_database_data_sql_status_structure():
    """Test that sql_status DataFrame has correct structure when ignore_errors=True."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT 1 as test_col",
            "database_ignore_errors_bool": True,
        },
    )

    results = tools["retrieve_database_data"](msg, config)

    # Verify sql_status structure is present when ignore_errors=True
    assert "sql_status" in results.data
    sql_status = results.data["sql_status"].dataframe
    assert sql_status.shape[0] == 1
    assert "sql_query" in sql_status.columns
    assert "status" in sql_status.columns
    assert sql_status["sql_query"].values[0] == "SELECT 1 as test_col"
    assert sql_status["status"].values[0] == "success"


def test_retrieve_database_data_cache_preserves_error_status():
    """Test that cache correctly preserves error status from failed queries."""
    msg = ServiceMessage()
    # Use a unique non-existent table name to avoid cache collisions with other tests
    unique_table = "non_existent_cache_test_table_xyz123"
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": f"SELECT * FROM {unique_table}",
            "database_ignore_errors_bool": True,
        },
    )

    # First call - should execute query and cache error result
    results1 = tools["retrieve_database_data"](msg, config)
    assert results1.data["output"].dataframe.shape[0] == 0
    assert "sql_status" in results1.data
    sql_status1 = results1.data["sql_status"].dataframe
    assert sql_status1["status"].values[0] == "error"
    assert "error_message" in sql_status1.columns
    assert len(sql_status1["error_message"].values[0]) > 0

    # Second call - should hit cache and return same error status
    results2 = tools["retrieve_database_data"](msg, config)
    assert results2.data["output"].dataframe.shape[0] == 0
    assert "sql_status" in results2.data
    sql_status2 = results2.data["sql_status"].dataframe
    assert sql_status2["status"].values[0] == "error"
    assert "error_message" in sql_status2.columns
    # Verify error message is preserved from cache
    assert (
        sql_status2["error_message"].values[0] == sql_status1["error_message"].values[0]
    )


# Multi-statement SQL validation tests


def test_retrieve_database_data_rejects_multi_statement_static_query():
    """Test that retrieve_database_data rejects multi-statement SQL in database_sql_query parameter."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT 1 as col1; SELECT 2 as col2",
        },
    )

    with pytest.raises(ValueError, match="Multiple SQL statements"):
        tools["retrieve_database_data"](msg, config)


def test_retrieve_database_data_rejects_multi_statement_dataframe_column():
    """Test that retrieve_database_data rejects multi-statement SQL in dataframe column."""
    # Create DataFrame with multi-statement SQL
    query_df = pd.DataFrame(
        {
            "query_id": ["Q1", "Q2"],
            "query_text": [
                "SELECT 1 as col1",  # Valid single statement
                "SELECT 2 as col2; SELECT 3 as col3",  # Invalid multi-statement
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
            "database_record_id_column_name": "query_id",
            "database_ignore_errors_bool": False,
        },
    )

    # Should raise on the second query with multi-statements
    with pytest.raises(ValueError, match="Multiple SQL statements"):
        tools["retrieve_database_data"](msg, config)


def test_retrieve_database_data_multi_statement_ignored_when_ignore_errors():
    """Test that retrieve_database_data handles multi-statement errors with ignore_errors=True."""
    # Create DataFrame with multi-statement SQL
    query_df = pd.DataFrame(
        {
            "query_id": ["Q1", "Q2", "Q3"],
            "query_text": [
                "SELECT 1 as col1",  # Valid
                "SELECT 2 as col2; SELECT 3 as col3",  # Invalid multi-statement
                "SELECT 4 as col1",  # Valid
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=query_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "query_text",
            "database_record_id_column_name": "query_id",
            "database_ignore_errors_bool": True,
        },
    )

    results = tools["retrieve_database_data"](msg, config)

    # Should have sql_status output
    assert "sql_status" in results.data
    status_df = results.data["sql_status"].dataframe

    # Check that Q2 has error status
    q2_status = status_df[status_df["record_id"] == "Q2"]
    assert len(q2_status) == 1
    assert q2_status["status"].values[0] == "error"
    assert "Multiple SQL statements" in q2_status["error_message"].values[0]

    # Check that Q1 and Q3 succeeded
    assert len(status_df[status_df["status"] == "success"]) == 2


def test_transform_database_raw_sql_rejects_multi_statement_static_query():
    """Test that transform_database_raw_sql rejects multi-statement SQL in database_sql_query parameter."""
    msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "CREATE SCHEMA test_schema; CREATE TABLE test_schema.test_table (id INT)",
        },
    )

    with pytest.raises(ValueError, match="Multiple SQL statements"):
        tools["transform_database_raw_sql"](msg, config)


def test_transform_database_raw_sql_rejects_multi_statement_dataframe_column():
    """Test that transform_database_raw_sql rejects multi-statement SQL in dataframe column."""
    # Setup test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_multi_stmt")
    quick_sql("POSTGRES", "CREATE TABLE test_multi_stmt (id INT, value TEXT)")
    quick_sql("POSTGRES", "INSERT INTO test_multi_stmt VALUES (1, 'initial')")

    # Create DataFrame with multi-statement SQL
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002", "REQ003"],
            "sql_query": [
                "UPDATE test_multi_stmt SET value = 'updated1' WHERE id = 1",  # Valid
                "UPDATE test_multi_stmt SET value = 'updated2'; DELETE FROM test_multi_stmt WHERE id = 1",  # Invalid
                "UPDATE test_multi_stmt SET value = 'updated3' WHERE id = 1",  # Valid
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
            "database_record_id_column_name": "request_id",
            "database_ignore_errors_bool": False,
        },
    )

    # Should raise on REQ002 with multi-statements
    with pytest.raises(ValueError, match="Multiple SQL statements"):
        tools["transform_database_raw_sql"](msg, config)

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_multi_stmt")


def test_transform_database_raw_sql_multi_statement_ignored_when_ignore_errors():
    """Test that transform_database_raw_sql handles multi-statement errors with ignore_errors=True."""
    # Setup test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_multi_stmt_ignore")
    quick_sql("POSTGRES", "CREATE TABLE test_multi_stmt_ignore (id INT, value TEXT)")
    quick_sql(
        "POSTGRES",
        "INSERT INTO test_multi_stmt_ignore VALUES (1, 'initial'), (2, 'initial'), (3, 'initial')",
    )

    # Create DataFrame with multi-statement SQL
    input_df = pd.DataFrame(
        {
            "request_id": ["REQ001", "REQ002", "REQ003"],
            "sql_query": [
                "UPDATE test_multi_stmt_ignore SET value = 'updated1' WHERE id = 1",  # Valid
                # Invalid multi-statement
                "UPDATE test_multi_stmt_ignore SET value = 'x'; DELETE FROM test_multi_stmt_ignore WHERE id = 2",
                "UPDATE test_multi_stmt_ignore SET value = 'updated3' WHERE id = 3",  # Valid
            ],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "POSTGRES",
            "dataframe_sql_query_column_name": "sql_query",
            "database_record_id_column_name": "request_id",
            "database_ignore_errors_bool": True,
        },
    )

    results = tools["transform_database_raw_sql"](msg, config)
    output_df = results.data["output"].dataframe

    # Check that REQ002 has error status
    req002_status = output_df[output_df["record_id"] == "REQ002"]
    assert len(req002_status) == 1
    assert req002_status["status_code"].values[0] == 400
    assert "Multiple SQL statements" in req002_status["status_message"].values[0]

    # Check that REQ001 and REQ003 succeeded
    success_rows = output_df[output_df["status_code"] == 200]
    assert len(success_rows) == 2
    assert set(success_rows["record_id"].values) == {"REQ001", "REQ003"}

    # Verify REQ001 and REQ003 actually executed
    # Use retrieve_database_data to get the actual table data
    verify_msg = ServiceMessage()
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT id, value FROM test_multi_stmt_ignore ORDER BY id",
        },
    )
    verify_result = tools["retrieve_database_data"](verify_msg, verify_config)
    verify_df = verify_result.data["output"].dataframe
    assert verify_df[verify_df["id"] == 1]["value"].values[0] == "updated1"
    assert (
        verify_df[verify_df["id"] == 2]["value"].values[0] == "initial"
    )  # Should be unchanged (REQ002 failed)
    assert verify_df[verify_df["id"] == 3]["value"].values[0] == "updated3"

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_multi_stmt_ignore")


def test_get_connection_refresh_interval_defaults_to_50(monkeypatch):
    """Test that _get_connection_refresh_interval returns the global default of 50."""
    from common_core.tools.database_integrations import _get_connection_refresh_interval

    # Clear env var to ensure we're testing the Settings default, not an ambient override
    monkeypatch.delenv("DB_CONNECTION_REFRESH_INTERVAL", raising=False)

    result = _get_connection_refresh_interval({"type": "postgres"})
    assert result == 50


def test_get_connection_refresh_interval_from_global_setting(monkeypatch):
    """Test that _get_connection_refresh_interval reads from the env var."""
    from common_core.tools.database_integrations import _get_connection_refresh_interval

    monkeypatch.setenv("DB_CONNECTION_REFRESH_INTERVAL", "17")

    result = _get_connection_refresh_interval({"type": "postgres"})
    assert result == 17


def test_get_connection_refresh_interval_execution_params_override(monkeypatch):
    """Test that execution_parameters overrides global setting."""
    from common_core.tools.database_integrations import _get_connection_refresh_interval

    monkeypatch.setenv("DB_CONNECTION_REFRESH_INTERVAL", "50")

    db_conn_json = {
        "type": "postgres",
        "execution_parameters": {"db_connection_refresh_interval": 10},
    }
    result = _get_connection_refresh_interval(db_conn_json)
    assert result == 10


def test_get_connection_refresh_interval_execution_params_without_global(monkeypatch):
    """Test that execution_parameters works even when global is 0."""
    from common_core.tools.database_integrations import _get_connection_refresh_interval

    monkeypatch.setenv("DB_CONNECTION_REFRESH_INTERVAL", "0")

    db_conn_json = {
        "type": "postgres",
        "execution_parameters": {"db_connection_refresh_interval": 25},
    }
    result = _get_connection_refresh_interval(db_conn_json)
    assert result == 25


def test_connection_refresh_interval_refreshes_connection():
    """Test that connection refresh creates new connections at the configured interval."""
    from unittest.mock import patch, MagicMock
    from common_core.tools.database_integrations import (
        _execute_multi_row_select_queries,
    )

    mock_conn_1 = MagicMock()
    mock_conn_2 = MagicMock()
    mock_conn_3 = MagicMock()

    db_conn_json = {"type": "postgres", "host": "localhost"}

    query_df = pd.DataFrame(
        {
            "query_text": [f"SELECT {i}" for i in range(5)],
        }
    )

    # Mock _fetch_connection to return new mock connections on refresh
    # Mock _execute_single_select_query to return success for all queries
    with (
        patch(
            "common_core.tools.database_integrations._fetch_connection",
            side_effect=[mock_conn_2, mock_conn_3],
        ) as mock_fetch,
        patch(
            "common_core.tools.database_integrations._execute_single_select_query",
            return_value=(
                pd.DataFrame({"col": [1]}),
                {"record_id": 0, "sql_query": "q", "status": "success"},
            ),
        ),
    ):
        _execute_multi_row_select_queries(
            connection=mock_conn_1,
            input_df=query_df,
            sql_query_column="query_text",
            ignore_errors=True,
            database_connection_name="TEST",
            db_conn_json=db_conn_json,
            refresh_interval=2,
        )

        # With 5 queries and interval=2, refreshes happen at query_count=2 and query_count=4
        assert mock_fetch.call_count == 2

        # Original connection (mock_conn_1) should have been closed at first refresh
        mock_conn_1.close.assert_called_once()

        # Second refreshed connection (mock_conn_2) should have been closed at second refresh
        mock_conn_2.close.assert_called_once()

        # Third refreshed connection (mock_conn_3) should have been closed in cleanup
        mock_conn_3.close.assert_called_once()


def test_connection_refresh_interval_disabled_by_default():
    """Test that no refresh happens when interval is 0 (default)."""
    from unittest.mock import patch, MagicMock
    from common_core.tools.database_integrations import (
        _execute_multi_row_select_queries,
    )

    mock_conn = MagicMock()

    query_df = pd.DataFrame(
        {
            "query_text": [f"SELECT {i}" for i in range(5)],
        }
    )

    with (
        patch(
            "common_core.tools.database_integrations._fetch_connection",
        ) as mock_fetch,
        patch(
            "common_core.tools.database_integrations._execute_single_select_query",
            return_value=(
                pd.DataFrame({"col": [1]}),
                {"record_id": 0, "sql_query": "q", "status": "success"},
            ),
        ),
    ):
        _execute_multi_row_select_queries(
            connection=mock_conn,
            input_df=query_df,
            sql_query_column="query_text",
            ignore_errors=True,
            database_connection_name="TEST",
            refresh_interval=0,
        )

        # No refresh should happen
        mock_fetch.assert_not_called()
        mock_conn.close.assert_not_called()


def test_connection_refresh_interval_end_to_end():
    """Test that connection refresh works transparently with retrieve_database_data."""
    # Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_refresh_interval")
    quick_sql(
        "POSTGRES",
        """
        CREATE TABLE test_refresh_interval (
            id SERIAL PRIMARY KEY,
            region TEXT,
            value TEXT
        )
        """,
    )
    quick_sql(
        "POSTGRES",
        """
        INSERT INTO test_refresh_interval (region, value) VALUES
        ('east', 'e1'), ('east', 'e2'), ('west', 'w1'), ('west', 'w2'), ('north', 'n1')
        """,
    )

    # Build query DataFrame with 3 queries
    query_df = pd.DataFrame(
        {
            "query_id": ["east_query", "west_query", "north_query"],
            "query_text": [
                "SELECT id, region, value FROM test_refresh_interval WHERE region = 'east' ORDER BY id",
                "SELECT id, region, value FROM test_refresh_interval WHERE region = 'west' ORDER BY id",
                "SELECT id, region, value FROM test_refresh_interval WHERE region = 'north' ORDER BY id",
            ],
        }
    )

    # Build connection JSON with execution_parameters
    postgres_host = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port = os.getenv("POSTGRES_PORT", 5432)
    postgres_db = os.getenv("POSTGRES_DB", "default")
    postgres_user = os.getenv("POSTGRES_USER", "postgres")
    postgres_password = os.getenv("POSTGRES_PASSWORD", "postgres")
    conn_json_with_refresh = {
        "type": "postgres",
        "host": postgres_host,
        "port": postgres_port,
        "database": postgres_db,
        "user": postgres_user,
        "password": postgres_password,
        "execution_parameters": {"db_connection_refresh_interval": 2},
    }
    conn_secret = base64.b64encode(json.dumps(conn_json_with_refresh).encode()).decode()

    from unittest.mock import patch

    with patch.dict(os.environ, {"POSTGRES_REFRESH_TEST": conn_secret}):
        msg = ServiceMessage(
            data={"input": ServiceData(uri="about:blank", dataframe=query_df)},
        )
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "database_connection_name": "POSTGRES_REFRESH_TEST",
                "dataframe_sql_query_column_name": "query_text",
                "database_record_id_column_name": "query_id",
            },
        )
        result = tools["retrieve_database_data"](msg, config)

    output_df = result.data["output"].dataframe
    assert len(output_df) == 5
    assert set(output_df["record_id"].unique()) == {
        "east_query",
        "west_query",
        "north_query",
    }

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_refresh_interval")


def test_execution_parameters_ignored_by_fetch_connection():
    """Test that execution_parameters in connection JSON don't leak into the ODBC connection string."""
    from unittest.mock import patch

    postgres_host = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port = os.getenv("POSTGRES_PORT", 5432)
    postgres_db = os.getenv("POSTGRES_DB", "default")
    postgres_user = os.getenv("POSTGRES_USER", "postgres")
    postgres_password = os.getenv("POSTGRES_PASSWORD", "postgres")

    conn_json = {
        "type": "postgres",
        "host": postgres_host,
        "port": postgres_port,
        "database": postgres_db,
        "user": postgres_user,
        "password": postgres_password,
        "execution_parameters": {"db_connection_refresh_interval": 50},
    }

    # Spy on pyodbc.connect to capture the actual connection string
    with patch(
        "common_core.tools.database_integrations.pyodbc.connect",
        wraps=__import__("pyodbc").connect,
    ) as spy:
        from common_core.tools.database_integrations import _fetch_connection

        connection = _fetch_connection(conn_json)
        connection.close()

        # Verify execution_parameters and db_connection_refresh_interval
        # do not appear in the connection string passed to pyodbc.connect
        actual_conn_string = spy.call_args[0][0]
        assert "execution_parameters" not in actual_conn_string
        assert "db_connection_refresh_interval" not in actual_conn_string


def test_dynamic_sql_connection_refresh_interval_refreshes_connection():
    """Test that connection refresh works in _execute_dynamic_sql_queries."""
    from unittest.mock import patch, MagicMock
    from common_core.tools.database_integrations import _execute_dynamic_sql_queries

    mock_conn_1 = MagicMock()
    mock_conn_2 = MagicMock()
    mock_conn_3 = MagicMock()

    db_conn_json = {"type": "postgres", "host": "localhost"}

    query_df = pd.DataFrame(
        {
            "query_text": [f"UPDATE t SET v={i}" for i in range(5)],
        }
    )

    # Mock _fetch_connection to return new mock connections on refresh
    with patch(
        "common_core.tools.database_integrations._fetch_connection",
        side_effect=[mock_conn_2, mock_conn_3],
    ) as mock_fetch:
        _execute_dynamic_sql_queries(
            connection=mock_conn_1,
            input_df=query_df,
            sql_query_column="query_text",
            ignore_errors=True,
            db_conn_json=db_conn_json,
            refresh_interval=2,
        )

        # With 5 queries and interval=2, refreshes happen at query_count=2 and query_count=4
        assert mock_fetch.call_count == 2

        # Original connection should have been closed at first refresh
        mock_conn_1.close.assert_called_once()

        # Second refreshed connection should have been closed at second refresh
        mock_conn_2.close.assert_called_once()

        # Third refreshed connection should have been closed in cleanup
        mock_conn_3.close.assert_called_once()


def test_dynamic_sql_connection_refresh_interval_disabled():
    """Test that no refresh happens in _execute_dynamic_sql_queries when interval is 0."""
    from unittest.mock import patch, MagicMock
    from common_core.tools.database_integrations import _execute_dynamic_sql_queries

    mock_conn = MagicMock()

    query_df = pd.DataFrame(
        {
            "query_text": [f"UPDATE t SET v={i}" for i in range(5)],
        }
    )

    with patch(
        "common_core.tools.database_integrations._fetch_connection",
    ) as mock_fetch:
        _execute_dynamic_sql_queries(
            connection=mock_conn,
            input_df=query_df,
            sql_query_column="query_text",
            ignore_errors=True,
            refresh_interval=0,
        )

        mock_fetch.assert_not_called()
        # Connection should not have been closed by refresh logic
        mock_conn.close.assert_not_called()


def test_dynamic_sql_connection_refresh_end_to_end():
    """Test that connection refresh works transparently with transform_database_raw_sql."""
    # Create test table
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_dynamic_refresh")
    quick_sql(
        "POSTGRES",
        "CREATE TABLE test_dynamic_refresh (id SERIAL PRIMARY KEY, value TEXT)",
    )

    # Build query DataFrame with 5 INSERT queries
    query_df = pd.DataFrame(
        {
            "query_text": [
                "INSERT INTO test_dynamic_refresh (value) VALUES ('a')",
                "INSERT INTO test_dynamic_refresh (value) VALUES ('b')",
                "INSERT INTO test_dynamic_refresh (value) VALUES ('c')",
                "INSERT INTO test_dynamic_refresh (value) VALUES ('d')",
                "INSERT INTO test_dynamic_refresh (value) VALUES ('e')",
            ],
        }
    )

    # Build connection JSON with execution_parameters
    postgres_host = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port = os.getenv("POSTGRES_PORT", 5432)
    postgres_db = os.getenv("POSTGRES_DB", "default")
    postgres_user = os.getenv("POSTGRES_USER", "postgres")
    postgres_password = os.getenv("POSTGRES_PASSWORD", "postgres")
    conn_json_with_refresh = {
        "type": "postgres",
        "host": postgres_host,
        "port": postgres_port,
        "database": postgres_db,
        "user": postgres_user,
        "password": postgres_password,
        "execution_parameters": {"db_connection_refresh_interval": 2},
    }
    conn_secret = base64.b64encode(json.dumps(conn_json_with_refresh).encode()).decode()

    from unittest.mock import patch as mock_patch

    with mock_patch.dict(os.environ, {"POSTGRES_DYN_REFRESH_TEST": conn_secret}):
        msg = ServiceMessage(
            data={"input": ServiceData(uri="about:blank", dataframe=query_df)},
        )
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "database_connection_name": "POSTGRES_DYN_REFRESH_TEST",
                "dataframe_sql_query_column_name": "query_text",
            },
        )
        result = tools["transform_database_raw_sql"](msg, config)

    output_df = result.data["output"].dataframe
    assert len(output_df) == 5
    assert all(output_df["status_code"] == 200)

    # Verify data was actually inserted across connection refreshes
    verify_msg = ServiceMessage()
    verify_config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT value FROM test_dynamic_refresh ORDER BY id",
        },
    )
    verify_result = tools["retrieve_database_data"](verify_msg, verify_config)
    verify_df = verify_result.data["output"].dataframe
    assert list(verify_df["value"]) == ["a", "b", "c", "d", "e"]

    # Cleanup
    quick_sql("POSTGRES", "DROP TABLE IF EXISTS test_dynamic_refresh")


def test_retrieve_database_query_timeout_cancels_slow_query():
    """database_query_timeout_s actually cancels an over-budget query.

    End-to-end (not mocked): run a 5s ``pg_sleep`` with a 1s timeout and
    assert the driver cancels it (raises) well before the query would
    have finished. Proves the connection.timeout plumbing reaches the
    Postgres ODBC driver, complementing the mocked plumbing tests.
    """
    import time

    config = ServiceConfig(
        input_sources={},
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "SELECT pg_sleep(5)",
            "database_query_timeout_s": 1,
        },
    )
    start = time.monotonic()
    with pytest.raises(Exception):
        tools["retrieve_database_data"](ServiceMessage(), config)
    elapsed = time.monotonic() - start
    assert elapsed < 4, f"query timeout not enforced; took {elapsed:.1f}s"


if __name__ == "__main__":
    pass
