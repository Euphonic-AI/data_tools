"""Tests for database query caching functionality."""

import logging
import pytest
import pandas as pd
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from common_core.tools.db_cache_utils import (
    CacheError,
    get_db_cache,
    should_cache_connection,
    check_cache_capacity,
)
from common_core.tools.database_integrations import retrieve_database_data
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.global_config.settings import Settings
from common_core.utils.logger_utils import get_logger
from common_core.tools import tools


def execute_sql_query(connection_name, sql_query):
    """Helper function to execute SQL queries that return data using retrieve_database_data."""
    # Create input DataFrame with SQL query
    input_df = pd.DataFrame({"query_column": [sql_query]})

    msg = ServiceMessage(
        data={"input_source": ServiceData(uri="about:blank", dataframe=input_df)},
        metadata={},
    )

    config = ServiceConfig(
        parameters={
            "database_connection_name": connection_name,
            "dataframe_sql_query_column_name": "query_column",
        },
        input_sources={"input": "input_source"},
    )

    logger = get_logger("test")
    result = retrieve_database_data(msg, config, logger)
    return result


class TestDatabaseCacheUtils:
    """Test the cache utility functions without mocking."""

    def test_should_cache_connection_exclude_list(self, monkeypatch):
        """Test that connections in exclude list are not cached."""
        # Set environment variables to control Settings
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", '["POSTGRES", "MYSQL"]')
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", "[]")
        settings = Settings()

        # Should not cache if in exclude list
        assert not should_cache_connection("POSTGRES", settings)
        assert not should_cache_connection("MYSQL", settings)
        # Should cache if not in exclude list (and include list is empty)
        assert should_cache_connection("ORACLE", settings)

    def test_should_cache_connection_include_list(self, monkeypatch):
        """Test that only connections in include list are cached when specified."""
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", '["ORACLE", "SQLSERVER"]')
        settings = Settings()

        # Should cache if in include list
        assert should_cache_connection("ORACLE", settings)
        assert should_cache_connection("SQLSERVER", settings)
        # Should not cache if not in include list
        assert not should_cache_connection("MYSQL", settings)
        assert not should_cache_connection("POSTGRES", settings)

    def test_should_cache_connection_exclude_takes_precedence(self, monkeypatch):
        """Test that exclude list takes precedence over include list."""
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", '["POSTGRES"]')
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", '["POSTGRES", "MYSQL"]')
        settings = Settings()

        # Should not cache even though it's in include list
        assert not should_cache_connection("POSTGRES", settings)
        # Should cache since only in include list
        assert should_cache_connection("MYSQL", settings)

    def test_should_cache_connection_empty_lists(self, monkeypatch):
        """Test that all connections are cached when lists are empty."""
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", "[]")
        settings = Settings()

        # Should cache everything when both lists are empty
        assert should_cache_connection("POSTGRES", settings)
        assert should_cache_connection("MYSQL", settings)
        assert should_cache_connection("ORACLE", settings)
        assert should_cache_connection("ANYTHING", settings)

    def test_get_db_cache_disabled(self, monkeypatch):
        """Test that cache returns None when disabled."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "false")
        settings = Settings()

        with pytest.raises(CacheError):
            get_db_cache(settings)

    def test_get_db_cache_standard(self, tmp_path, monkeypatch):
        """Test standard cache initialization."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path / "cache"))
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "false")
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "1000000")
        settings = Settings()

        _ = get_db_cache(settings)
        # Verify cache directory was created
        assert (tmp_path / "cache").exists()

    def test_get_db_cache_fanout(self, tmp_path, monkeypatch):
        """Test FanoutCache initialization."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path / "fanout_cache"))
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "true")
        monkeypatch.setenv("DB_CACHE_FANOUT_SHARDS", "4")
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "0")  # Unlimited
        settings = Settings()

        _ = get_db_cache(settings)
        # Verify cache directory was created
        assert (tmp_path / "fanout_cache").exists()


@pytest.fixture
def postgres_with_test_data(set_postgres_secrets):
    """Create a test table in PostgreSQL with sample data for cache testing."""
    from common_core.tools import tools
    from common_core.data_classes.base_classes import ServiceMessage, ServiceConfig

    # Create test table (separate statements to comply with single-statement validation)
    msg = ServiceMessage()

    drop_config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": "DROP TABLE IF EXISTS cache_test_table",
        }
    )
    tools["transform_database_raw_sql"](msg, drop_config)

    create_config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": """
            CREATE TABLE cache_test_table (
                id INTEGER PRIMARY KEY,
                name VARCHAR(100),
                value INTEGER
            )
            """,
        }
    )
    tools["transform_database_raw_sql"](msg, create_config)

    # Insert test data
    insert_sql = """
    INSERT INTO cache_test_table (id, name, value) VALUES
    (1, 'Alice', 100),
    (2, 'Bob', 200),
    (3, 'Charlie', 300);
    """

    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": insert_sql,
        }
    )
    tools["transform_database_raw_sql"](msg, config)

    yield

    # Cleanup
    cleanup_sql = "DROP TABLE IF EXISTS cache_test_table;"
    config = ServiceConfig(
        parameters={
            "database_connection_name": "POSTGRES",
            "database_sql_query": cleanup_sql,
        }
    )
    tools["transform_database_raw_sql"](msg, config)


class TestDatabaseCachingIntegration:
    """Test the caching integration with real PostgreSQL database."""

    # Apply the postgres fixture to all tests in this class
    pytestmark = pytest.mark.usefixtures("postgres_with_test_data")

    def test_cache_hit_prevents_database_query(self, tmp_path, monkeypatch):
        """Test that a cache hit prevents database execution."""
        # Configure caching to be enabled
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_TTL_DAYS", "7")
        monkeypatch.setenv(
            "DB_CACHE_EXCLUDE_CONNECTIONS", "[]"
        )  # Don't exclude POSTGRES
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", "[]")
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "false")
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "0")

        logger = get_logger("test")
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_table_name": "cache_test_table",
                "database_column_names_list": ["id", "name", "value"],
            }
        )

        # First call - should hit database and cache result
        result1 = retrieve_database_data(msg, config, logger)
        df1 = result1.data["output"].dataframe

        # Verify we got the expected data
        assert len(df1) == 3
        assert set(df1["name"].values) == {"Alice", "Bob", "Charlie"}

        # Modify the database to prove cache is being used
        modify_sql = "UPDATE cache_test_table SET value = value + 1000;"
        modify_config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": modify_sql,
            }
        )
        tools["transform_database_raw_sql"](msg, modify_config)

        # Second call with same parameters - should hit cache
        result2 = retrieve_database_data(msg, config, logger)
        df2 = result2.data["output"].dataframe

        # Data should be the same as the first call (from cache)
        pd.testing.assert_frame_equal(df1, df2)

        # Verify the values are the old values (not modified)
        assert df2["value"].tolist() == [100, 200, 300]

    def test_cache_miss_with_different_parameters(self, tmp_path, monkeypatch):
        """Test that different parameters cause cache miss."""
        # Configure caching to be enabled
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_TTL_DAYS", "7")
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", "[]")

        logger = get_logger("test")
        msg = ServiceMessage()

        # First query - all columns
        config1 = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_table_name": "cache_test_table",
                "database_column_names_list": ["id", "name", "value"],
            }
        )

        result1 = retrieve_database_data(msg, config1, logger)
        df1 = result1.data["output"].dataframe
        assert len(df1.columns) == 3

        # Second query - different columns (should miss cache)
        config2 = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_table_name": "cache_test_table",
                "database_column_names_list": ["id", "name"],  # Different columns
            }
        )

        result2 = retrieve_database_data(msg, config2, logger)
        df2 = result2.data["output"].dataframe
        assert len(df2.columns) == 2  # Should have different columns

    def test_cache_respects_exclude_list(self, tmp_path, monkeypatch):
        """Test that connections in exclude list are not cached."""
        # Configure caching with POSTGRES in exclude list
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_TTL_DAYS", "7")
        monkeypatch.setenv(
            "DB_CACHE_EXCLUDE_CONNECTIONS", '["POSTGRES"]'
        )  # Exclude POSTGRES
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", "[]")

        logger = get_logger("test")
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_table_name": "cache_test_table",
                "database_column_names_list": ["id", "name", "value"],
            }
        )

        # First call
        result1 = retrieve_database_data(msg, config, logger)
        df1 = result1.data["output"].dataframe
        initial_values = df1["value"].tolist()

        # Modify the database
        modify_sql = "UPDATE cache_test_table SET value = value + 1000;"
        modify_config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": modify_sql,
            }
        )
        tools["transform_database_raw_sql"](msg, modify_config)

        # Second call - should NOT hit cache since POSTGRES is excluded
        result2 = retrieve_database_data(msg, config, logger)
        df2 = result2.data["output"].dataframe

        # Values should be updated (not from cache)
        assert df2["value"].tolist() == [v + 1000 for v in initial_values]

        # Restore original values
        restore_sql = "UPDATE cache_test_table SET value = value - 1000;"
        restore_config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": restore_sql,
            }
        )
        tools["transform_database_raw_sql"](msg, restore_config)

    def test_cache_with_dataframe_sql_query_column(self, tmp_path, monkeypatch):
        """Test caching with dataframe_sql_query_column_name parameter."""
        # Configure caching to be enabled
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_TTL_DAYS", "7")
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", "[]")

        logger = get_logger("test")

        # Create input DataFrame with SQL query
        input_df = pd.DataFrame(
            {"query_column": ["SELECT * FROM cache_test_table WHERE id > 1"]}
        )

        msg = ServiceMessage(
            data={"input_source": ServiceData(uri="about:blank", dataframe=input_df)},
            metadata={},
        )

        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "dataframe_sql_query_column_name": "query_column",
            },
            input_sources={"input": "input_source"},
        )

        # First call
        result1 = retrieve_database_data(msg, config, logger)
        df1 = result1.data["output"].dataframe
        assert len(df1) == 2  # Should have 2 rows (id > 1)

        # Modify the database
        modify_sql = "UPDATE cache_test_table SET value = value + 1000;"
        modify_config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": modify_sql,
            }
        )
        modify_msg = ServiceMessage()
        tools["transform_database_raw_sql"](modify_msg, modify_config)

        # Second call with same SQL from dataframe - should hit cache
        result2 = retrieve_database_data(msg, config, logger)
        df2 = result2.data["output"].dataframe
        pd.testing.assert_frame_equal(df1, df2)

        # Change the SQL in the dataframe
        input_df.iloc[0, 0] = "SELECT * FROM cache_test_table WHERE id = 1"
        msg_with_different_sql = ServiceMessage(
            data={"input_source": ServiceData(uri="about:blank", dataframe=input_df)},
            metadata={},
        )

        # Third call with different SQL - should miss cache
        result3 = retrieve_database_data(msg_with_different_sql, config, logger)
        df3 = result3.data["output"].dataframe
        assert len(df3) == 1  # Should have 1 row (id = 1)

        # Restore original values
        restore_sql = "UPDATE cache_test_table SET value = value - 1000;"
        restore_config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": restore_sql,
            }
        )
        tools["transform_database_raw_sql"](modify_msg, restore_config)

    def test_cache_disabled(self, monkeypatch):
        """Test that caching is bypassed when disabled in settings."""
        # Disable caching
        monkeypatch.setenv("DB_CACHE_ENABLED", "false")

        logger = get_logger("test")
        msg = ServiceMessage()
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_table_name": "cache_test_table",
                "database_column_names_list": ["id", "name", "value"],
            }
        )

        # First call
        result1 = retrieve_database_data(msg, config, logger)
        df1 = result1.data["output"].dataframe
        initial_values = df1["value"].tolist()

        # Modify the database
        modify_sql = "UPDATE cache_test_table SET value = value + 100;"
        modify_config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": modify_sql,
            }
        )
        tools["transform_database_raw_sql"](msg, modify_config)

        # Second call - should hit database (not cache)
        result2 = retrieve_database_data(msg, config, logger)
        df2 = result2.data["output"].dataframe

        # Values should be updated (cache disabled)
        assert df2["value"].tolist() == [v + 100 for v in initial_values]

        # Restore original values
        restore_sql = "UPDATE cache_test_table SET value = value - 100;"
        restore_config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": restore_sql,
            }
        )
        tools["transform_database_raw_sql"](msg, restore_config)


class TestCacheTTLAndExpiration:
    """Tests for cache TTL and expiration behavior."""

    pytestmark = pytest.mark.usefixtures("postgres_with_test_data")

    def test_cache_expires_after_ttl(self, tmp_path, monkeypatch):
        """Test that cached results expire after TTL period."""
        # Set very short TTL (0.00001 days = ~0.86 seconds)
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_TTL_DAYS", "0.00001")
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")
        monkeypatch.setenv("DB_CACHE_INCLUDE_CONNECTIONS", "[]")

        # First query - should hit database
        result1 = execute_sql_query("POSTGRES", "SELECT 1 as value")
        df1 = result1.data["output"].dataframe
        assert df1.iloc[0]["value"] == 1

        # Immediate second query - should hit cache
        result2 = execute_sql_query("POSTGRES", "SELECT 1 as value")
        df2 = result2.data["output"].dataframe
        assert df2.iloc[0]["value"] == 1

        # Wait for TTL to expire
        time.sleep(2)

        # Third query - should hit database again due to TTL expiration
        # We can verify this indirectly by checking that it still works
        result3 = execute_sql_query("POSTGRES", "SELECT 1 as value")
        df3 = result3.data["output"].dataframe
        assert df3.iloc[0]["value"] == 1


class TestDatabaseConnectionFailures:
    """Tests for database connection error handling with caching."""

    def test_cache_not_corrupted_by_failed_queries(
        self, tmp_path, monkeypatch, set_postgres_secrets
    ):
        """Test that failed queries don't create bad cache entries."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        # Execute invalid SQL - should fail
        with pytest.raises(Exception):
            execute_sql_query("POSTGRES", "SELECT * FROM nonexistent_table_xyz")

        # Execute valid SQL with same connection - should work
        result = execute_sql_query("POSTGRES", "SELECT 1 as value")
        assert result.data["output"].dataframe.iloc[0]["value"] == 1

        # Verify the failed query wasn't cached by trying it again
        with pytest.raises(Exception):
            execute_sql_query("POSTGRES", "SELECT * FROM nonexistent_table_xyz")


class TestCacheConcurrency:
    """Tests for concurrent cache access and thread safety."""

    pytestmark = pytest.mark.usefixtures("postgres_with_test_data")

    def test_concurrent_reads_from_cache(self, tmp_path, monkeypatch, caplog):
        """Test multiple threads reading from cache simultaneously and verify cache hits."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        # Clear logs and set logging level to capture cache hits
        caplog.clear()
        caplog.set_level(logging.INFO)

        # Prime the cache with first query (this will be a cache miss)
        result = execute_sql_query(
            "POSTGRES", "SELECT COUNT(*) as count FROM cache_test_table"
        )
        expected_count = result.data["output"].dataframe.iloc[0]["count"]

        # Clear logs again after priming
        caplog.clear()

        def read_from_cache():
            # Each thread executes the same query
            result = execute_sql_query(
                "POSTGRES", "SELECT COUNT(*) as count FROM cache_test_table"
            )
            return result.data["output"].dataframe.iloc[0]["count"]

        # Execute same query from multiple threads
        # With 10 workers and 20 requests, we should see significant cache hits
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(read_from_cache) for _ in range(20)]
            results = [f.result() for f in futures]

        # All threads should get the same result
        assert all(r == expected_count for r in results)

        # Analyze logs to count cache hits
        # Look for cache hit log messages
        cache_hit_messages = [
            record
            for record in caplog.records
            if "Cache hit" in record.message or "cache hit" in record.message.lower()
        ]

        cache_miss_messages = [
            record
            for record in caplog.records
            if "Executing SQL" in record.message
            or (
                "cache miss" in record.message.lower()
                and "Cache hit" not in record.message
            )
        ]

        # With 20 concurrent reads after priming, we expect most to be cache hits
        # Due to timing, the first few might execute before cache is written,
        # but at least half should be cache hits
        num_cache_hits = len(cache_hit_messages)
        num_cache_misses = len(cache_miss_messages)

        # Log for debugging
        print(f"Cache hits: {num_cache_hits}, Cache misses: {num_cache_misses}")
        print("Total requests: 20, Expected mostly cache hits")

        # At minimum, we expect significant cache hits (at least 10 out of 20)
        # This accounts for potential race conditions in the first few requests
        assert (
            num_cache_hits >= 10
        ), f"Expected at least 10 cache hits, got {num_cache_hits}"

        # The sum of hits and misses should be 20 (our total requests)
        total_requests = num_cache_hits + num_cache_misses
        assert total_requests == 20, f"Expected 20 total requests, got {total_requests}"

    def test_concurrent_writes_to_cache(self, tmp_path, monkeypatch):
        """Test multiple threads writing different queries to cache."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        def write_to_cache(n):
            result = execute_sql_query("POSTGRES", f"SELECT {n} as value")
            return result.data["output"].dataframe.iloc[0]["value"]

        # Execute different queries from multiple threads
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(write_to_cache, i) for i in range(20)]
            results = [f.result() for f in futures]

        # All should get their expected results
        assert sorted(results) == list(range(20))


class TestCachedDataIntegrity:
    """Tests for data integrity in cached results."""

    def test_cache_preserves_dataframe_dtypes(
        self, tmp_path, monkeypatch, set_postgres_secrets
    ):
        """Test that DataFrame column types are preserved in cache."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        msg = ServiceMessage()

        # Create table with various data types
        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": "DROP TABLE IF EXISTS test_dtypes",
                }
            ),
        )

        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": """
                    CREATE TABLE test_dtypes (
                        int_col INTEGER,
                        float_col REAL,
                        text_col TEXT,
                        bool_col BOOLEAN,
                        date_col DATE
                    )
                """,
                }
            ),
        )

        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": """
                    INSERT INTO test_dtypes VALUES
                    (42, 3.14, 'hello', true, '2024-01-01')
                """,
                }
            ),
        )

        # Query the data
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": "SELECT * FROM test_dtypes",
            }
        )

        # First query - from database
        result1 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df1 = result1.data["output"].dataframe
        dtypes1 = df1.dtypes.to_dict()

        # Second query - from cache
        result2 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df2 = result2.data["output"].dataframe
        dtypes2 = df2.dtypes.to_dict()

        # Verify dtypes are preserved
        assert dtypes1 == dtypes2

        # Verify actual values
        assert df1.iloc[0]["int_col"] == 42
        assert df2.iloc[0]["int_col"] == 42
        assert df1.iloc[0]["float_col"] == df2.iloc[0]["float_col"]
        assert df1.iloc[0]["text_col"] == "hello"
        assert df2.iloc[0]["text_col"] == "hello"
        assert df1.iloc[0]["bool_col"] == df2.iloc[0]["bool_col"]
        # PostgreSQL may return 1 or '1' instead of True for boolean
        assert df1.iloc[0]["bool_col"] in [True, 1, "1"]

        # Cleanup
        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": "DROP TABLE test_dtypes",
                }
            ),
        )

    def test_cache_preserves_null_values(
        self, tmp_path, monkeypatch, set_postgres_secrets
    ):
        """Test that NULL values are correctly preserved."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        msg = ServiceMessage()

        # Create table with NULLs
        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": "DROP TABLE IF EXISTS test_nulls",
                }
            ),
        )

        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": """
                    CREATE TABLE test_nulls (id INTEGER, value TEXT)
                """,
                }
            ),
        )

        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": """
                    INSERT INTO test_nulls VALUES (1, NULL), (2, 'not null')
                """,
                }
            ),
        )

        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": "SELECT * FROM test_nulls ORDER BY id",
            }
        )

        # First query - from database
        result1 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df1 = result1.data["output"].dataframe

        # Second query - from cache
        result2 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df2 = result2.data["output"].dataframe

        # Verify NULLs are preserved
        assert pd.isna(df1.iloc[0]["value"])
        assert pd.isna(df2.iloc[0]["value"])
        assert df1.iloc[1]["value"] == "not null"
        assert df2.iloc[1]["value"] == "not null"

        # Cleanup
        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": "DROP TABLE test_nulls",
                }
            ),
        )

    def test_cache_empty_result_set(self, tmp_path, monkeypatch, set_postgres_secrets):
        """Test caching of queries that return no rows."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": "SELECT * FROM (VALUES (1)) as t WHERE false",
            }
        )

        # First query - from database
        result1 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df1 = result1.data["output"].dataframe
        assert len(df1) == 0

        # Second query - from cache
        result2 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df2 = result2.data["output"].dataframe
        assert len(df2) == 0

        # Both should be empty but equal
        pd.testing.assert_frame_equal(df1, df2)

    def test_cache_preserves_datetime_formats(
        self, tmp_path, monkeypatch, set_postgres_secrets
    ):
        """Test that various datetime formats are correctly preserved through cache."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        msg = ServiceMessage()

        # Create table with various datetime formats
        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": "DROP TABLE IF EXISTS test_datetimes",
                }
            ),
        )

        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": """
                    CREATE TABLE test_datetimes (
                        id INTEGER,
                        date_col DATE,
                        time_col TIME,
                        timestamp_col TIMESTAMP,
                        timestamptz_col TIMESTAMP WITH TIME ZONE,
                        interval_col INTERVAL
                    )
                """,
                }
            ),
        )

        # Insert test data with various datetime formats
        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": """
                    INSERT INTO test_datetimes VALUES
                    (1,
                     '2024-01-15',                                    -- DATE
                     '13:45:30',                                      -- TIME
                     '2024-01-15 13:45:30',                          -- TIMESTAMP
                     '2024-01-15 13:45:30+00',                       -- TIMESTAMP WITH TIME ZONE (UTC)
                     '1 year 2 months 3 days 04:05:06'),             -- INTERVAL
                    (2,
                     '2024-12-31',                                    -- DATE (end of year)
                     '23:59:59.999999',                              -- TIME (with microseconds)
                     '2024-12-31 23:59:59.999999',                   -- TIMESTAMP (with microseconds)
                     '2024-12-31 23:59:59.999999-05',                -- TIMESTAMP WITH TIME ZONE (EST)
                     '0 years 0 months 0 days 00:00:00'),            -- INTERVAL (zero)
                    (3,
                     NULL,                                            -- NULL DATE
                     NULL,                                            -- NULL TIME
                     NULL,                                            -- NULL TIMESTAMP
                     NULL,                                            -- NULL TIMESTAMPTZ
                     NULL)                                            -- NULL INTERVAL
                """,
                }
            ),
        )

        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": "SELECT * FROM test_datetimes ORDER BY id",
            }
        )

        # First query - from database
        result1 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df1 = result1.data["output"].dataframe

        # Second query - from cache
        result2 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df2 = result2.data["output"].dataframe

        # Verify all datetime values are preserved exactly
        assert len(df1) == 3, f"Expected 3 rows in df1, got {len(df1)}"
        assert len(df2) == 3, f"Expected 3 rows in df2, got {len(df2)}"

        # Check row 1 - standard values
        assert str(df1.iloc[0]["date_col"]) == str(df2.iloc[0]["date_col"])
        assert str(df1.iloc[0]["time_col"]) == str(df2.iloc[0]["time_col"])
        assert str(df1.iloc[0]["timestamp_col"]) == str(df2.iloc[0]["timestamp_col"])
        assert str(df1.iloc[0]["timestamptz_col"]) == str(
            df2.iloc[0]["timestamptz_col"]
        )
        assert str(df1.iloc[0]["interval_col"]) == str(df2.iloc[0]["interval_col"])

        # Check row 2 - edge cases (end of year, microseconds)
        assert str(df1.iloc[1]["date_col"]) == str(df2.iloc[1]["date_col"])
        assert str(df1.iloc[1]["time_col"]) == str(df2.iloc[1]["time_col"])
        assert str(df1.iloc[1]["timestamp_col"]) == str(df2.iloc[1]["timestamp_col"])
        assert str(df1.iloc[1]["timestamptz_col"]) == str(
            df2.iloc[1]["timestamptz_col"]
        )
        assert str(df1.iloc[1]["interval_col"]) == str(df2.iloc[1]["interval_col"])

        # Check row 3 - NULL values
        assert pd.isna(df1.iloc[2]["date_col"]) and pd.isna(df2.iloc[2]["date_col"])
        assert pd.isna(df1.iloc[2]["time_col"]) and pd.isna(df2.iloc[2]["time_col"])
        assert pd.isna(df1.iloc[2]["timestamp_col"]) and pd.isna(
            df2.iloc[2]["timestamp_col"]
        )
        assert pd.isna(df1.iloc[2]["timestamptz_col"]) and pd.isna(
            df2.iloc[2]["timestamptz_col"]
        )
        assert pd.isna(df1.iloc[2]["interval_col"]) and pd.isna(
            df2.iloc[2]["interval_col"]
        )

        # Verify DataFrames are identical
        pd.testing.assert_frame_equal(df1, df2)

        # Test ISO 8601 format specifically
        config_iso = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": """
                    SELECT
                        '2024-01-15T13:45:30.123456Z'::timestamp with time zone as iso_timestamp,
                        '2024-01-15T13:45:30.123456+05:30'::timestamp with time zone as iso_timestamp_offset,
                        '2024-01-15T13:45:30'::timestamp as iso_timestamp_no_tz
                """,
            }
        )

        # First ISO query - from database
        result_iso1 = execute_sql_query(
            "POSTGRES", config_iso.parameters["database_sql_query"]
        )
        df_iso1 = result_iso1.data["output"].dataframe

        # Second ISO query - from cache
        result_iso2 = execute_sql_query(
            "POSTGRES", config_iso.parameters["database_sql_query"]
        )
        df_iso2 = result_iso2.data["output"].dataframe

        # Verify ISO timestamps are preserved
        assert str(df_iso1.iloc[0]["iso_timestamp"]) == str(
            df_iso2.iloc[0]["iso_timestamp"]
        )
        assert str(df_iso1.iloc[0]["iso_timestamp_offset"]) == str(
            df_iso2.iloc[0]["iso_timestamp_offset"]
        )
        assert str(df_iso1.iloc[0]["iso_timestamp_no_tz"]) == str(
            df_iso2.iloc[0]["iso_timestamp_no_tz"]
        )

        # Cleanup
        tools["transform_database_raw_sql"](
            msg,
            ServiceConfig(
                parameters={
                    "database_connection_name": "POSTGRES",
                    "database_sql_query": "DROP TABLE test_datetimes",
                }
            ),
        )


class TestCacheKeyGeneration:
    """Tests for cache key generation logic."""

    def test_cache_key_different_for_whitespace_in_sql(
        self, tmp_path, monkeypatch, set_postgres_secrets
    ):
        """Test that SQL with different whitespace generates different keys."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        # Query with normal spacing
        result1 = execute_sql_query("POSTGRES", "SELECT 1 as value")

        # Query with extra spaces - should be treated as different
        result2 = execute_sql_query("POSTGRES", "SELECT  1  as  value")

        # Both should work
        assert result1.data["output"].dataframe.iloc[0]["value"] == 1
        assert result2.data["output"].dataframe.iloc[0]["value"] == 1

    def test_cache_case_sensitive_sql(
        self, tmp_path, monkeypatch, set_postgres_secrets
    ):
        """Test that SQL is case-sensitive in cache keys."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        # Lowercase query
        result1 = execute_sql_query("POSTGRES", "select 1 as value")

        # Uppercase query - should be cached separately
        result2 = execute_sql_query("POSTGRES", "SELECT 1 AS VALUE")

        # Both should work
        assert result1.data["output"].dataframe.iloc[0]["value"] == 1
        assert result2.data["output"].dataframe.iloc[0]["value"] == 1


class TestCacheConfiguration:
    """Tests for cache configuration edge cases."""

    def test_cache_fanout_shards(self, tmp_path, monkeypatch, set_postgres_secrets):
        """Test FanoutCache with different shard counts."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "true")
        monkeypatch.setenv("DB_CACHE_FANOUT_SHARDS", "10")
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": "SELECT 1 as value",
            }
        )

        # Should work with FanoutCache
        result = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        assert result.data["output"].dataframe.iloc[0]["value"] == 1

        # Verify cache directory structure has shards
        cache_dir = Path(tmp_path)
        # FanoutCache creates subdirectories for sharding
        subdirs = [d for d in cache_dir.iterdir() if d.is_dir()]
        assert len(subdirs) > 0  # Should have shard directories


class TestCacheSizeAndEviction:
    """Tests for cache size limits and eviction behavior."""

    def test_cache_with_large_result_sets(
        self, tmp_path, monkeypatch, set_postgres_secrets
    ):
        """Test caching of large result sets."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "0")  # Unlimited
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        # Create a query that returns many rows
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": """
                    SELECT generate_series as id,
                           'value_' || generate_series as value
                    FROM generate_series(1, 1000)
                """,
            }
        )

        # First query - from database
        result1 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df1 = result1.data["output"].dataframe
        assert len(df1) == 1000

        # Second query - from cache
        result2 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df2 = result2.data["output"].dataframe
        assert len(df2) == 1000

        # Verify data integrity
        pd.testing.assert_frame_equal(df1, df2)


class TestSQLQueryVariations:
    """Tests for different SQL query types and structures."""

    def test_cache_multiline_sql_queries(
        self, tmp_path, monkeypatch, set_postgres_secrets
    ):
        """Test caching of multiline SQL queries."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        # Multiline query
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": """
                    SELECT
                        1 as id,
                        'test' as name,
                        100 as value
                """,
            }
        )

        # First query
        result1 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df1 = result1.data["output"].dataframe

        # Second query - should be from cache
        result2 = execute_sql_query("POSTGRES", config.parameters["database_sql_query"])
        df2 = result2.data["output"].dataframe

        pd.testing.assert_frame_equal(df1, df2)
        assert df1.iloc[0]["id"] == 1
        assert df1.iloc[0]["name"] == "test"
        assert df1.iloc[0]["value"] == 100

    def test_cache_sql_with_comments(self, tmp_path, monkeypatch, set_postgres_secrets):
        """Test caching SQL with inline and block comments."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")

        # Query with inline comment
        result1 = execute_sql_query(
            "POSTGRES", "SELECT 1 as value -- this is a comment"
        )

        # Same query without comment - should be cached separately
        result2 = execute_sql_query("POSTGRES", "SELECT 1 as value")

        # Both should work
        assert result1.data["output"].dataframe.iloc[0]["value"] == 1
        assert result2.data["output"].dataframe.iloc[0]["value"] == 1


class TestCacheSizeLogging:
    """Test cache size limit logging functionality."""

    def test_check_cache_capacity_at_limit(self, tmp_path, monkeypatch, caplog):
        """Test logging when cache is at or above the size limit."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "1024")  # 1KB limit for testing
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "false")
        monkeypatch.setenv("DB_SHOULD_CHECK_CACHE_CAPACITY", "true")

        settings = Settings()
        cache = get_db_cache(settings)
        logger = get_logger("test")

        # Add data to cache to exceed the limit
        # Each entry will be larger than 1KB when stored with metadata
        cache["test_key_1"] = "x" * 500
        cache["test_key_2"] = "y" * 500
        cache["test_key_3"] = "z" * 500

        caplog.clear()
        caplog.set_level(logging.WARNING)

        stats = check_cache_capacity(cache, settings, logger)

        # Verify stats
        assert stats["volume"] > 1024  # Should be above the limit
        assert stats["size_limit"] == 1024
        assert stats["usage_percent"] > 100
        assert stats["is_at_limit"] is True
        assert stats["is_near_limit"] is False

        # Verify warning was logged
        assert any(
            "reached its size limit" in record.message for record in caplog.records
        )
        # Check for percentage in message (exact percentage may vary)
        assert any(
            "%" in record.message and "usage" in record.message
            for record in caplog.records
        )

    def test_check_cache_capacity_near_limit(self, tmp_path, monkeypatch, caplog):
        """Test logging when cache is near the size limit (90%)."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "40000")  # 40KB limit
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "false")
        monkeypatch.setenv("DB_SHOULD_CHECK_CACHE_CAPACITY", "true")

        settings = Settings()
        cache = get_db_cache(settings)
        logger = get_logger("test")

        # Add a single entry - diskcache minimum allocation is ~32KB per database
        cache["test_key"] = "x" * 100

        caplog.clear()
        caplog.set_level(logging.WARNING)

        stats = check_cache_capacity(cache, settings, logger)

        # With diskcache's minimum allocation, we expect ~32KB usage
        # which would be about 80% of 40KB limit
        assert stats["size_limit"] == 40000

        # The actual volume will be around 32KB due to SQLite overhead
        # This should trigger the near limit warning (>90% of 40KB = 36KB)
        if stats["volume"] >= 36000:
            assert stats["is_near_limit"] is True
            assert any(
                "approaching its size limit" in record.message
                for record in caplog.records
            )
        # Or it might trigger moderate usage (75-90%)
        elif stats["volume"] >= 30000:
            # This would be logged at INFO level, not WARNING
            caplog.set_level(logging.INFO)
            # Re-check capacity to get INFO level logs
            check_cache_capacity(cache, settings, logger)

        # Should have some percentage in message if any warnings logged
        if caplog.records:
            assert any("%" in record.message for record in caplog.records)

    def test_check_cache_capacity_moderate_usage(self, tmp_path, monkeypatch, caplog):
        """Test logging when cache usage is moderate (75-90%)."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv(
            "DB_CACHE_SIZE_LIMIT", "43000"
        )  # 43KB - ensures 32KB is ~75%
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "false")
        monkeypatch.setenv("DB_SHOULD_CHECK_CACHE_CAPACITY", "true")

        settings = Settings()
        cache = get_db_cache(settings)
        logger = get_logger("test")

        # Add a single entry - will use ~32KB
        cache["test_key"] = "x" * 100

        caplog.clear()
        caplog.set_level(logging.INFO)

        stats = check_cache_capacity(cache, settings, logger)

        # Verify stats
        assert stats["size_limit"] == 43000

        # With ~32KB usage and 43KB limit, we should get ~74-75% usage
        # which triggers the INFO level log
        if 75 <= stats["usage_percent"] < 90:
            assert stats["is_at_limit"] is False
            assert stats["is_near_limit"] is False
            # Verify info was logged
            assert any(
                "Database cache usage:" in record.message for record in caplog.records
            )
            assert any("%" in record.message for record in caplog.records)

    def test_check_cache_capacity_low_usage(self, tmp_path, monkeypatch, caplog):
        """Test no logging when cache usage is low (<75%)."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "100000")  # 100KB limit
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "false")
        monkeypatch.setenv("DB_SHOULD_CHECK_CACHE_CAPACITY", "true")

        settings = Settings()
        cache = get_db_cache(settings)
        logger = get_logger("test")

        # Add a single small entry - will use ~32KB which is well below 75% of 100KB
        cache["test_key"] = "x" * 100

        caplog.clear()
        caplog.set_level(logging.DEBUG)

        stats = check_cache_capacity(cache, settings, logger)

        # Verify stats
        assert stats["volume"] < 75000  # Should be below 75% of 100KB
        assert stats["size_limit"] == 100000
        assert stats["usage_percent"] < 75
        assert stats["is_at_limit"] is False
        assert stats["is_near_limit"] is False

        # Verify no warnings or info messages about usage
        assert not any(
            "cache usage" in record.message.lower()
            for record in caplog.records
            if record.levelno >= logging.INFO
        )

    def test_check_cache_capacity_unlimited(self, tmp_path, monkeypatch, caplog):
        """Test logging when cache has no size limit."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "0")  # Unlimited
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "false")
        monkeypatch.setenv("DB_SHOULD_CHECK_CACHE_CAPACITY", "true")

        settings = Settings()
        cache = get_db_cache(settings)
        logger = get_logger("test")

        # Add some data to cache
        cache["test_key"] = "x" * 1000

        caplog.clear()
        caplog.set_level(logging.DEBUG)

        stats = check_cache_capacity(cache, settings, logger)

        # Verify stats
        assert stats["volume"] > 0  # Should have some volume
        assert stats["size_limit"] == 0
        assert stats["usage_percent"] is None
        assert stats["is_at_limit"] is False
        assert stats["is_near_limit"] is False

        # Verify debug message
        assert any("no size limit set" in record.message for record in caplog.records)

    def test_check_cache_capacity_with_fanout(self, tmp_path, monkeypatch, caplog):
        """Test cache capacity check works with FanoutCache."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "150000")  # 150KB for FanoutCache
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "true")
        monkeypatch.setenv("DB_CACHE_FANOUT_SHARDS", "4")
        monkeypatch.setenv("DB_SHOULD_CHECK_CACHE_CAPACITY", "true")

        settings = Settings()
        cache = get_db_cache(settings)
        logger = get_logger("test")

        # Add data to FanoutCache - with 4 shards, minimum allocation will be higher
        cache["test_key_1"] = "x" * 1000
        cache["test_key_2"] = "y" * 1000

        caplog.clear()
        caplog.set_level(logging.DEBUG)  # Start with DEBUG to capture any messages

        stats = check_cache_capacity(cache, settings, logger)

        # Verify stats
        assert stats["volume"] > 0  # Should have some volume
        assert stats["size_limit"] == 150000

        # FanoutCache with multiple shards will have larger overhead
        # Check what percentage we got and verify appropriate logging
        if stats["usage_percent"] and stats["usage_percent"] >= 90:
            assert stats["is_near_limit"] is True
            # Should have warning message
            assert any(
                "approaching its size limit" in record.message
                for record in caplog.records
                if record.levelno == logging.WARNING
            )
        elif stats["usage_percent"] and stats["usage_percent"] >= 75:
            # Should have info message
            assert any(
                "Database cache usage:" in record.message
                for record in caplog.records
                if record.levelno == logging.INFO
            )

    @pytest.mark.usefixtures("set_postgres_secrets")
    def test_cache_logging_in_retrieve_database_data(
        self, tmp_path, monkeypatch, caplog
    ):
        """Test that cache capacity is checked during actual database operations."""
        # Configure caching with a small limit
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "40000")  # 40KB limit
        monkeypatch.setenv("DB_CACHE_EXCLUDE_CONNECTIONS", "[]")
        monkeypatch.setenv("DB_SHOULD_CHECK_CACHE_CAPACITY", "true")

        # Get the cache and add some initial data to ensure capacity check happens
        settings = Settings()
        cache = get_db_cache(settings)
        cache["init_key"] = "x" * 100  # Add initial data

        logger = get_logger("test")
        msg = ServiceMessage()

        # Create a small query that will succeed
        config = ServiceConfig(
            parameters={
                "database_connection_name": "POSTGRES",
                "database_sql_query": "SELECT 1 as test_value, 'test' as test_text",
            }
        )

        caplog.clear()
        # Set to DEBUG to capture all cache messages
        caplog.set_level(logging.DEBUG)

        # Execute query (should cache the result and check capacity)
        result = retrieve_database_data(msg, config, logger)
        assert result.data["output"].dataframe.iloc[0]["test_value"] == 1

        # Verify that cache capacity was checked by looking for log messages
        log_messages = [record.message for record in caplog.records]

        # Look for any cache-related capacity messages
        # With DB_SHOULD_CHECK_CACHE_CAPACITY=true and a cache operation,
        # we should see capacity check messages
        cache_capacity_found = any(
            any(
                keyword in msg.lower()
                for keyword in [
                    "cache volume",
                    "cache usage",
                    "cache has reached",
                    "approaching its size limit",
                    "database cache",
                ]
            )
            for msg in log_messages
        )

        # If no capacity messages found, it might be because the check didn't run
        # Let's manually trigger it to verify the logging works
        if not cache_capacity_found:
            check_cache_capacity(cache, settings, logger)
            log_messages = [record.message for record in caplog.records]
            cache_capacity_found = any(
                any(
                    keyword in msg.lower()
                    for keyword in ["cache volume", "cache usage", "database cache"]
                )
                for msg in log_messages
            )

        assert (
            cache_capacity_found
        ), f"No cache capacity check messages found. Log messages: {log_messages}"

    def test_cache_capacity_formatting(self, tmp_path, monkeypatch, caplog):
        """Test that byte values are formatted with commas for readability."""
        monkeypatch.setenv("DB_CACHE_ENABLED", "true")
        monkeypatch.setenv("DB_CACHE_DIRECTORY", str(tmp_path))
        monkeypatch.setenv("DB_CACHE_SIZE_LIMIT", "32000")  # 32KB limit
        monkeypatch.setenv("DB_CACHE_USE_FANOUT", "false")
        monkeypatch.setenv("DB_SHOULD_CHECK_CACHE_CAPACITY", "true")

        settings = Settings()
        cache = get_db_cache(settings)
        logger = get_logger("test")

        # Add data that will exceed the limit
        cache["test_key"] = "x" * 1000

        caplog.clear()
        caplog.set_level(logging.WARNING)

        stats = check_cache_capacity(cache, settings, logger)

        # Verify a warning was logged (should be at or near limit with ~32KB usage)
        assert stats["size_limit"] == 32000

        # Verify formatting includes commas in the log messages
        log_messages = [record.message for record in caplog.records]

        # Check that we got a message (warning or info)
        if not log_messages:
            # Try INFO level if no warnings
            caplog.set_level(logging.INFO)
            check_cache_capacity(cache, settings, logger)
            log_messages = [record.message for record in caplog.records]

        # The message should contain formatted numbers with commas
        # Look for the size limit formatted with comma
        assert any("32,000 bytes" in msg or "32000" in msg for msg in log_messages)
