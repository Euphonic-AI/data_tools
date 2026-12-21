"""Tests for SQL multi-statement validation."""

import pytest
from common_core.tools.tool_utilities import validate_single_statement_sql


class TestSQLValidation:
    """Test multi-statement SQL detection."""

    def test_single_statement_allowed(self):
        """Single statements should pass validation."""
        # Basic single statements
        validate_single_statement_sql("SELECT * FROM users")
        validate_single_statement_sql("SELECT * FROM users;")
        validate_single_statement_sql("INSERT INTO users (name) VALUES ('test')")
        validate_single_statement_sql("UPDATE users SET active = true")
        validate_single_statement_sql("DELETE FROM users WHERE id = 1")
        validate_single_statement_sql("CREATE TABLE test (id INT)")

    def test_semicolons_in_string_literals(self):
        """Semicolons inside string literals should not trigger validation."""
        validate_single_statement_sql("SELECT * FROM users WHERE name = 'test;value'")
        validate_single_statement_sql(
            "INSERT INTO users (name) VALUES ('O''Brien; test')"
        )
        validate_single_statement_sql(
            'SELECT * FROM users WHERE description = "multi;part;text"'
        )

    def test_comments_with_semicolons(self):
        """Semicolons in comments should not trigger validation."""
        validate_single_statement_sql("SELECT * FROM users -- comment; with semicolon")
        validate_single_statement_sql(
            "/* comment; with; semicolons */ SELECT * FROM users"
        )
        validate_single_statement_sql(
            """
            SELECT * FROM users
            -- This is a comment; with semicolons;
            WHERE active = true
            """
        )

    def test_multiline_single_statement(self):
        """Multi-line single statements should pass."""
        validate_single_statement_sql(
            """
            SELECT
                id,
                name,
                email
            FROM users
            WHERE active = true
            ORDER BY name
            """
        )
        validate_single_statement_sql(
            """
            CREATE TABLE test (
                id SERIAL PRIMARY KEY,
                name VARCHAR(100),
                created_at TIMESTAMP DEFAULT NOW()
            )
            """
        )

    def test_multiple_statements_rejected(self):
        """Multiple statements should raise ValueError."""
        with pytest.raises(ValueError, match="Multiple SQL statements"):
            validate_single_statement_sql("SELECT 1; SELECT 2")

        with pytest.raises(ValueError, match="Multiple SQL statements"):
            validate_single_statement_sql("DROP TABLE users; DROP TABLE orders")

        with pytest.raises(ValueError, match="Multiple SQL statements"):
            validate_single_statement_sql(
                "CREATE SCHEMA test; CREATE TABLE test.t (id INT)"
            )

        with pytest.raises(ValueError, match="Multiple SQL statements"):
            validate_single_statement_sql(
                "INSERT INTO users VALUES (1); UPDATE users SET active = true"
            )

        with pytest.raises(ValueError, match="Multiple SQL statements"):
            validate_single_statement_sql("SELECT 1; SELECT 2; SELECT 3")

    def test_empty_queries(self):
        """Empty queries should not raise errors."""
        validate_single_statement_sql("")
        validate_single_statement_sql("   ")
        validate_single_statement_sql("\n\n")

    def test_complex_real_world_cases(self):
        """Test real-world edge cases."""
        # CREATE TABLE with string defaults containing semicolons
        validate_single_statement_sql(
            """
            CREATE TABLE config (
                key VARCHAR(100),
                value TEXT DEFAULT 'default;value;here'
            )
            """
        )

        # Query with multiple string literals
        validate_single_statement_sql(
            """
            SELECT * FROM users
            WHERE name IN ('John;Doe', 'Jane;Smith')
            """
        )

        # Complex comment scenarios
        validate_single_statement_sql(
            """
            /* This is a multi-line comment
               with semicolons; in it;
               spanning multiple lines */
            SELECT * FROM users
            """
        )

    def test_error_message_helpful(self):
        """Error messages should be clear and actionable."""
        with pytest.raises(ValueError) as excinfo:
            validate_single_statement_sql("SELECT 1; SELECT 2")

        error_msg = str(excinfo.value)
        assert "Multiple SQL statements detected" in error_msg
        assert "ODBC drivers" in error_msg
        assert "dataframe_sql_query_column_name" in error_msg
