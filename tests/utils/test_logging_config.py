"""Tests for centralized logging configuration."""

import json
import logging
import os
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from common_core.utils.logging_config import (
    configure_logging,
    GCPJsonFormatter,
    StdoutFilter,
    StderrFilter,
)


class TestLoggingFilters:
    """Test custom logging filters."""

    def test_stdout_filter_allows_info_and_debug(self):
        """Test that StdoutFilter allows INFO and DEBUG levels."""
        filter_obj = StdoutFilter()

        debug_record = logging.LogRecord(
            "test", logging.DEBUG, "test.py", 1, "msg", (), None
        )
        info_record = logging.LogRecord(
            "test", logging.INFO, "test.py", 1, "msg", (), None
        )
        warning_record = logging.LogRecord(
            "test", logging.WARNING, "test.py", 1, "msg", (), None
        )
        error_record = logging.LogRecord(
            "test", logging.ERROR, "test.py", 1, "msg", (), None
        )

        assert filter_obj.filter(debug_record) is True
        assert filter_obj.filter(info_record) is True
        assert filter_obj.filter(warning_record) is False
        assert filter_obj.filter(error_record) is False

    def test_stderr_filter_allows_warning_and_above(self):
        """Test that StderrFilter allows WARNING and above levels."""
        filter_obj = StderrFilter()

        debug_record = logging.LogRecord(
            "test", logging.DEBUG, "test.py", 1, "msg", (), None
        )
        info_record = logging.LogRecord(
            "test", logging.INFO, "test.py", 1, "msg", (), None
        )
        warning_record = logging.LogRecord(
            "test", logging.WARNING, "test.py", 1, "msg", (), None
        )
        error_record = logging.LogRecord(
            "test", logging.ERROR, "test.py", 1, "msg", (), None
        )
        critical_record = logging.LogRecord(
            "test", logging.CRITICAL, "test.py", 1, "msg", (), None
        )

        assert filter_obj.filter(debug_record) is False
        assert filter_obj.filter(info_record) is False
        assert filter_obj.filter(warning_record) is True
        assert filter_obj.filter(error_record) is True
        assert filter_obj.filter(critical_record) is True


class TestGCPJsonFormatter:
    """Test GCP Cloud Logging JSON formatter."""

    def test_gcp_formatter_outputs_valid_json(self):
        """Test that GCPJsonFormatter outputs valid JSON."""
        formatter = GCPJsonFormatter()

        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname="/path/to/file.py",
            lineno=42,
            msg="Test message",
            args=(),
            exc_info=None,
        )

        output = formatter.format(record)
        parsed = json.loads(output)

        assert parsed["severity"] == "INFO"
        assert parsed["message"] == "Test message"
        assert parsed["logger"] == "test.logger"
        assert "timestamp" in parsed
        assert (
            parsed["logging.googleapis.com/sourceLocation"]["file"]
            == "/path/to/file.py"
        )
        assert parsed["logging.googleapis.com/sourceLocation"]["line"] == 42

    def test_gcp_formatter_severity_mapping(self):
        """Test that all Python log levels map to correct GCP severities."""
        formatter = GCPJsonFormatter()

        level_mappings = [
            (logging.DEBUG, "DEBUG"),
            (logging.INFO, "INFO"),
            (logging.WARNING, "WARNING"),
            (logging.ERROR, "ERROR"),
            (logging.CRITICAL, "CRITICAL"),
        ]

        for python_level, expected_gcp_severity in level_mappings:
            record = logging.LogRecord(
                name="test",
                level=python_level,
                pathname="test.py",
                lineno=1,
                msg="Test",
                args=(),
                exc_info=None,
            )
            output = formatter.format(record)
            parsed = json.loads(output)
            assert (
                parsed["severity"] == expected_gcp_severity
            ), f"Expected {expected_gcp_severity} for level {python_level}"

    def test_gcp_formatter_includes_exception(self):
        """Test that GCPJsonFormatter includes exception info."""
        formatter = GCPJsonFormatter()

        try:
            raise ValueError("Test error")
        except ValueError:
            exc_info = sys.exc_info()

        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="test.py",
            lineno=1,
            msg="Error occurred",
            args=(),
            exc_info=exc_info,
        )

        output = formatter.format(record)
        parsed = json.loads(output)

        assert "exception" in parsed
        assert "ValueError" in parsed["exception"]
        assert "Test error" in parsed["exception"]

    def test_gcp_formatter_includes_extra_fields(self):
        """Test that GCPJsonFormatter includes extra fields in JSON output."""
        formatter = GCPJsonFormatter()

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="db_tool_usage",
            args=(),
            exc_info=None,
        )
        record.audit_type = "db_tool_usage"
        record.tool = "retrieve_database_data"
        record.connection_name = "POSTGRES"

        output = formatter.format(record)
        parsed = json.loads(output)

        assert parsed["audit_type"] == "db_tool_usage"
        assert parsed["tool"] == "retrieve_database_data"
        assert parsed["connection_name"] == "POSTGRES"

    def test_gcp_formatter_extra_fields_do_not_override_standard_fields(self):
        """Test that extra fields cannot override standard JSON fields like severity."""
        formatter = GCPJsonFormatter()

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="test",
            args=(),
            exc_info=None,
        )
        record.severity = "CRITICAL"  # Attempt to override

        output = formatter.format(record)
        parsed = json.loads(output)

        assert parsed["severity"] == "INFO"  # Standard field wins

    def test_gcp_formatter_excludes_standard_log_record_attributes(self):
        """Test that standard LogRecord attributes are not duplicated in output."""
        formatter = GCPJsonFormatter()

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="test",
            args=(),
            exc_info=None,
        )

        output = formatter.format(record)
        parsed = json.loads(output)

        # Standard LogRecord internals should not leak into the JSON
        assert "levelno" not in parsed
        assert "args" not in parsed
        assert "created" not in parsed
        assert "msecs" not in parsed


class TestConfigureLogging:
    """Test the configure_logging function."""

    def setup_method(self):
        """Reset logging configuration before each test."""
        root_logger = logging.getLogger()
        self.original_handlers = root_logger.handlers[:]
        self.original_level = root_logger.level
        self.original_filters = root_logger.filters[:]
        self.original_disabled = root_logger.disabled
        root_logger.handlers = []

    def teardown_method(self):
        """Restore original logging configuration after each test."""
        root_logger = logging.getLogger()
        root_logger.handlers = self.original_handlers
        root_logger.level = self.original_level
        root_logger.filters = self.original_filters
        root_logger.disabled = self.original_disabled

    def test_configure_logging_default_settings(self):
        """Test configure_logging with default settings (local mode)."""
        configure_logging(level="INFO", logging_type="local")

        root_logger = logging.getLogger()

        # Check that root logger has correct level (default INFO)
        assert root_logger.level == logging.INFO

        # Check that we have exactly 2 handlers (stdout + stderr) in local mode
        assert len(root_logger.handlers) == 2

    def test_configure_logging_custom_level(self):
        """Test configure_logging with custom log level."""
        configure_logging(level="DEBUG")
        assert logging.getLogger().level == logging.DEBUG

        configure_logging(level="WARNING")
        assert logging.getLogger().level == logging.WARNING

    def test_configure_logging_clears_existing_handlers(self):
        """Test that configure_logging removes existing handlers."""
        dummy_handler = logging.StreamHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(dummy_handler)

        configure_logging()

        assert dummy_handler not in root_logger.handlers

    def test_gcp_logging_mode_uses_single_stdout_handler(self):
        """Test that GCP logging mode uses only stdout."""
        configure_logging(logging_type="gcp")

        root_logger = logging.getLogger()

        assert len(root_logger.handlers) == 1

        handler = root_logger.handlers[0]
        assert isinstance(handler, logging.StreamHandler)
        assert handler.stream == sys.stdout

    def test_gcp_logging_mode_uses_json_formatter(self):
        """Test that GCP logging mode uses GCPJsonFormatter."""
        configure_logging(logging_type="gcp")

        root_logger = logging.getLogger()
        handler = root_logger.handlers[0]

        assert isinstance(handler.formatter, GCPJsonFormatter)

    def test_standard_mode_separates_streams(self):
        """Test that standard mode uses stdout and stderr."""
        configure_logging(logging_type="local")

        root_logger = logging.getLogger()
        assert len(root_logger.handlers) == 2

        streams = [
            h.stream
            for h in root_logger.handlers
            if isinstance(h, logging.StreamHandler)
        ]
        assert sys.stdout in streams
        assert sys.stderr in streams

    def test_env_var_logging_level(self):
        """Test that LOGGING_LEVEL env var is respected via Settings."""
        with patch.dict(
            os.environ, {"LOGGING_LEVEL": "WARNING", "LOGGING_TYPE": "local"}
        ):
            configure_logging()
            assert logging.getLogger().level == logging.WARNING

    def test_env_var_logging_type_gcp(self):
        """Test that LOGGING_TYPE=gcp env var is respected via Settings."""
        with patch.dict(os.environ, {"LOGGING_TYPE": "gcp"}):
            configure_logging()
            root_logger = logging.getLogger()
            assert len(root_logger.handlers) == 1
            assert isinstance(root_logger.handlers[0].formatter, GCPJsonFormatter)

    def test_explicit_params_override_env_vars(self):
        """Test that explicit parameters override environment variables."""
        with patch.dict(
            os.environ, {"LOGGING_LEVEL": "WARNING", "LOGGING_TYPE": "gcp"}
        ):
            configure_logging(level="DEBUG", logging_type="local")
            root_logger = logging.getLogger()
            assert root_logger.level == logging.DEBUG
            assert len(root_logger.handlers) == 2  # stdout + stderr


class TestLogMessageRouting:
    """Test that log messages are routed to correct streams."""

    def setup_method(self):
        """Reset logging configuration before each test."""
        root_logger = logging.getLogger()
        self.original_handlers = root_logger.handlers[:]
        self.original_level = root_logger.level
        self.original_filters = root_logger.filters[:]
        self.original_disabled = root_logger.disabled
        root_logger.handlers = []

    def teardown_method(self):
        """Restore original logging configuration after each test."""
        root_logger = logging.getLogger()
        root_logger.handlers = self.original_handlers
        root_logger.level = self.original_level
        root_logger.filters = self.original_filters
        root_logger.disabled = self.original_disabled

    def test_standard_mode_routes_correctly(self):
        """Test that standard mode routes logs to correct streams."""
        stdout_buffer = StringIO()
        stderr_buffer = StringIO()

        root_logger = logging.getLogger()
        root_logger.handlers = []

        formatter = logging.Formatter("%(levelname)s - %(message)s")

        stdout_handler = logging.StreamHandler(stdout_buffer)
        stdout_handler.setLevel(logging.DEBUG)
        stdout_handler.setFormatter(formatter)
        stdout_handler.addFilter(StdoutFilter())

        stderr_handler = logging.StreamHandler(stderr_buffer)
        stderr_handler.setLevel(logging.WARNING)
        stderr_handler.setFormatter(formatter)
        stderr_handler.addFilter(StderrFilter())

        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(stdout_handler)
        root_logger.addHandler(stderr_handler)

        test_logger = logging.getLogger("test.routing")
        test_logger.debug("Debug message")
        test_logger.info("Info message")
        test_logger.warning("Warning message")
        test_logger.error("Error message")

        stdout_content = stdout_buffer.getvalue()
        assert "DEBUG - Debug message" in stdout_content
        assert "INFO - Info message" in stdout_content
        assert "WARNING" not in stdout_content
        assert "ERROR" not in stdout_content

        stderr_content = stderr_buffer.getvalue()
        assert "DEBUG" not in stderr_content
        assert "INFO" not in stderr_content
        assert "WARNING - Warning message" in stderr_content
        assert "ERROR - Error message" in stderr_content

    def test_gcp_mode_all_to_stdout(self):
        """Test that GCP mode sends all levels to stdout with correct severity."""
        stdout_buffer = StringIO()

        root_logger = logging.getLogger()
        root_logger.handlers = []

        handler = logging.StreamHandler(stdout_buffer)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(GCPJsonFormatter())

        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(handler)

        test_logger = logging.getLogger("test.gcp")
        test_logger.debug("Debug message")
        test_logger.info("Info message")
        test_logger.warning("Warning message")
        test_logger.error("Error message")

        stdout_content = stdout_buffer.getvalue()
        lines = [line for line in stdout_content.strip().split("\n") if line]

        assert len(lines) == 4

        severities = []
        for line in lines:
            parsed = json.loads(line)
            severities.append(parsed["severity"])

        assert severities == ["DEBUG", "INFO", "WARNING", "ERROR"]
