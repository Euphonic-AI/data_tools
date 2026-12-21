"""Centralized logging configuration for all Euphonic services.

This module provides a unified logging setup that supports both human-readable
local development logs and GCP Cloud Logging structured JSON format.

Usage:
    from common_core.utils.logging_config import configure_logging

    # At application startup:
    configure_logging()  # Uses Settings from environment variables

    # Or with explicit overrides:
    configure_logging(level="INFO", logging_type="gcp")

Environment Variables (via Settings):
    LOGGING_LEVEL: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL). Default: INFO
    LOGGING_TYPE: 'local' for human-readable logs, 'gcp' for structured JSON. Default: local
    LOGGING_FORMAT: Format string for local logging. Default: standard format
"""

import datetime
import json
import logging
import sys
from typing import Literal, Optional

from common_core.global_config.settings import get_settings

# Mapping from Python log levels to GCP Cloud Logging severity levels
# https://cloud.google.com/logging/docs/reference/v2/rest/v2/LogEntry#LogSeverity
PYTHON_TO_GCP_SEVERITY = {
    "DEBUG": "DEBUG",
    "INFO": "INFO",
    "WARNING": "WARNING",
    "ERROR": "ERROR",
    "CRITICAL": "CRITICAL",
}


# Standard LogRecord attributes to exclude when merging extra fields.
# These are always present on every LogRecord and should not be forwarded.
_STANDARD_LOG_RECORD_KEYS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
)


class GCPJsonFormatter(logging.Formatter):
    """Formatter that outputs JSON for GCP Cloud Logging structured logging.

    GCP Cloud Logging automatically parses JSON logs and extracts the 'severity'
    field to set the log entry severity, rather than inferring from stdout/stderr.

    This solves the common issue where GCP marks all stderr output as ERROR severity,
    regardless of the actual log level in the message.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON with GCP-compatible fields."""
        log_entry = {
            "severity": PYTHON_TO_GCP_SEVERITY.get(record.levelname, "DEFAULT"),
            "message": record.getMessage(),
            "timestamp": datetime.datetime.fromtimestamp(
                record.created, tz=datetime.timezone.utc
            ).isoformat(),
            "logging.googleapis.com/sourceLocation": {
                "file": record.pathname,
                "line": record.lineno,
                "function": record.funcName,
            },
            "logger": record.name,
        }

        # Include exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        # Merge extra fields (passed via logger.info(..., extra={...}))
        # into the JSON payload so GCP Cloud Logging sinks can filter on them.
        for key, value in record.__dict__.items():
            if key not in _STANDARD_LOG_RECORD_KEYS and key not in log_entry:
                log_entry[key] = value

        return json.dumps(log_entry)


class StdoutFilter(logging.Filter):
    """Filter to only allow INFO and DEBUG messages to stdout."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Filter log records to only allow INFO and DEBUG levels."""
        return record.levelno <= logging.INFO


class StderrFilter(logging.Filter):
    """Filter to only allow WARNING and above messages to stderr."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Filter log records to only allow WARNING and above levels."""
        return record.levelno >= logging.WARNING


def configure_logging(
    level: Optional[str] = None,
    format_string: Optional[str] = None,
    logging_type: Optional[Literal["local", "gcp"]] = None,
) -> None:
    """Configure logging with optional GCP structured logging support.

    This function should be called once at application startup, before any
    logging calls are made. It configures the root logger, so all loggers
    created with logging.getLogger() will inherit this configuration.

    Args:
        level: The logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
            If None, reads from Settings (LOGGING_LEVEL env var, default: INFO).
        format_string: Custom format string for standard logging.
            Ignored if logging_type='gcp'. If None, reads from Settings.
        logging_type: 'local' for human-readable stdout/stderr logs,
            'gcp' for GCP Cloud Logging structured JSON format.
            If None, reads from Settings (LOGGING_TYPE env var, default: 'local').

    Example:
        # Local development (human-readable logs)
        configure_logging(level="DEBUG", logging_type="local")

        # GCP deployment (structured JSON logs)
        configure_logging(level="INFO", logging_type="gcp")

        # Use Settings/environment variables (recommended for deployment)
        configure_logging()  # Reads LOGGING_LEVEL and LOGGING_TYPE from Settings
    """
    # Read from Settings if not provided
    settings = get_settings()

    if level is None:
        level = settings.logging_level.upper()
    else:
        level = level.upper()

    if logging_type is None:
        logging_type = settings.logging_type.lower()  # type: ignore[assignment]

    if format_string is None:
        format_string = settings.logging_format

    use_gcp_logging = logging_type == "gcp"

    # Remove any existing handlers on the root logger
    root_logger = logging.getLogger()
    root_logger.handlers = []

    if use_gcp_logging:
        # GCP mode: JSON to stdout, GCP parses the 'severity' field
        gcp_formatter: logging.Formatter = GCPJsonFormatter()
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setLevel(logging.DEBUG)
        stdout_handler.setFormatter(gcp_formatter)
        root_logger.setLevel(level)
        root_logger.addHandler(stdout_handler)
    else:
        # Standard mode: separate stdout/stderr by level
        # This follows Unix conventions where:
        # - stdout: normal output (DEBUG, INFO)
        # - stderr: errors and warnings (WARNING, ERROR, CRITICAL)
        std_formatter: logging.Formatter = logging.Formatter(format_string)

        # Create stdout handler for INFO and DEBUG
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setLevel(logging.DEBUG)
        stdout_handler.setFormatter(std_formatter)
        stdout_handler.addFilter(StdoutFilter())

        # Create stderr handler for WARNING, ERROR, CRITICAL
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setLevel(logging.WARNING)
        stderr_handler.setFormatter(std_formatter)
        stderr_handler.addFilter(StderrFilter())

        # Configure root logger
        root_logger.setLevel(level)
        root_logger.addHandler(stdout_handler)
        root_logger.addHandler(stderr_handler)
