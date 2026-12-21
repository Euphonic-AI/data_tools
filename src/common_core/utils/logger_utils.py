"""Utility functions for logging.

This module provides the get_logger function for creating logger instances.

Usage:
    from common_core.utils.logger_utils import get_logger

    logger = get_logger("my_module")
    logger.info("Hello world")
"""

import logging


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance.

    Args:
        name: The name for the logger, typically __name__ or a descriptive string.

    Returns:
        A configured logger instance.

    Example:
        logger = get_logger("my_module")
        logger.info("Starting up")
    """
    logger = logging.getLogger(name)
    return logger
