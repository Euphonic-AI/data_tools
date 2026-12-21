"""Helper utilities for database query caching using diskcache."""

import diskcache
from pathlib import Path
from typing import Union, Optional
from common_core.global_config.settings import Settings, get_settings
from common_core.utils.logger_utils import get_logger


class CacheError(Exception):
    """Custom exception for cache-related errors."""

    pass


def get_db_cache(
    settings: Settings,
) -> Union[diskcache.Cache, diskcache.FanoutCache]:
    """Get or create the database cache instance.

    Returns:
        Cache instance if caching is enabled. Raises CacheError exception otherwise
        Uses FanoutCache if configured for better concurrent write performance.
    """
    if not settings.db_cache_enabled:
        raise CacheError("Database caching is disabled in settings.")

    # Create cache directory if it doesn't exist
    cache_dir = Path(settings.db_cache_directory)
    cache_dir.mkdir(parents=True, exist_ok=True)

    extra_args = {}
    # Set size limit (0 means unlimited, which diskcache interprets as None)
    if settings.db_cache_size_limit > 0:
        extra_args["size_limit"] = settings.db_cache_size_limit

    # Use FanoutCache for better concurrent write performance if configured
    if settings.db_cache_use_fanout:
        # FanoutCache doesn't accept None for size_limit, so we need to handle it separately
        return diskcache.FanoutCache(
            directory=str(cache_dir),
            shards=settings.db_cache_fanout_shards,
            timeout=60,  # SQLite lock timeout in seconds
            **extra_args,
        )

    # Use standard Cache for normal usage
    return diskcache.Cache(
        directory=str(cache_dir),
        timeout=60,  # SQLite lock timeout in seconds
        **extra_args,
    )


def should_cache_connection(connection_name: str, settings: Settings) -> bool:
    """Check if a database connection should be cached based on include/exclude lists.

    Args:
        connection_name: Name of the database connection to check.

    Returns:
        True if the connection should be cached, False otherwise.

    Rules:
        1. If connection is in exclude list -> Don't cache
        2. If include list is empty -> Cache all (except excluded)
        3. If include list is not empty -> Only cache if in include list
    """
    # Check exclude list first (takes precedence)
    if connection_name in settings.db_cache_exclude_connections:
        return False

    # Empty include list means include all (except those excluded)
    if not settings.db_cache_include_connections:
        return True

    # Connection must be explicitly included
    return connection_name in settings.db_cache_include_connections


def check_cache_capacity(
    cache: Union[diskcache.Cache, diskcache.FanoutCache],
    settings: Settings,
    logger=get_logger("db_cache_utils"),
) -> dict:
    """Check the cache capacity and log warnings if near or at the limit.

    Args:
        cache: The cache instance to check
        settings: Settings instance
        logger: Logger instance (defaults to db_cache_utils logger)

    Returns:
        dict with cache statistics including:
            - volume: Current cache size in bytes
            - size_limit: Configured size limit (0 means unlimited)
            - usage_percent: Percentage of limit used (None if unlimited)
            - is_near_limit: True if usage is above 90%
            - is_at_limit: True if usage is at or above 100%
    """
    # Get current cache volume
    volume = cache.volume()
    size_limit = settings.db_cache_size_limit

    stats = {
        "volume": volume,
        "size_limit": size_limit,
        "usage_percent": None,
        "is_near_limit": False,
        "is_at_limit": False,
    }

    # If size limit is set (not unlimited)
    if size_limit > 0:
        usage_percent = (volume / size_limit) * 100
        stats["usage_percent"] = usage_percent

        # Log warnings based on usage
        if usage_percent >= 100:
            stats["is_at_limit"] = True
            logger.warning(
                f"Database cache has reached its size limit! "
                f"Volume: {volume:,} bytes, Limit: {size_limit:,} bytes ({usage_percent:.1f}% usage). "
                f"Old cache entries will be evicted to make room for new ones."
            )
        elif usage_percent >= 90:
            stats["is_near_limit"] = True
            logger.warning(
                f"Database cache is approaching its size limit. "
                f"Volume: {volume:,} bytes, Limit: {size_limit:,} bytes ({usage_percent:.1f}% usage)"
            )
        elif usage_percent >= 75:
            logger.info(
                f"Database cache usage: {volume:,} bytes of {size_limit:,} bytes ({usage_percent:.1f}%)"
            )
    else:
        logger.debug(f"Database cache volume: {volume:,} bytes (no size limit set)")

    return stats
