"""Datetime utility functions."""

from datetime import datetime, timezone


def get_now() -> datetime:
    """Get the current time in UTC."""
    return datetime.now(timezone.utc)


def get_now_iso() -> str:
    """Get the current time in UTC as an ISO 8601 string."""
    return get_now().isoformat()
