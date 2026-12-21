"""Utility functions for testing."""

from datetime import datetime, timedelta
from typing import Optional

from common_core.utils.datetime_utils import get_now  # noqa: F401


def check_datetime_near_now(
    dt: Optional[datetime], delta: timedelta = timedelta(minutes=1)
):
    """Check that a datetime is within a certain delta of the current time."""
    assert dt is not None
    assert isinstance(dt, datetime)
    assert abs(get_now() - dt) < delta
