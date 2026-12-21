"""Package version lookup."""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version


@lru_cache(maxsize=1)
def package_version() -> str:
    """Return the installed ``common_core`` version, or ``"unknown"`` if not installed."""
    try:
        return version("common_core")
    except PackageNotFoundError:
        return "unknown"
