"""Utility functions and classes for the realtime engine."""

from enum import Enum


class ExecutionMode(Enum):
    """Execution mode for the realtime engine."""

    LOCAL = "local"
    DISTRIBUTED_ARGO = "distributed_argo"
