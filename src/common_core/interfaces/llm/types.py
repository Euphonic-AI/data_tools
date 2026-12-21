"""Immutable data structures for LLM provider interface."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LLMConfig:
    """Generation configuration - immutable."""

    temperature: float = 0.0
    response_mime_type: str = "application/json"
    response_schema: Optional[dict] = None
    max_output_tokens: Optional[int] = None


@dataclass(frozen=True)
class LLMResponse:
    """Unified LLM response - immutable."""

    text: Optional[str]
    status: str  # "success", "error", "error_safety_blocked", etc.
    finish_reason: Optional[str] = None

    @property
    def is_success(self) -> bool:
        """Check if response was successful."""
        return self.status == "success"


@dataclass(frozen=True)
class TokenCountResult:
    """Token count result - immutable."""

    total_tokens: int
