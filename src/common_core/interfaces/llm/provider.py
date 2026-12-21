"""Abstract interface for LLM providers."""

from typing import Protocol
from logging import Logger

from common_core.interfaces.llm.types import LLMConfig, LLMResponse, TokenCountResult


class LLMProvider(Protocol):
    """Abstract interface for LLM providers.

    Follows ObjectStoreInterface pattern. Business logic depends on this
    protocol, not on vendor SDKs.
    """

    async def generate_async(
        self,
        model: str,
        prompt: str,
        config: LLMConfig,
        logger: Logger,
    ) -> LLMResponse:
        """Generate content asynchronously.

        Args:
            model: The model identifier (e.g., "gemini-2.5-flash")
            prompt: The input prompt
            config: Generation configuration
            logger: Logger instance for debugging

        Returns:
            LLMResponse with unified status handling
        """
        ...

    async def count_tokens_async(
        self,
        model: str,
        prompt: str,
    ) -> TokenCountResult:
        """Count tokens in a prompt.

        Args:
            model: The model identifier
            prompt: The input to count tokens for

        Returns:
            TokenCountResult with total_tokens
        """
        ...

    def is_retryable_exception(self, exc: BaseException) -> bool:
        """Return True if the exception represents a transient failure.

        This is a predicate (rather than a type tuple) so providers can
        inspect HTTP status codes on broad exception classes — e.g. only
        retrying ``google.genai.errors.ClientError`` when the underlying
        HTTP code is 429 (Resource Exhausted), and only retrying
        ``ServerError`` for the transient 5xx codes (500/502/503/504).
        Returning the type tuple was insufficient because the new
        ``google-genai`` SDK collapses many distinct HTTP failures into a
        small handful of broad exception classes.
        """
        ...
