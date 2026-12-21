"""LLM prediction tools for generating predictions using Google Gemini models."""

# standard libraries
from dataclasses import dataclass
from enum import Enum
import json
from typing import Optional, Union, Tuple
from logging import Logger
import asyncio

# third-party libraries
import pandas as pd
from math import ceil
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
    RetryCallState,
    RetryError,
)
from aiolimiter import AsyncLimiter

# local libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)

from common_core.tools.tool_decorator import define_tool
from common_core.tools.tool_utilities import (
    check_column_name,
    secret_fetcher,
    get_logger,
)
from common_core.tools.validation_types import (
    OutputValidationResult,
    ValidationMode,
    ValidationConfig,
)

from common_core.global_config.settings import get_settings_value
from common_core.interfaces.llm.types import LLMConfig, LLMResponse
from common_core.interfaces.llm.provider import LLMProvider
from common_core.interfaces.llm.gemini import GeminiProvider

# ============ IMMUTABLE DATA STRUCTURES (State Only) ============


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for retry behavior - immutable."""

    attempts: int = 3
    wait_min_sec: float = 2.0
    wait_max_sec: float = 10.0


@dataclass(frozen=True)
class ConsensusConfig:
    """Configuration for consensus mode - immutable."""

    num_runs: int = 1
    temperature_values: tuple[float, ...] = ()
    selection_model_name: Optional[str] = None
    prompt_template: Optional[str] = None


@dataclass(frozen=True)
class ProcessingContext:
    """Immutable context containing all dependencies for processing."""

    provider: LLMProvider
    model_name: str
    consensus_model_name: Optional[str]
    consensus_config: ConsensusConfig
    retry_config: RetryConfig
    json_schema_value: Optional[str]
    token_limit: int
    logger: Logger
    rate_limiter: Optional[AsyncLimiter] = None
    ignore_errors: bool = False
    validation_config: Optional["ValidationConfig"] = None
    max_output_tokens: int = 65535


@dataclass(frozen=True)
class ConsensusResult:
    """Result from consensus selection - immutable."""

    selected_answer: Optional[str]
    confidence_score: Optional[float]
    rationale: Optional[str]
    status: str

    @staticmethod
    def success(answer: str, confidence: float, rationale: str) -> "ConsensusResult":
        """Create a successful consensus result."""
        return ConsensusResult(answer, confidence, rationale, "success")

    @staticmethod
    def failure() -> "ConsensusResult":
        """Create a failed consensus result."""
        return ConsensusResult(None, None, None, "error")


@dataclass(frozen=True)
class RowProcessingResult:
    """Result from processing a single row - immutable."""

    index: int
    response: Optional[str]
    status: str

    @staticmethod
    def success(index: int, response: str) -> "RowProcessingResult":
        """Create a successful row result."""
        return RowProcessingResult(index, response, "success")

    @staticmethod
    def error(
        index: int, response: Optional[str], status: str
    ) -> "RowProcessingResult":
        """Create an error row result."""
        return RowProcessingResult(index, response, status)


# ============ EXCEPTIONS ============


class TokenLimitError(Exception):
    """Custom exception for when tokens in prompt exceed limit."""

    pass


class LLMResponseError(Exception):
    """Raised when LLM response validation fails and ignore_errors=False."""

    pass


# ============ PURE FUNCTIONS (No Side Effects) ============


def generate_temperature_values(
    num_runs: int, provided_values: list[float]
) -> tuple[float, ...]:
    """Generate temperature values for consensus runs - pure function.

    Args:
        num_runs: Number of consensus runs
        provided_values: User-provided temperature values (may be empty)

    Returns:
        Tuple of temperature values to use

    Raises:
        ValueError: If num_runs < 1 or provided values length doesn't match num_runs
    """
    if num_runs < 1:
        raise ValueError(f"num_runs must be at least 1, got {num_runs}")

    if provided_values:
        if len(provided_values) != num_runs:
            raise ValueError(
                f"Temperature values length ({len(provided_values)}) "
                f"doesn't match num_runs ({num_runs})"
            )
        return tuple(provided_values)

    if num_runs == 1:
        return (0.0,)

    # Evenly distribute temperatures from 0.0 to 1.0
    return tuple(i / (num_runs - 1) for i in range(num_runs))


def filter_successful_responses(
    responses: list[Optional[str]], statuses: list[str], success_status: str = "success"
) -> list[str]:
    """Filter to only successful non-None responses - pure function.

    Args:
        responses: List of responses (may contain None)
        statuses: List of status strings
        success_status: The status value indicating success

    Returns:
        List of successful non-None responses
    """
    return [
        resp
        for resp, stat in zip(responses, statuses)
        if stat == success_status and resp is not None
    ]


def select_best_response(
    consensus_result: ConsensusResult, fallback_responses: list[str]
) -> Optional[str]:
    """Select the best response from consensus or fallback - pure function.

    Args:
        consensus_result: Result from consensus selection
        fallback_responses: Fallback responses to use if consensus failed

    Returns:
        The selected response, or None if no valid response available
    """
    if consensus_result.status == "success" and consensus_result.selected_answer:
        return consensus_result.selected_answer

    if fallback_responses:
        return fallback_responses[0]

    return None


def _build_augmented_prompt(
    original_prompt: str,
    validation_errors: list[dict[str, str]],
) -> str:
    """Build prompt with validation error context for retry - pure function.

    Args:
        original_prompt: The original prompt to augment
        validation_errors: List of validation errors with messages and corrective actions

    Returns:
        Augmented prompt with validation error context
    """
    if not validation_errors:
        return original_prompt

    error_context = "\n".join(
        f"- {e['message']}: {e.get('corrective_action', '')}" for e in validation_errors
    )
    return (
        f"{original_prompt}\n\n"
        f"VALIDATION ERRORS FROM PREVIOUS ATTEMPT:\n{error_context}\n\n"
        f"Please fix these issues in your response."
    )


# ============ ASYNC FUNCTIONS (Side Effects) ============


def _log_retry_attempt(context: ProcessingContext):
    """Build a tenacity before_sleep callback that logs the failing exception."""

    def _callback(retry_state: RetryCallState) -> None:
        outcome = retry_state.outcome
        if outcome is None or not outcome.failed:
            return
        exc = outcome.exception()
        context.logger.warning(
            "LLM call attempt %d failed, retrying: "
            "type=%s code=%s status=%s message=%s",
            retry_state.attempt_number,
            type(exc).__name__,
            getattr(exc, "code", None),
            getattr(exc, "status", None),
            getattr(exc, "message", str(exc)),
        )

    return _callback


def _create_retry_decorator(context: ProcessingContext):
    """Create a retry decorator configured from ProcessingContext.

    This factory function eliminates duplication of retry configuration
    across multiple async functions. Delegates the retry decision to the
    provider via ``is_retryable_exception`` so the provider can apply
    HTTP-status-code-aware allow-listing rather than a coarse type tuple.
    """
    return retry(
        stop=stop_after_attempt(context.retry_config.attempts),
        wait=wait_exponential(
            multiplier=1,
            min=context.retry_config.wait_min_sec,
            max=context.retry_config.wait_max_sec,
        ),
        retry=retry_if_exception(context.provider.is_retryable_exception),
        before_sleep=_log_retry_attempt(context),
    )


async def _make_llm_call(
    context: ProcessingContext,
    model_name: str,
    prompt: str,
    config: LLMConfig,
) -> LLMResponse:
    """Make an LLM API call with rate limiting and retry logic.

    Args:
        context: ProcessingContext containing retry config, rate limiter, and provider
        model_name: The model name to use
        prompt: The prompt to send
        config: Generation configuration

    Returns:
        LLMResponse with text and status (validation done by provider).
    """

    @_create_retry_decorator(context)
    async def _call_with_retry() -> LLMResponse:
        if context.rate_limiter:
            async with context.rate_limiter:
                return await context.provider.generate_async(
                    model=model_name,
                    prompt=prompt,
                    config=config,
                    logger=context.logger,
                )
        return await context.provider.generate_async(
            model=model_name,
            prompt=prompt,
            config=config,
            logger=context.logger,
        )

    return await _call_with_retry()


async def _select_consensus_async(
    context: ProcessingContext,
    original_prompt: str,
    candidate_responses: list[str],
    temperature: float = 0.0,
) -> ConsensusResult:
    """Select the best response from multiple candidates using LLM-based consensus.

    Args:
        context: ProcessingContext containing consensus_model, config, logger, rate limiter
        original_prompt: The original prompt that generated the candidates
        candidate_responses: List of candidate responses to evaluate
        temperature: Temperature for consensus selection (default 0.0 for deterministic)

    Returns:
        ConsensusResult with selected answer, confidence, rationale, and status.
    """
    # Get prompt template from context or use default
    prompt_template = context.consensus_config.prompt_template
    if prompt_template is None:
        prompt_template = (
            "You are a consensus evaluator. Given an original prompt and "
            "multiple candidate responses, select the best response or "
            "synthesize a better answer.\n\n"
            "Original Prompt:\n{original_prompt}\n\n"
            "Candidate Responses:\n{candidate_responses}\n\n"
            "Task: Analyze all candidate responses and either:\n"
            "1. Select the single best response, OR\n"
            "2. Synthesize a better response combining insights from multiple "
            "candidates\n\n"
            "Provide your answer in the following format:\n"
            "- selected_answer: Your chosen or synthesized response\n"
            "- confidence_score: A number between 0 and 1 indicating your "
            "confidence\n"
            "- rationale: Brief explanation of why you selected this answer"
        )

    # Format candidate responses
    formatted_candidates = "\n\n".join(
        [f"Response {i + 1}:\n{resp}" for i, resp in enumerate(candidate_responses)]
    )

    # Construct the consensus prompt
    consensus_prompt = prompt_template.format(
        original_prompt=original_prompt, candidate_responses=formatted_candidates
    )

    # Determine selected_answer schema based on provided json_schema
    # If a schema is provided, use it for selected_answer, else default to string
    if context.json_schema_value:
        try:
            schema_obj = json.loads(context.json_schema_value)
            selected_answer_schema = schema_obj
        except json.JSONDecodeError:
            context.logger.warning(
                "Invalid JSON schema provided, defaulting to string type"
            )
            selected_answer_schema = {"type": "string"}
    else:
        selected_answer_schema = {"type": "string"}

    # Define response schema
    response_schema = {
        "type": "object",
        "properties": {
            "selected_answer": selected_answer_schema,
            "confidence_score": {"type": "number"},
            "rationale": {"type": "string"},
        },
        "required": ["selected_answer", "confidence_score", "rationale"],
    }

    llm_config = LLMConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=response_schema,
        max_output_tokens=context.max_output_tokens,
    )

    try:
        if context.consensus_model_name is None:
            raise ValueError(
                "consensus_model_name must be set when consensus_num_runs > 1"
            )
        response = await _make_llm_call(
            context=context,
            model_name=context.consensus_model_name,
            prompt=consensus_prompt,
            config=llm_config,
        )
        # Response is already validated by provider
        if not response.is_success:
            context.logger.error(
                f"Consensus LLM call failed with status: {response.status}"
            )
            return ConsensusResult.failure()

        # Parse the JSON response (text is guaranteed non-None after success check)
        assert response.text is not None
        result = json.loads(response.text)
        # Validate required fields before creating success result
        if not all(
            [
                result.get("selected_answer") is not None,
                result.get("confidence_score") is not None,
                result.get("rationale") is not None,
            ]
        ):
            context.logger.error(
                f"Consensus response missing required fields: {result}"
            )
            return ConsensusResult.failure()

        # Extract selected_answer and convert to JSON string if it's structured
        selected_answer = result.get("selected_answer")
        if isinstance(selected_answer, dict) or isinstance(selected_answer, list):
            # Structured data - convert to JSON string for consistent handling
            selected_answer = json.dumps(selected_answer)

        return ConsensusResult.success(
            answer=selected_answer,
            confidence=result.get("confidence_score"),
            rationale=result.get("rationale"),
        )
    except Exception as e:
        context.logger.error(f"Failed to get consensus after retries: {e}")
        return ConsensusResult.failure()


async def _process_row_async(
    context: ProcessingContext,
    prompt: str,
    temperature: float,
) -> Tuple[Optional[str], str]:
    """Asynchronously process a single prompt with retry logic for transient errors.

    Args:
        context: ProcessingContext containing model, config, logger, and rate limiter
        prompt: The prompt to send to the LLM
        temperature: Temperature setting for this specific call

    Returns:
        Tuple of (response_text, status)
    """
    # if prompt is empty, return empty string and success status
    if not prompt:
        return "", LLM_CALL_STATUS.SUCCESS.value

    # Parse json schema
    try:
        response_schema = (
            json.loads(context.json_schema_value)
            if context.json_schema_value
            else {"type": "string"}
        )
    except json.JSONDecodeError:
        response_schema = {"type": "string"}

    try:
        token_result = await context.provider.count_tokens_async(
            model=context.model_name,
            prompt=prompt,
        )
        token_count = token_result.total_tokens
    except Exception as e:
        context.logger.debug(f"Exception while getting token count: {e}")
        token_count = int(ceil(len(prompt) / 4.0))

    if context.token_limit >= 0 and token_count > context.token_limit:
        context.logger.debug(
            f"Token count {token_count} exceeds limit {context.token_limit}"
        )
        return (
            None,  # Return None for response when token limit exceeded
            LLM_CALL_STATUS.ERROR_TOKEN_LIMIT_EXCEEDED.value,
        )

    llm_config = LLMConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=response_schema,
        max_output_tokens=context.max_output_tokens,
    )

    try:
        response = await _make_llm_call(
            context=context,
            model_name=context.model_name,
            prompt=prompt,
            config=llm_config,
        )
        # Response is already validated by provider
        if not response.is_success and not context.ignore_errors:
            raise LLMResponseError(f"LLM call failed with status: {response.status}")
        if response.text is None and response.is_success:
            context.logger.warning(
                "LLM returned success status but response text is None"
            )
        return response.text, response.status
    except LLMResponseError:
        # Re-raise LLMResponseError to propagate validation failures
        raise
    except Exception as e:
        # Tenacity wraps the final exception in RetryError when all attempts
        # are exhausted. Unwrap so we log the real provider error details.
        underlying: BaseException = e
        if isinstance(e, RetryError) and e.last_attempt is not None:
            try:
                unwrapped = e.last_attempt.exception()
                if unwrapped is not None:
                    underlying = unwrapped
            except Exception:
                pass
        context.logger.error(
            "Failed to get response after retries: "
            "type=%s code=%s status=%s message=%s",
            type(underlying).__name__,
            getattr(underlying, "code", None),
            getattr(underlying, "status", None),
            getattr(underlying, "message", str(underlying)),
            exc_info=True,
        )
        if context.ignore_errors:
            return None, LLM_CALL_STATUS.ERROR.value
        raise LLMResponseError(f"LLM call failed: {underlying}") from e


async def _process_with_validation(
    context: ProcessingContext,
    prompt: str,
    temperature: float,
    log_prefix: str = "Validation",
) -> Tuple[Optional[str], str]:
    """Process a prompt with validation and retry on validation failure.

    This is the single source of truth for validation retry logic (DRY principle).

    Args:
        context: ProcessingContext containing model, config, logger, and validation config
        prompt: The prompt to send to the LLM
        temperature: Temperature setting for this specific call
        log_prefix: Prefix for log messages (e.g., "Validation" or "Candidate validation")

    Returns:
        Tuple of (response_text, status)
    """
    validation_config = context.validation_config
    if validation_config is None or validation_config.validator is None:
        return await _process_row_async(context, prompt, temperature)

    current_prompt = prompt
    max_retries = validation_config.max_retries

    for attempt in range(max_retries + 1):
        response_text, status = await _process_row_async(
            context, current_prompt, temperature
        )

        # If LLM call failed, return the error
        if status != LLM_CALL_STATUS.SUCCESS.value:
            return response_text, status

        # Validate the response
        validation_result = validation_config.validator(response_text or "")

        if validation_result.valid:
            if validation_result.warnings:
                context.logger.warning(
                    f"{log_prefix} warnings: {validation_result.warnings}"
                )
            return response_text, status

        # Validation failed - retry if attempts remain
        if attempt < max_retries:
            context.logger.debug(
                f"{log_prefix} failed (attempt {attempt + 1}/{max_retries + 1}): "
                f"{validation_result.errors}"
            )
            current_prompt = _build_augmented_prompt(prompt, validation_result.errors)
            continue

        # Max retries exhausted
        context.logger.warning(
            f"{log_prefix} failed after {max_retries + 1} attempts: "
            f"{validation_result.errors}"
        )
        return None, LLM_CALL_STATUS.ERROR_VALIDATION_FAILED.value

    # Should not reach here, but return error just in case
    return None, LLM_CALL_STATUS.ERROR_VALIDATION_FAILED.value


async def _run_consensus_round(
    context: ProcessingContext,
    index: int,
    prompt: str,
    validate_candidates: bool,
) -> Tuple[Optional[str], str, list[str]]:
    """Run a single round of consensus processing.

    Args:
        context: ProcessingContext with all dependencies
        index: Row index for logging
        prompt: The prompt to process
        validate_candidates: Whether to validate each candidate response

    Returns:
        Tuple of (best_response, status, successful_responses)
    """
    # Generate temperature values (pure function)
    temperature_values = generate_temperature_values(
        context.consensus_config.num_runs,
        list(context.consensus_config.temperature_values),
    )

    # Run all LLM calls in parallel (functional + async)
    # Use validation wrapper if validating candidates, otherwise use direct call
    results = await asyncio.gather(
        *[
            (
                _process_with_validation(
                    context=context,
                    prompt=prompt,
                    temperature=temp,
                    log_prefix="Candidate validation",
                )
                if validate_candidates
                else _process_row_async(
                    context=context,
                    prompt=prompt,
                    temperature=temp,
                )
            )
            for temp in temperature_values
        ],
        return_exceptions=True,
    )

    # Convert exceptions in results to error tuples
    normalized_results: list[Tuple[Optional[str], str]] = []
    for res in results:
        if isinstance(res, Exception):
            context.logger.error(f"Consensus run exception: {res}")
            normalized_results.append((None, LLM_CALL_STATUS.ERROR.value))
        elif isinstance(res, tuple):
            normalized_results.append(res)

    # Unzip results into separate lists
    candidate_responses, candidate_statuses = (
        zip(*normalized_results) if normalized_results else ([], [])
    )

    # Filter successful responses (pure function)
    successful_responses = filter_successful_responses(
        list(candidate_responses),
        list(candidate_statuses),
        LLM_CALL_STATUS.SUCCESS.value,
    )

    # Handle no successful responses
    if not successful_responses:
        context.logger.warning(
            f"Row {index}: All {context.consensus_config.num_runs} consensus runs failed"
        )
        if candidate_responses:
            return candidate_responses[0], candidate_statuses[0], []
        return None, LLM_CALL_STATUS.ERROR.value, []

    # Handle single successful response
    if len(successful_responses) == 1:
        context.logger.debug(
            f"Row {index}: Only 1 successful response, skipping consensus"
        )
        return (
            successful_responses[0],
            LLM_CALL_STATUS.SUCCESS.value,
            successful_responses,
        )

    # Perform consensus selection (async effect)
    context.logger.debug(
        f"Row {index}: Selecting consensus from {len(successful_responses)} responses"
    )
    consensus_result = await _select_consensus_async(
        context=context,
        original_prompt=prompt,
        candidate_responses=successful_responses,
        temperature=0.0,  # Deterministic selection
    )

    # Log consensus metadata (side effect at boundary)
    if consensus_result.status == "success":
        confidence_str = (
            f"{consensus_result.confidence_score:.2f}"
            if consensus_result.confidence_score is not None
            else "N/A"
        )
        context.logger.debug(
            f"Row {index} consensus: confidence={confidence_str}, "
            f"rationale={consensus_result.rationale}"
        )

    # Select best response (pure function)
    best_response = select_best_response(consensus_result, successful_responses)

    if best_response is None:
        context.logger.error(f"Row {index}: Failed to select any response")
        return None, LLM_CALL_STATUS.ERROR.value, successful_responses

    return best_response, LLM_CALL_STATUS.SUCCESS.value, successful_responses


async def process_row_with_consensus(
    context: ProcessingContext,
    index: int,
    prompt: str,
) -> RowProcessingResult:
    """Process a row with consensus - runs LLM multiple times and selects best response.

    This function implements Uncle Bob's functional principles:
    - Pure functions for business logic (generate_temperature_values, filter_successful_responses, select_best_response)
    - Parallel execution using asyncio.gather (no imperative loops with mutation)
    - Immutable data structures (ProcessingContext, ConsensusResult, RowProcessingResult)
    - Explicit dependencies (all inputs in function signature)

    Validation modes:
    - FINAL_ONLY: Validate only the final consensus selection
    - CANDIDATES_ONLY: Validate each candidate before consensus selection
    - BOTH: Validate candidates AND final selection

    Args:
        context: Immutable processing context with all dependencies (including logger)
        index: Row index
        prompt: The prompt to process

    Returns:
        RowProcessingResult with the consensus answer
    """
    validation_config = context.validation_config
    validate_candidates = False
    validate_final = False

    if validation_config is not None and validation_config.validator is not None:
        validate_candidates = validation_config.mode in (
            ValidationMode.CANDIDATES_ONLY,
            ValidationMode.BOTH,
        )
        validate_final = validation_config.mode in (
            ValidationMode.FINAL_ONLY,
            ValidationMode.BOTH,
        )

    max_retries = validation_config.max_retries if validation_config else 0
    current_prompt = prompt

    # range(max_retries + 1) ensures we always run at least once:
    # max_retries=0 -> range(1) -> one attempt (no retries)
    # max_retries=3 -> range(4) -> one initial attempt + 3 retries
    for attempt in range(max_retries + 1):
        best_response, status, successful_responses = await _run_consensus_round(
            context=context,
            index=index,
            prompt=current_prompt,
            validate_candidates=validate_candidates,
        )

        # If consensus round failed, return the error
        if status != LLM_CALL_STATUS.SUCCESS.value:
            return RowProcessingResult.error(index, best_response, status)

        # best_response should not be None if status is SUCCESS
        if best_response is None:
            return RowProcessingResult.error(index, None, LLM_CALL_STATUS.ERROR.value)

        # If no final validation needed, return success
        if not validate_final or validation_config is None:
            return RowProcessingResult.success(index, best_response)

        # validate_final is True only when validation_config.validator is not None (see line 721)
        validator = validation_config.validator
        assert validator is not None  # Type narrowing for mypy
        validation_result = validator(best_response)

        if validation_result.valid:
            if validation_result.warnings:
                context.logger.warning(
                    f"Row {index}: Final validation warnings: {validation_result.warnings}"
                )
            return RowProcessingResult.success(index, best_response)

        # Final validation failed - retry if attempts remain
        if attempt < max_retries:
            context.logger.debug(
                f"Row {index}: Final validation failed "
                f"(attempt {attempt + 1}/{max_retries + 1}): "
                f"{validation_result.errors}"
            )
            current_prompt = _build_augmented_prompt(prompt, validation_result.errors)
            continue

        # Max retries exhausted
        context.logger.warning(
            f"Row {index}: Final validation failed after {max_retries + 1} attempts: "
            f"{validation_result.errors}"
        )
        return RowProcessingResult.error(
            index, None, LLM_CALL_STATUS.ERROR_VALIDATION_FAILED.value
        )

    # Should not reach here, but return error just in case
    return RowProcessingResult.error(
        index, None, LLM_CALL_STATUS.ERROR_VALIDATION_FAILED.value
    )


class LLM_CALL_STATUS(Enum):
    """End states for an LLM call made by calculate_llm_predictions."""

    PENDING = "pending"
    SUCCESS = "success"
    ERROR_TOKEN_LIMIT_EXCEEDED = "error_token_limit_exceeded"
    ERROR_OUTPUT_TRUNCATED = "error_output_truncated"
    ERROR_SAFETY_BLOCKED = "error_safety_blocked"
    ERROR_CONTENT_BLOCKED = "error_content_blocked"
    ERROR_VALIDATION_FAILED = "error_validation_failed"
    ERROR = "error"
    SKIPPED = "skipped"


@define_tool(
    required_input_sources=["input"],
    required_parameters=["llm_model_name", "dataframe_prompt_column_name"],
    optional_parameters=[
        "dataframe_response_column_name",
        "dataframe_schema_column_name",
        "dataframe_response_status_column_name",
        "llm_token_limit",
        "llm_call_limit",
        "llm_model_temperature",
        "max_concurrent_requests",
        "retry_attempts",
        "retry_wait_min_sec",
        "retry_wait_max_sec",
        "rate_limit_requests_per_minute",
        "consensus_num_runs",
        "consensus_temperature_values",
        "consensus_selection_model",
        "consensus_selection_prompt_template",
        "ignore_errors",
        "output_validator",
        "output_validation_max_retries",
        "output_validation_mode",
        "llm_max_output_tokens",
    ],
    category="calculate",
    display_name="LLM Predictions",
    parameter_types={
        "llm_model_name": "str",
        "dataframe_prompt_column_name": "str",
        "dataframe_response_column_name": "str",
        "dataframe_schema_column_name": "str",
        "dataframe_response_status_column_name": "str",
        "llm_token_limit": "int",
        "llm_call_limit": "int",
        "llm_model_temperature": "float",
        "max_concurrent_requests": "int",
        "retry_attempts": "int",
        "retry_wait_min_sec": "float",
        "retry_wait_max_sec": "float",
        "rate_limit_requests_per_minute": "int",
        "consensus_num_runs": "int",
        "consensus_temperature_values": "list",
        "consensus_selection_model": "str",
        "consensus_selection_prompt_template": "str",
        "ignore_errors": "bool",
        "output_validator": "str",
        "output_validation_max_retries": "int",
        "output_validation_mode": "str",
        "llm_max_output_tokens": "int",
    },
    parameter_enums={
        "llm_model_name": ["flash", "pro", "lite", "preview"],
        "output_validator": [
            "valid_workflow",
            "valid_score",
            "valid_stars",
            "valid_priority",
        ],
        "output_validation_mode": ["final_only", "candidates_only", "both"],
    },
)
async def calculate_llm_predictions(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_llm_predictions"),
) -> ServiceMessage:
    r"""
    Generate predictions for a DataFrame using the Google Gemini model.

    ## Function Description
    This function uses the Google Gemini model to generate predictions based on prompts in a DataFrame.
    It takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources` dictionary.
    The prompts are extracted from the column specified in the 'dataframe_prompt_column_name' key of the
    `config.parameters` dictionary.
    The model name is specified in the 'llm_model_name' key of the `config.parameters` dictionary.
    Predictions are stored in a new column named 'response' by default. You can customize the column name using the
    'dataframe_response_column_name' key in the `config.parameters` dictionary.

    ### Required Input Sources:
    - input: DataFrame containing prompts to generate predictions for.

    ### Required Parameters:
    - llm_model_name: The name of the Google Gemini model to use.
        - Currently supports "flash", "pro", "lite", and "preview".
        - Note: The model name is case-sensitive and must match the available models in the Google Gemini API.
    - dataframe_prompt_column_name: The name of the column in the input DataFrame containing the prompts.

    ### Optional Parameters:
    - dataframe_response_column_name: The name of the column to store the generated predictions. Defaults to 'response'.
    - dataframe_schema_column_name: The name of the column in the input DataFrame containing the expected json_schema for the prompts.
    - llm_model_temperature: The temperature to use for the model. Defaults to 0.0.
        Note: This parameter is ignored when consensus mode is enabled (consensus_num_runs > 1);
        use consensus_temperature_values instead.
    - dataframe_response_status_column_name: The name of the column to store the status. If omitted, no status column will be included.
    - llm_token_limit: For the LLM call made per row, if the number of tokens exceeds this limit, returns error status for this row.
    - llm_call_limit: Limits the number of rows that will be executed, from top down. Defaults to 1000.
    - llm_max_output_tokens: Maximum number of output tokens the LLM may generate per call. Defaults to
      the ``LLM_MAX_OUTPUT_TOKENS`` setting (65536). Overrides the provider default to prevent
      ``error_output_truncated`` on large structured responses. Set lower to cap output size.
    - max_concurrent_requests: Maximum number of concurrent API requests. Defaults to 10.
    - retry_attempts: Number of attempts for transient errors (e.g., rate limits). Defaults to 3.
    - retry_wait_min_sec: Minimum wait time in seconds between retries. Defaults to 2.0.
    - retry_wait_max_sec: Maximum wait time in seconds between retries. Defaults to 10.0.
    - rate_limit_requests_per_minute: Maximum requests per minute to enforce. Defaults to 3000. Will use 97.5% of this value, to be safe.
    - consensus_num_runs: Number of times to run each prompt for consensus. Defaults to 1 (no consensus). Set to 3+ to enable consensus mode.
        **Warning**: Enabling consensus mode multiplies API calls by consensus_num_runs (plus one additional call
        for consensus selection when there are 2+ successful responses per row). For example, with consensus_num_runs=3
        and 100 rows, this will result in approximately 400 API calls instead of 100.
    - consensus_temperature_values: List of temperature values to use for each run (e.g., [0.0, 0.3, 0.7]). If not provided, values are evenly distributed from 0.0 to 1.0.
    - consensus_selection_model: Model to use for consensus selection. Defaults to same model as llm_model_name.
    - consensus_selection_prompt_template: Custom template for consensus prompt. Must include {original_prompt} and {candidate_responses} placeholders.
    - ignore_errors: If True, return None with error status on LLM failures; if False (default), raise LLMResponseError.
        Use True for batch processing where you want to continue despite individual row failures.
        Use False when you want batch processing to fail if any row fails validation.
    - output_validator: Name of a registered output validator to apply to each LLM response. When set, the response
        is checked by the validator and, on failure, the prompt is re-sent with validation errors appended so the
        model can correct itself (up to `output_validation_max_retries` additional attempts). If the response still
        fails validation, the row's status becomes `error_validation_failed`. Supported values:
        `valid_workflow`, `valid_score`, `valid_stars`, `valid_priority`. The same validator is applied to every
        row in the call; per-row / per-prompt-template validators are not supported — split the dataframe upstream
        or chain multiple nodes if you need different validators.
    - output_validation_max_retries: Number of additional attempts when validation fails. Defaults to 3
        (so up to 4 attempts total). Only used when `output_validator` is set.
    - output_validation_mode: Which responses to validate when consensus mode is enabled. One of `final_only`
        (default — validate only the final selected answer), `candidates_only` (validate each candidate before
        consensus selection), or `both`. Ignored outside consensus mode (single-call path always validates the
        one response).

    ### Returns:
        ServiceMessage: A new message containing the DataFrame with the generated predictions in the 'output' key of
        the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### select-contact-info.output    |prompt|other_column|
    |---|---|
    |What is the meaning of life?|some_value|

    ### Node Configuration:
    ```json
        [
            {
              "name": "generate-predictions",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    \"parameters\": {\n        \"llm_model_name\": \"gemini-2.5-flash\",\n        \"dataframe_prompt_column_name\": \"prompt\"\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "calculate_llm_predictions"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "select-contact-info"
              ]
            }
          ]
    ```

    ### Results:
    #### output
    |prompt|other_column|response|
    |---|---|---|
    |What is the meaning of life?|some_value|The meaning of life is a question that has been pondered by ...|

    ## Consensus Mode Usage Example:
    ### Input Data:
    #### select-contact-info.output    |prompt|other_column|
    |---|---|
    |What is the capital of France?|some_value|

    ### Node Configuration with Consensus:
    ```json
        [
            {
              "name": "generate-predictions-consensus",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    \"parameters\": {\n        \"llm_model_name\": \"flash\",\n        \"dataframe_prompt_column_name\": \"prompt\",\n        \"consensus_num_runs\": 3,\n        \"consensus_temperature_values\": [0.0, 0.5, 1.0],\n        \"consensus_selection_model\": \"pro\"\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "calculate_llm_predictions"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "select-contact-info"
              ]
            }
          ]
    ```

    ### Results:
    #### output
    |prompt|other_column|response|
    |---|---|---|
    |What is the capital of France?|some_value|Paris|

    **Note**: In consensus mode, the tool runs the prompt 3 times with different temperatures (0.0, 0.5, 1.0),
    then uses the "pro" model to select the best answer. Confidence scores and rationale are logged to debug output.

    **Warning**: Consensus mode multiplies the number of API calls by `consensus_num_runs` (plus up to two
    additional calls per row: one for consensus selection and one to reformat the answer to the original schema
    if `dataframe_schema_column_name` is provided). This can significantly impact API rate limits and costs.
    For example, with `consensus_num_runs=3` and 100 rows with a schema, expect up to ~500 API calls instead
    of 100. The `llm_model_temperature` parameter is ignored when consensus mode is enabled; use
    `consensus_temperature_values` instead.
    """  # noqa: E501
    llm_model_name = config.parameters.get("llm_model_name")
    # Type assertion: tool decorator ensures this is required
    assert llm_model_name is not None, "llm_model_name is required"
    if llm_model_name not in (
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-pro",
        "gemma-3-27b-it",
        "gemini-2.5-pro-preview-03-25",
        "gemini-3-pro-preview",
        "gemini-3-flash-preview",
        "gemini-3.1-pro-preview",
        "flash",
        "pro",
        "lite",
        "preview",
    ):
        logger.warning(
            f"Value {llm_model_name} for parameter 'llm_model_name' is not supported; "
            "Proceeding with provided model name."
        )
    if llm_model_name == "flash":
        llm_model_name_full = get_settings_value("llm_model_flash")
    elif llm_model_name == "pro":
        llm_model_name_full = get_settings_value("llm_model_pro")
    elif llm_model_name == "lite":
        llm_model_name_full = get_settings_value("llm_model_lite")
    elif llm_model_name == "preview":
        llm_model_name_full = get_settings_value("llm_model_preview")
    else:
        # warning for non-standard model names
        logger.warning(f"Using non-standard model name: {llm_model_name}. ")
        llm_model_name_full = llm_model_name

    # Set defaults
    temp_df: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe
    temperature: float = config.parameters.get("llm_model_temperature", 0.0)
    max_concurrent_requests: int = config.parameters.get("max_concurrent_requests", 10)
    retry_attempts: int = config.parameters.get("retry_attempts", 3)
    retry_wait_min_sec: float = config.parameters.get("retry_wait_min_sec", 2.0)
    retry_wait_max_sec: float = config.parameters.get("retry_wait_max_sec", 10.0)
    rate_limit_rpm: int = config.parameters.get("rate_limit_requests_per_minute", 3000)
    llm_rate_limit_rpm_mul: float = get_settings_value("llm_rate_limit_rpm_mul")

    # Extract consensus parameters
    consensus_num_runs: int = config.parameters.get("consensus_num_runs", 1)
    consensus_temp_values_list: list[float] = config.parameters.get(
        "consensus_temperature_values", []
    )
    consensus_selection_model_name: Union[str, None] = config.parameters.get(
        "consensus_selection_model", None
    )
    consensus_prompt_template: Union[str, None] = config.parameters.get(
        "consensus_selection_prompt_template", None
    )

    # Use same model for consensus if not specified
    if consensus_num_runs > 1 and not consensus_selection_model_name:
        consensus_selection_model_name = llm_model_name

    # Generate temperature values using pure function (no side effects)
    try:
        consensus_temp_values = generate_temperature_values(
            consensus_num_runs, consensus_temp_values_list
        )
    except ValueError as e:
        logger.warning(str(e) + " Auto-generating temperature values.")
        consensus_temp_values = generate_temperature_values(consensus_num_runs, [])

    # Check for user defined column and assign column name
    output_column = check_column_name(
        temp_df, config.parameters.get("dataframe_response_column_name", "response")
    )
    json_schema_column = config.parameters.get("dataframe_schema_column_name", None)
    output_status_column = check_column_name(
        temp_df,
        config.parameters.get("dataframe_response_status_column_name", "status"),
    )

    # Account for empty dataframe
    temp_df[output_column] = None

    if len(temp_df) == 0:
        if "dataframe_response_status_column_name" in config.parameters:
            temp_df[output_status_column] = None
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=temp_df)},
        )

    # Create LLM provider (abstracts away SDK details).
    # Default: Vertex AI with regional round-robin. Opt out per-env by setting
    # LLM_USE_VERTEX=false, in which case we fall back to the API-key path
    # against the global generativelanguage.googleapis.com endpoint.
    provider: GeminiProvider
    if get_settings_value("llm_use_vertex"):
        vertex_project = get_settings_value("google_project")
        if not vertex_project:
            raise ValueError(
                "LLM_USE_VERTEX=true but GOOGLE_PROJECT is not set. "
                "Either set GOOGLE_PROJECT or opt out via LLM_USE_VERTEX=false."
            )
        vertex_regions = get_settings_value("llm_vertex_regions")
        if not vertex_regions:
            raise ValueError("LLM_USE_VERTEX=true but LLM_VERTEX_REGIONS is empty.")
        logger.info(
            f"Gemini provider: Vertex AI mode, project={vertex_project}, "
            f"regions={vertex_regions}"
        )
        provider = GeminiProvider(
            vertex_project=vertex_project,
            vertex_regions=vertex_regions,
        )
    else:
        # Fetch the secret in a worker thread so a blocking secret backend
        # cannot stall the caller's event loop.
        api_key = await asyncio.to_thread(
            secret_fetcher, get_settings_value("llm_api_key_name")
        )
        if not api_key:
            raise ValueError("LLM_API_KEY not found in secrets.")
        logger.info("Gemini provider: API-key mode (global endpoint)")
        provider = GeminiProvider(api_key=api_key)

    # Resolve consensus model name if needed
    consensus_model_name_full: Optional[str] = None
    if consensus_num_runs > 1:
        # Resolve consensus model name using same logic as main model
        if consensus_selection_model_name == "flash":
            consensus_model_name_full = get_settings_value("llm_model_flash")
        elif consensus_selection_model_name == "pro":
            consensus_model_name_full = get_settings_value("llm_model_pro")
        elif consensus_selection_model_name == "lite":
            consensus_model_name_full = get_settings_value("llm_model_lite")
        elif consensus_selection_model_name == "preview":
            consensus_model_name_full = get_settings_value("llm_model_preview")
        else:
            consensus_model_name_full = consensus_selection_model_name

        logger.info(
            f"Consensus mode enabled: {consensus_num_runs} runs with model "
            f"{consensus_model_name_full}"
        )

    # Prepare parameters
    llm_token_limit = config.parameters.get("llm_token_limit", -1)
    llm_call_limit = config.parameters.get("llm_call_limit", 1000)
    prompt_column = config.parameters["dataframe_prompt_column_name"]

    # Get json schema value (use first row's value if column exists)
    json_schema_value = (
        temp_df[json_schema_column].iloc[0]
        if json_schema_column
        and not temp_df.empty
        and json_schema_column in temp_df.columns
        else None
    )

    # Create rate limiter if requested (before ProcessingContext so it can be passed in)
    rate_limiter = None
    if rate_limit_rpm and rate_limit_rpm > 0:
        actual_limit = int(rate_limit_rpm * llm_rate_limit_rpm_mul)
        rate_limiter = AsyncLimiter(
            actual_limit, 60
        )  # max_rate, time_period in seconds
        logger.info(f"Rate limiting enabled: {actual_limit} requests per 60 seconds")

    # Create immutable configuration objects (Uncle Bob's functional pattern)
    retry_config = RetryConfig(
        attempts=retry_attempts,
        wait_min_sec=retry_wait_min_sec,
        wait_max_sec=retry_wait_max_sec,
    )

    consensus_config = ConsensusConfig(
        num_runs=consensus_num_runs,
        temperature_values=consensus_temp_values,
        selection_model_name=consensus_selection_model_name,
        prompt_template=consensus_prompt_template,
    )

    # Extract ignore_errors parameter (default False for backward compatibility)
    ignore_errors: bool = config.parameters.get("ignore_errors", False)

    # Extract validation parameters and build validation config
    validation_config: Optional[ValidationConfig] = None
    validator_name = config.parameters.get("output_validator")
    if validator_name:
        from common_core.tools.output_validators import (
            OutputValidatorType,
            get_validator,
        )

        try:
            validator_type = OutputValidatorType(validator_name)
            validator_fn = get_validator(validator_type)
            validation_max_retries = config.parameters.get(
                "output_validation_max_retries", 3
            )
            validation_mode_str = config.parameters.get(
                "output_validation_mode", "final_only"
            )
            validation_mode = ValidationMode(validation_mode_str)

            validation_config = ValidationConfig(
                validator=validator_fn,
                max_retries=validation_max_retries,
                mode=validation_mode,
            )
            logger.info(
                f"Output validation enabled: validator={validator_name}, "
                f"mode={validation_mode_str}, max_retries={validation_max_retries}"
            )
        except ValueError as e:
            logger.warning(
                f"Invalid validator configuration: {e}. Validation disabled."
            )

    llm_max_output_tokens = config.parameters.get(
        "llm_max_output_tokens",
        int(get_settings_value("llm_max_output_tokens")),
    )

    processing_context = ProcessingContext(
        provider=provider,
        model_name=llm_model_name_full,
        consensus_model_name=consensus_model_name_full,
        consensus_config=consensus_config,
        retry_config=retry_config,
        json_schema_value=json_schema_value,
        token_limit=llm_token_limit,
        logger=logger,
        rate_limiter=rate_limiter,
        ignore_errors=ignore_errors,
        validation_config=validation_config,
        max_output_tokens=llm_max_output_tokens,
    )

    # Initialize status column
    temp_df[output_status_column] = LLM_CALL_STATUS.PENDING.value

    # Handle rows beyond the limit
    if len(temp_df) > llm_call_limit:
        logger.warning(
            f"DataFrame has {len(temp_df)} rows but llm_call_limit is {llm_call_limit}. "
            f"Will only process first {llm_call_limit} rows."
        )
        temp_df.loc[llm_call_limit:, output_status_column] = (
            LLM_CALL_STATUS.SKIPPED.value
        )

    # Check if prompt column exists
    if prompt_column not in temp_df.columns:
        logger.error(f"Column '{prompt_column}' not found in DataFrame")
        temp_df[output_status_column] = LLM_CALL_STATUS.ERROR.value
        if "dataframe_response_status_column_name" not in config.parameters:
            temp_df.drop(columns=[output_status_column], inplace=True)
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=temp_df)},
        )

    # Prepare rows to process
    df_to_process = temp_df.head(llm_call_limit)

    # Create semaphore to limit concurrent requests
    semaphore = asyncio.Semaphore(max_concurrent_requests)

    async def _process_impl(index: int, prompt: str) -> RowProcessingResult:
        """Process a single row - delegates to consensus or single-call handler.

        This function is now much simpler thanks to functional refactoring:
        - No mutation (no appending to lists)
        - Explicit dependencies (ProcessingContext)
        - Composition of pure functions

        Rate limiting is applied at the individual API call level within each
        function (_process_row_async, _select_consensus_async) to ensure all
        LLM calls are properly rate limited, including consensus runs.
        """
        processing_context.logger.debug(
            f"Processing calculate_llm_predictions row {index} for model {llm_model_name}..."
        )

        # Check if consensus mode is enabled
        if consensus_num_runs > 1:
            # Use extracted functional implementation
            return await process_row_with_consensus(
                context=processing_context,
                index=index,
                prompt=prompt,
            )
        else:
            # Single-call behavior with optional validation
            # Rate limiting is handled inside _process_row_async
            response, status = await _process_with_validation(
                context=processing_context,
                prompt=prompt,
                temperature=temperature,
            )
            processing_context.logger.debug(
                f"Completed row {index} with status: {status}"
            )
            return RowProcessingResult(index, response, status)

    async def process_single_row(index, prompt):
        """Process a single calculate_llm_predictions row with semaphore control.

        Rate limiting is now handled at the individual API call level to ensure
        all LLM calls (including consensus runs) are properly rate limited.
        """
        async with semaphore:
            return await _process_impl(index, prompt)

    # Create tasks for all rows
    tasks = [
        process_single_row(index, row[prompt_column])
        for index, row in df_to_process.iterrows()
    ]

    # Run all tasks concurrently
    logger.info(
        f"Starting {len(tasks)} concurrent Gemini API calls "
        f"(max {max_concurrent_requests} simultaneous)..."
    )

    try:
        results = await asyncio.gather(*tasks)

        # Update dataframe with results (using immutable RowProcessingResult)
        for result in results:
            temp_df.at[result.index, output_column] = result.response
            temp_df.at[result.index, output_status_column] = result.status

        logger.info(
            f"Successfully processed {len(results)} calculate_llm_predictions rows."
        )
    except Exception as e:
        logger.error(
            f"Error occurred while processing calculate_llm_predictions rows: {e}"
        )
        if ignore_errors:
            temp_df[output_status_column] = LLM_CALL_STATUS.ERROR.value
        else:
            raise

    if "dataframe_response_status_column_name" not in config.parameters:
        temp_df.drop(columns=[output_status_column], inplace=True)

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=temp_df)},
    )
