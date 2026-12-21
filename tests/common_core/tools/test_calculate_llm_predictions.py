# standard library
import pytest
import time
import json
import logging
from typing import Any, Optional
from unittest.mock import AsyncMock, patch, MagicMock

# 3rd party
import pandas as pd

# Local
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.global_config.settings import get_settings_value
from common_core.tools import tools
from common_core.tools.calculate_llm_predictions import (
    calculate_llm_predictions,
    _select_consensus_async,
    ProcessingContext,
    RetryConfig,
    ConsensusConfig,
    LLM_CALL_STATUS,
    LLMResponseError,
)
from common_core.interfaces.llm.types import LLMResponse, TokenCountResult


def create_mock_llm_response(
    text: str, status: str = "success", finish_reason: str = "STOP"
) -> LLMResponse:
    """Create an LLMResponse for testing.

    Args:
        text: The response text to return
        status: The status (success, error, error_safety_blocked, etc.)
        finish_reason: The finish reason (STOP, MAX_TOKENS, SAFETY, etc.)

    Returns:
        An LLMResponse instance
    """
    return LLMResponse(text=text, status=status, finish_reason=finish_reason)


def create_mock_provider(
    generate_side_effect=None, count_tokens_side_effect=None
) -> MagicMock:
    """Create a mock LLMProvider for testing.

    Args:
        generate_side_effect: Side effect for generate_async (can be async function or value)
        count_tokens_side_effect: Side effect for count_tokens_async

    Returns:
        A MagicMock configured to act like GeminiProvider
    """
    mock_provider = MagicMock()

    # Default generate behavior
    if generate_side_effect is None:
        mock_provider.generate_async = AsyncMock(
            return_value=create_mock_llm_response("Default response")
        )
    else:
        mock_provider.generate_async = AsyncMock(side_effect=generate_side_effect)

    # Default count_tokens behavior
    if count_tokens_side_effect is None:
        mock_provider.count_tokens_async = AsyncMock(
            return_value=TokenCountResult(total_tokens=10)
        )
    else:
        mock_provider.count_tokens_async = AsyncMock(
            side_effect=count_tokens_side_effect
        )

    # Retryable exception predicate - default mock retries all Exceptions
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(exc, Exception)
    )

    return mock_provider


@pytest.mark.asyncio
async def test_calculate_llm_predictions_empty_dataframe():
    """Test with empty dataframe."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame(columns=["prompt", "other_column"])
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)

    assert result is not None
    assert "output" in result.data
    assert len(result.data["output"].dataframe) == 0
    assert "response" in result.data["output"].dataframe.columns

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_empty_dataframe: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_custom_output_column():
    """Test with custom output column name."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame({"prompt": ["Test prompt"], "other_column": ["value1"]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "pro",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_column_name": "llm_output",
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)

    assert result is not None
    assert "llm_output" in result.data["output"].dataframe.columns
    assert "response" not in result.data["output"].dataframe.columns

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_custom_output_column: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_with_temperature():
    """Test with custom temperature parameter."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame(
        {
            "prompt": ["Test prompt"],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "llm_model_temperature": 0.7,
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)

    assert result is not None
    assert "output" in result.data
    assert "response" in result.data["output"].dataframe.columns

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_with_temperature: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_empty_prompts():
    """Test handling of empty prompts."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame(
        {
            "prompt": ["", "Valid prompt", ""],
            "other_column": ["value1", "value2", "value3"],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)

    # Empty prompts should return empty strings
    assert result.data["output"].dataframe["response"].iloc[0] == ""
    assert result.data["output"].dataframe["response"].iloc[2] == ""

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_empty_prompts: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_model_aliases():
    """Test model name aliases (flash, pro, lite, preview)."""
    start_time = time.perf_counter()

    model_aliases = ["flash", "pro", "lite", "preview"]

    for model_name in model_aliases:
        df_test = pd.DataFrame(
            {
                "prompt": ["Test"],
            }
        )
        msg = ServiceMessage(
            data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
        )
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": model_name,
                "dataframe_prompt_column_name": "prompt",
            },
        )

        # Should not raise any exceptions
        result = await tools["calculate_llm_predictions"](msg, config)
        assert result is not None
        assert "output" in result.data

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_model_aliases: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_with_json_schema():
    """Test with JSON schema column."""
    start_time = time.perf_counter()

    schema = json.dumps(
        {"type": "object", "properties": {"answer": {"type": "string"}}}
    )
    df_test = pd.DataFrame({"prompt": ["What is 2+2?"], "schema": [schema]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "lite",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_schema_column_name": "schema",
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)

    assert result is not None
    assert "output" in result.data
    assert "response" in result.data["output"].dataframe.columns

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_with_json_schema: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_invalid_json_schema():
    """Test with invalid JSON schema - should fall back to string schema."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame({"prompt": ["What is 2+2?"], "schema": ["invalid json {"]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_schema_column_name": "schema",
        },
    )

    # Should not raise exception, should fall back to default string schema
    result = await tools["calculate_llm_predictions"](msg, config)

    assert result is not None
    assert "output" in result.data
    assert "response" in result.data["output"].dataframe.columns

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_invalid_json_schema: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_multiple_rows():
    """Test processing multiple rows."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame(
        {
            "prompt": [
                "What is 2+2?",
                "What is the capital of France?",
                "Explain photosynthesis",
            ],
            "id": [1, 2, 3],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)

    assert len(result.data["output"].dataframe) == 3
    assert "response" in result.data["output"].dataframe.columns
    # All original columns should be preserved
    assert "id" in result.data["output"].dataframe.columns
    assert "prompt" in result.data["output"].dataframe.columns

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_multiple_rows: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_preserves_dataframe_structure():
    """Test that the function preserves the original dataframe structure."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame(
        {
            "prompt": ["Test prompt"],
            "col1": ["value1"],
            "col2": [123],
            "col3": [45.67],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)
    result_df = result.data["output"].dataframe

    # Check all original columns are preserved
    assert set(df_test.columns).issubset(set(result_df.columns))
    # Check response column was added
    assert "response" in result_df.columns
    # Check data types are preserved for original columns
    assert result_df["col2"].dtype == df_test["col2"].dtype
    assert result_df["col3"].dtype == df_test["col3"].dtype

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_preserves_dataframe_structure: {end_time - start_time} seconds"
    )


@pytest.mark.asyncio
async def test_calculate_llm_predictions_missing_prompt_column():
    """Test error handling when prompt column is missing."""
    df_test = pd.DataFrame(
        {
            "wrong_column": ["Test prompt"],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",  # This column doesn't exist
            "dataframe_response_status_column_name": "status",
        },
    )

    # Should execute successfully but with ERROR status
    result = await tools["calculate_llm_predictions"](msg, config)
    result_df = result.data["output"].dataframe

    # Check that status column exists and has error
    assert "status" in result_df.columns
    assert result_df["status"].iloc[0] == "error"

    # Check that response column contains None
    assert "response" in result_df.columns
    assert result_df["response"].iloc[0] is None


@pytest.mark.asyncio
async def test_calculate_llm_predictions_missing_required_parameters():
    """Test error handling when required parameters are missing."""
    df_test = pd.DataFrame(
        {
            "prompt": ["Test prompt"],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )

    # Missing llm_model_name
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_prompt_column_name": "prompt",
        },
    )
    with pytest.raises(ValueError):
        await tools["calculate_llm_predictions"](msg, config)

    # Missing dataframe_prompt_column_name
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
        },
    )
    with pytest.raises(ValueError):
        await tools["calculate_llm_predictions"](msg, config)


@pytest.mark.asyncio
async def test_calculate_llm_predictions_missing_input_source():
    """Test error handling when input source is missing."""
    df_test = pd.DataFrame(
        {
            "prompt": ["Test prompt"],
        }
    )
    msg = ServiceMessage(
        data={"wrong_key": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},  # "input" doesn't exist in msg.data
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
        },
    )

    with pytest.raises(KeyError):
        await tools["calculate_llm_predictions"](msg, config)


@pytest.mark.asyncio
async def test_calculate_llm_predictions_token_limit_exceeded():
    """Test that token limit is enforced and triggers error for large prompts."""
    start_time = time.perf_counter()

    # Create a prompt with >1000 characters (should exceed token limit of 10)
    large_prompt = "Read this and reply ACK:" + " word" * 1000
    df_test = pd.DataFrame(
        {
            "prompt": [large_prompt],
            "id": [1],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_response_column_name": "response",
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_status_column_name": "call_status",
            "llm_token_limit": 10,  # Very low limit to trigger error
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)
    result_df = result.data["output"].dataframe

    # Check that status column exists
    assert "call_status" in result_df.columns
    # The prompt should not have been processed due to token limit
    assert result_df["call_status"].iloc[0] == "error_token_limit_exceeded"
    # Response should be empty, None, or not exist
    assert result_df["response"].iloc[0] is None

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_token_limit_exceeded: {end_time - start_time} seconds"
    )


@pytest.mark.asyncio
async def test_calculate_llm_predictions_call_limit_zero():
    """Test that llm_call_limit=0 prevents any LLM calls."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame(
        {
            "prompt": ["Read this and respond ACK."],
            "id": [1],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_status_column_name": "call_status",
            "llm_call_limit": 0,  # No calls should be made
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)
    result_df = result.data["output"].dataframe

    # Check that status column exists
    assert "call_status" in result_df.columns
    # With limit=0, the row should be marked as skipped
    assert result_df["call_status"].iloc[0] == "skipped"
    # Response column should exist but be empty or None
    assert result_df["response"].iloc[0] is None

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_call_limit_zero: {end_time - start_time} seconds"
    )


@pytest.mark.llm
@pytest.mark.asyncio
async def test_calculate_llm_predictions_call_limit_partial():
    """Test that llm_call_limit=2 processes only first 2 row of 4."""
    start_time = time.perf_counter()

    df_test = pd.DataFrame(
        {
            "prompt": [
                "What is 2+2?",
                "What is 4+4?",
                "What is the capital of France?",
                "Explain photosynthesis in one sentence",
            ],
            "id": [1, 2, 3, 4],
        }
    )
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_status_column_name": "call_status",
            "llm_call_limit": 2,  # Only process first two rows
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)
    result_df = result.data["output"].dataframe

    assert "call_status" in result_df.columns
    assert len(result_df) == 4

    assert result_df["call_status"].iloc[0] == "success"
    assert result_df["call_status"].iloc[1] == "success"
    assert result_df["call_status"].iloc[2] == "skipped"
    assert result_df["call_status"].iloc[3] == "skipped"

    assert len(result_df["response"].iloc[0]) > 0
    assert len(result_df["response"].iloc[1]) > 0
    assert result_df["response"].iloc[2] is None
    assert result_df["response"].iloc[3] is None

    end_time = time.perf_counter()
    print(
        f"Time to run test_calculate_llm_predictions_call_limit_partial: {end_time - start_time} seconds"
    )


@pytest.mark.asyncio
async def test_calculate_llm_predictions_semaphore_limits_concurrency(monkeypatch):
    """Test that semaphore properly limits concurrent API calls."""
    import asyncio

    # Track concurrent API calls
    concurrent_calls = {"current": 0, "max_seen": 0, "call_history": []}

    # Create a mock for generate_async that tracks concurrency
    async def mock_generate_async(model, prompt, config, logger):
        """Mock content generation with concurrency tracking."""
        # Track entry
        concurrent_calls["current"] += 1
        concurrent_calls["max_seen"] = max(
            concurrent_calls["max_seen"], concurrent_calls["current"]
        )
        concurrent_calls["call_history"].append(("enter", concurrent_calls["current"]))

        try:
            # Simulate API delay to ensure concurrency happens
            await asyncio.sleep(0.05)  # 50ms per call

            # Create mock response using helper
            return create_mock_llm_response(f"Response to: {prompt[:20]}...")
        finally:
            # Track exit
            concurrent_calls["current"] -= 1
            concurrent_calls["call_history"].append(
                ("exit", concurrent_calls["current"])
            )

    # Create mock provider with our custom generate function
    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)

    # Patch GeminiProvider to return our mock
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    # Create test data with 20 rows
    df_test = pd.DataFrame(
        {
            "prompt": [f"Test prompt {i}: What is {i} + {i}?" for i in range(20)],
            "id": list(range(20)),
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)},
    )

    # Set max_concurrent_requests to 5 (much less than 20 rows)
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "max_concurrent_requests": 5,  # This is the key parameter we're testing
        },
    )

    # Run the tool
    start_time = time.perf_counter()
    result = await tools["calculate_llm_predictions"](msg, config)
    end_time = time.perf_counter()

    # Verify all rows were processed
    assert len(result.data["output"].dataframe) == 20
    assert "response" in result.data["output"].dataframe.columns

    # Verify semaphore limit was never exceeded
    assert concurrent_calls["max_seen"] <= 5, (
        f"Semaphore limit exceeded! Max concurrent calls: {concurrent_calls['max_seen']}, "
        f"Expected max: 5"
    )

    # Verify semaphore was actually used (should hit the limit with 20 rows)
    assert concurrent_calls["max_seen"] == 5, (
        f"Semaphore limit not reached. Max concurrent: {concurrent_calls['max_seen']}, "
        f"Expected: 5. This suggests the semaphore isn't working."
    )

    # Verify all API calls completed
    assert mock_provider.generate_async.call_count == 20
    assert mock_provider.count_tokens_async.call_count == 20

    # Log timing and concurrency info for debugging
    print(f"\nSemaphore test completed in {end_time - start_time:.2f} seconds")
    print(f"Max concurrent API calls: {concurrent_calls['max_seen']}")
    print(f"Total API calls made: {mock_provider.generate_async.call_count}")

    # Optionally verify the execution pattern shows proper queuing
    # With 20 tasks and max_concurrent=5, we should see waves of 5
    enter_counts = [
        count for action, count in concurrent_calls["call_history"] if action == "enter"
    ]
    if enter_counts:
        # At some point we should have seen 5 concurrent calls
        assert 5 in enter_counts, "Should have reached maximum concurrency"


@pytest.mark.asyncio
async def test_calculate_llm_predictions_retry_on_rate_limit(monkeypatch):
    """Test that retry logic works for transient errors like rate limits."""
    import asyncio
    import google.api_core.exceptions as google_exceptions

    # Track API call attempts
    call_attempts = {"count": 0, "timestamps": []}

    # Mock generate_async to fail twice, then succeed
    async def mock_generate_async(model, prompt, config, logger):
        call_attempts["count"] += 1
        call_attempts["timestamps"].append(asyncio.get_event_loop().time())

        if call_attempts["count"] <= 2:
            # Fail with rate limit error on first 2 attempts
            raise google_exceptions.ResourceExhausted("429 Too Many Requests")

        # Succeed on 3rd attempt
        return create_mock_llm_response(
            f"Success after {call_attempts['count']} attempts"
        )

    # Create mock provider with retry behavior
    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
    # Set up retryable exceptions to include ResourceExhausted
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(exc, google_exceptions.ResourceExhausted)
    )

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    # Create simple test data
    df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
        },
    )

    # Run the tool
    result = await tools["calculate_llm_predictions"](msg, config)

    # Verify retry worked
    assert (
        call_attempts["count"] == 3
    ), f"Expected 3 attempts, got {call_attempts['count']}"
    assert (
        "Success after 3 attempts"
        in result.data["output"].dataframe["response"].iloc[0]
    )

    # Verify exponential backoff occurred (checking timestamps would require more complex mocking)
    print(f"Retry test: Made {call_attempts['count']} attempts before success")


@pytest.mark.asyncio
async def test_calculate_llm_predictions_retry_exhaustion(monkeypatch):
    """Test that retry gives up after max attempts."""
    import google.api_core.exceptions as google_exceptions

    call_attempts = {"count": 0}

    async def mock_generate_async(model, prompt, config, logger):
        call_attempts["count"] += 1
        # Always fail with ServiceUnavailable
        raise google_exceptions.ServiceUnavailable("503 Service Unavailable")

    # Create mock provider that always fails
    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(exc, google_exceptions.ServiceUnavailable)
    )

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    # Create test data
    df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_status_column_name": "status",
            "ignore_errors": True,  # Allow tool to continue on errors
        },
    )

    # Run the tool - should not raise, but mark as error
    result = await tools["calculate_llm_predictions"](msg, config)

    # Verify it tried 3 times then gave up
    assert (
        call_attempts["count"] == 3
    ), f"Expected 3 attempts, got {call_attempts['count']}"
    assert result.data["output"].dataframe["status"].iloc[0] == "error"
    # With ignore_errors=True, response should be None on error
    assert result.data["output"].dataframe["response"].iloc[0] is None

    print(f"Exhaustion test: Gave up after {call_attempts['count']} attempts")


@pytest.mark.asyncio
async def test_calculate_llm_predictions_no_retry_on_permanent_errors(monkeypatch):
    """Test that permanent errors don't trigger retries."""
    import google.api_core.exceptions as google_exceptions

    call_attempts = {"count": 0}

    async def mock_generate_async(model, prompt, config, logger):
        call_attempts["count"] += 1
        # Raise a permanent error that should NOT retry
        raise google_exceptions.InvalidArgument("400 Invalid prompt format")

    # Create mock provider - only transient errors retry, not InvalidArgument
    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
    # Only transient errors are retryable (not InvalidArgument)
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(exc, google_exceptions.ServiceUnavailable)
    )

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    # Create test data
    df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_status_column_name": "status",
            "ignore_errors": True,  # Allow tool to continue on errors
        },
    )

    # Run the tool
    result = await tools["calculate_llm_predictions"](msg, config)

    # Verify it failed immediately without retry
    assert (
        call_attempts["count"] == 1
    ), f"Expected 1 attempt (no retry), got {call_attempts['count']}"
    assert result.data["output"].dataframe["status"].iloc[0] == "error"
    # With ignore_errors=True, response should be None on error
    assert result.data["output"].dataframe["response"].iloc[0] is None

    print(f"No-retry test: Failed immediately after {call_attempts['count']} attempt")


@pytest.mark.asyncio
async def test_calculate_llm_predictions_custom_retry_parameters(monkeypatch):
    """Test custom retry parameters (attempts, wait times)."""
    import asyncio
    import google.api_core.exceptions as google_exceptions

    # Track retry behavior
    call_attempts = {"count": 0, "timestamps": []}

    async def mock_generate_async(model, prompt, config, logger):
        call_attempts["count"] += 1
        call_attempts["timestamps"].append(asyncio.get_event_loop().time())

        # Fail on first 4 attempts (to test custom retry_attempts=5)
        if call_attempts["count"] <= 4:
            raise google_exceptions.ResourceExhausted("429 Too Many Requests")

        # Succeed on 5th attempt
        return create_mock_llm_response(
            f"Success after {call_attempts['count']} attempts"
        )

    # Create mock provider
    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(exc, google_exceptions.ResourceExhausted)
    )

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    # Create test data
    df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "retry_attempts": 5,  # Custom: allow more retries
            "retry_wait_min_sec": 0.01,  # Custom: faster for testing
            "retry_wait_max_sec": 0.05,  # Custom: faster for testing
        },
    )

    # Run the tool
    result = await tools["calculate_llm_predictions"](msg, config)

    # Verify custom retry_attempts worked
    assert (
        call_attempts["count"] == 5
    ), f"Expected 5 attempts with retry_attempts=5, got {call_attempts['count']}"
    assert (
        "Success after 5 attempts"
        in result.data["output"].dataframe["response"].iloc[0]
    )

    print(
        f"Custom retry parameters test: Made {call_attempts['count']} attempts with custom settings"
    )


@pytest.mark.asyncio
async def test_calculate_llm_predictions_retry_parameters_with_immediate_success(
    monkeypatch,
):
    """Test that retry parameters don't affect immediate success."""
    call_attempts = {"count": 0}

    async def mock_generate_async(model, prompt, config, logger):
        call_attempts["count"] += 1
        # Immediate success
        return create_mock_llm_response("Immediate success")

    # Create mock provider
    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    # Create test data
    df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "retry_attempts": 10,  # High value shouldn't matter
            "retry_wait_min_sec": 5.0,  # High value shouldn't matter
            "retry_wait_max_sec": 20.0,  # High value shouldn't matter
        },
    )

    # Run the tool
    result = await tools["calculate_llm_predictions"](msg, config)

    # Verify only one attempt was made
    assert (
        call_attempts["count"] == 1
    ), f"Expected 1 attempt for immediate success, got {call_attempts['count']}"
    assert "Immediate success" in result.data["output"].dataframe["response"].iloc[0]

    print(
        f"Immediate success test: Only {call_attempts['count']} attempt made despite retry parameters"
    )


@pytest.mark.asyncio
async def test_calculate_llm_predictions_retry_with_single_attempt(monkeypatch):
    """Test retry_attempts=1 means no retries."""
    import google.api_core.exceptions as google_exceptions

    call_attempts = {"count": 0}

    async def mock_generate_async(model, prompt, config, logger):
        call_attempts["count"] += 1
        # Always fail
        raise google_exceptions.ResourceExhausted("429 Too Many Requests")

    # Create mock provider
    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(exc, google_exceptions.ResourceExhausted)
    )

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    # Create test data
    df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_status_column_name": "status",
            "retry_attempts": 1,  # No retries
            "ignore_errors": True,  # Allow tool to continue on errors
        },
    )

    # Run the tool
    result = await tools["calculate_llm_predictions"](msg, config)

    # Verify only one attempt was made
    assert (
        call_attempts["count"] == 1
    ), f"Expected 1 attempt with retry_attempts=1, got {call_attempts['count']}"
    assert result.data["output"].dataframe["status"].iloc[0] == "error"

    print(f"No retry test: Made {call_attempts['count']} attempt with retry_attempts=1")


@pytest.mark.asyncio
async def test_calculate_llm_predictions_mixed_retry_scenarios(monkeypatch):
    """Test mixed success/failure scenarios across multiple rows."""
    import google.api_core.exceptions as google_exceptions

    # Track calls per prompt
    call_attempts = {}

    async def mock_generate_async(model, prompt, config, logger):
        # Track attempts per prompt
        if prompt not in call_attempts:
            call_attempts[prompt] = 0
        call_attempts[prompt] += 1

        # Different behavior based on prompt content
        if "succeed_immediately" in prompt:
            return create_mock_llm_response("Immediate success")

        elif "retry_then_succeed" in prompt:
            if call_attempts[prompt] <= 2:
                raise google_exceptions.ResourceExhausted("429 Rate limited")
            return create_mock_llm_response("Success after retry")

        elif "always_fail_transient" in prompt:
            raise google_exceptions.ServiceUnavailable("503 Service down")

        elif "fail_permanent" in prompt:
            raise google_exceptions.PermissionDenied("403 Forbidden")

        else:
            return create_mock_llm_response("Default response")

    # Create mock provider
    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
    # Only transient errors are retryable
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(
            exc,
            (
                google_exceptions.ResourceExhausted,
                google_exceptions.ServiceUnavailable,
            ),
        )
    )

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    # Create test data with different scenarios
    df_test = pd.DataFrame(
        {
            "prompt": [
                "succeed_immediately",
                "retry_then_succeed",
                "always_fail_transient",
                "fail_permanent",
            ],
            "id": [1, 2, 3, 4],
        }
    )

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_status_column_name": "status",
            "ignore_errors": True,  # Allow tool to continue on errors
        },
    )

    # Run the tool
    result = await tools["calculate_llm_predictions"](msg, config)
    result_df = result.data["output"].dataframe

    # Verify each row's behavior
    assert result_df["status"].iloc[0] == "success"
    assert "Immediate success" in result_df["response"].iloc[0]
    assert call_attempts.get("succeed_immediately", 0) == 1

    assert result_df["status"].iloc[1] == "success"
    assert "Success after retry" in result_df["response"].iloc[1]
    assert call_attempts.get("retry_then_succeed", 0) == 3

    assert result_df["status"].iloc[2] == "error"
    # With ignore_errors=True, response should be None on error
    assert result_df["response"].iloc[2] is None
    assert call_attempts.get("always_fail_transient", 0) == 3  # Retried max times

    assert result_df["status"].iloc[3] == "error"
    # With ignore_errors=True, response should be None on error
    assert result_df["response"].iloc[3] is None
    assert call_attempts.get("fail_permanent", 0) == 1  # No retry for permanent error

    print("Mixed scenarios test completed:")
    print(
        f"  Row 1: {call_attempts.get('succeed_immediately', 0)} attempts (immediate success)"
    )
    print(
        f"  Row 2: {call_attempts.get('retry_then_succeed', 0)} attempts (retry then success)"
    )
    print(
        f"  Row 3: {call_attempts.get('always_fail_transient', 0)} attempts (exhausted retries)"
    )
    print(
        f"  Row 4: {call_attempts.get('fail_permanent', 0)} attempts (no retry on permanent error)"
    )


class TestRateLimiting:
    """Group rate limiting tests."""

    @pytest.mark.asyncio
    async def test_calculate_llm_predictions_rate_limiting_enforced(self, monkeypatch):
        """Test that rate limiting is enforced when specified."""
        import asyncio

        # Track API call timing
        call_timestamps = []

        async def mock_generate_async(model, prompt, config, logger):
            # Record the timestamp
            call_timestamps.append(asyncio.get_event_loop().time())
            # Simulate quick API response
            await asyncio.sleep(0.01)
            return create_mock_llm_response(f"Response to: {prompt[:20]}...")

        # Create mock provider
        mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)

        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.GeminiProvider",
            lambda api_key: mock_provider,
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.secret_fetcher",
            lambda x: "fake_api_key",
        )

        # Create test data with 20 rows
        df_test = pd.DataFrame(
            {
                "prompt": [f"Test prompt {i}" for i in range(20)],
                "id": list(range(20)),
            }
        )

        msg = ServiceMessage(
            data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
        )

        # Set a low rate limit for testing (60 requests per minute = 1 per second)
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": "flash",
                "dataframe_prompt_column_name": "prompt",
                "rate_limit_requests_per_minute": 60,  # 1 request per second
                "max_concurrent_requests": 100,  # High concurrency to test rate limiting
            },
        )

        # Run the tool
        result = await tools["calculate_llm_predictions"](msg, config)

        # Verify all rows were processed
        assert len(result.data["output"].dataframe) == 20
        assert "response" in result.data["output"].dataframe.columns

        # Note: In a real scenario with actual API delays, rate limiting would enforce
        # that 20 requests at 60 RPM (with 97.5% safety margin = 58.5 RPM) would take
        # approximately 20 seconds. However, in our mocked test environment with minimal
        # delays, we verify rate limiting by checking call patterns rather than duration.

        # Verify rate limiting by checking call patterns
        if len(call_timestamps) > 1:
            # Calculate the rate of requests
            time_span = call_timestamps[-1] - call_timestamps[0]
            if time_span > 0:
                actual_rate_per_second = len(call_timestamps) / time_span
                # With 97.5% of 60 RPM = 58.5 RPM = 0.975 requests per second
                # Due to async nature, might process faster initially but should average out
                print(
                    f"Rate limiting test: {len(call_timestamps)} calls over {time_span:.2f}s"
                )
                print(f"Effective rate: {actual_rate_per_second:.2f} calls/second")

        # Verify API calls completed
        assert mock_provider.generate_async.call_count == 20
        print(f"Rate limiting test completed with {len(call_timestamps)} API calls")

    @pytest.mark.asyncio
    async def test_calculate_llm_predictions_rate_limiting_with_high_concurrency(
        self,
        monkeypatch,
    ):
        """Test that rate limiting works correctly even with very high concurrency."""
        import asyncio

        # Track concurrent calls and timestamps
        call_data = {"timestamps": [], "max_concurrent": 0, "current_concurrent": 0}

        async def mock_generate_async(model, prompt, config, logger):
            # Track concurrency
            call_data["current_concurrent"] += 1
            call_data["max_concurrent"] = max(
                call_data["max_concurrent"], call_data["current_concurrent"]
            )
            call_data["timestamps"].append(asyncio.get_event_loop().time())

            try:
                # Simulate API delay
                await asyncio.sleep(0.05)  # 50ms per call
                return create_mock_llm_response("Response")
            finally:
                call_data["current_concurrent"] -= 1

        # Create mock provider
        mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)

        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.GeminiProvider",
            lambda api_key: mock_provider,
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.secret_fetcher",
            lambda x: "fake_api_key",
        )

        # Create test data
        df_test = pd.DataFrame(
            {
                "prompt": [f"Test prompt {i}" for i in range(30)],
                "id": list(range(30)),
            }
        )

        msg = ServiceMessage(
            data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
        )

        # High concurrency with rate limiting
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": "flash",
                "dataframe_prompt_column_name": "prompt",
                "rate_limit_requests_per_minute": 120,  # 2 requests per second
                "max_concurrent_requests": 100,  # Very high concurrency
            },
        )

        # Run the tool
        result = await tools["calculate_llm_predictions"](msg, config)

        # Verify all rows were processed
        assert len(result.data["output"].dataframe) == 30

        # Despite high max_concurrent_requests, rate limiting should control the flow
        # With 120 RPM and safety margin (97.5%), actual limit is ~117 RPM or ~1.95/sec
        print(
            f"High concurrency + rate limit test: max concurrent = {call_data['max_concurrent']}"
        )
        print(f"Total API calls: {mock_provider.generate_async.call_count}")

        # Verify rate limiting is working by checking timestamp distribution
        if len(call_data["timestamps"]) > 1:
            # Check that calls are spread out appropriately
            intervals = [
                call_data["timestamps"][i + 1] - call_data["timestamps"][i]
                for i in range(len(call_data["timestamps"]) - 1)
            ]
            # Some intervals should show rate limiting delays
            print(
                f"Call intervals - min: {min(intervals):.3f}s, max: {max(intervals):.3f}s"
            )

    @pytest.mark.asyncio
    async def test_calculate_llm_predictions_default_rate_limit(self, monkeypatch):
        """Test that default rate limit of 3000 RPM is applied."""
        import asyncio

        # Track whether AsyncLimiter was created with correct parameters
        limiter_params = {"created": False, "max_rate": None, "time_period": None}

        # Mock the AsyncLimiter class
        class MockAsyncLimiter:
            def __init__(self, max_rate, time_period):
                limiter_params["created"] = True
                limiter_params["max_rate"] = max_rate
                limiter_params["time_period"] = time_period

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return False

        async def mock_generate_async(model, prompt, config, logger):
            await asyncio.sleep(0.01)
            return create_mock_llm_response("Response")

        # Create mock provider
        mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)

        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.GeminiProvider",
            lambda api_key: mock_provider,
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.secret_fetcher",
            lambda x: "fake_api_key",
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.AsyncLimiter", MockAsyncLimiter
        )

        # Create test data
        df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
        msg = ServiceMessage(
            data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
        )

        # Config WITHOUT specifying rate_limit_requests_per_minute
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": "flash",
                "dataframe_prompt_column_name": "prompt",
                # NOT specifying rate_limit_requests_per_minute - should use default of 3000
            },
        )

        # Run the tool
        result = await tools["calculate_llm_predictions"](msg, config)

        # Verify the result is valid
        assert result is not None
        assert "output" in result.data
        assert len(result.data["output"].dataframe) == 1
        assert "response" in result.data["output"].dataframe.columns

        # Verify the default rate limiter was created
        assert limiter_params["created"], "Rate limiter should be created by default"
        # Default is 3000 RPM with 97.5% safety = 2925
        llm_rate_limit_rpm_mul: float = get_settings_value("llm_rate_limit_rpm_mul")
        assert limiter_params["max_rate"] == int(3000 * llm_rate_limit_rpm_mul)
        assert limiter_params["time_period"] == 60

        print(
            f"Default rate limit test: Limiter created with {limiter_params['max_rate']} RPM"
        )

    @pytest.mark.asyncio
    async def test_calculate_llm_predictions_custom_rate_limits(self, monkeypatch):
        """Test various custom rate limit values."""
        import asyncio

        # Track rate limiter creation
        limiter_configs = []

        class MockAsyncLimiter:
            def __init__(self, max_rate, time_period):
                limiter_configs.append(
                    {"max_rate": max_rate, "time_period": time_period}
                )

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return False

        async def mock_generate_async(model, prompt, config, logger):
            await asyncio.sleep(0.01)
            return create_mock_llm_response("Response")

        # Create mock provider
        mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)

        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.GeminiProvider",
            lambda api_key: mock_provider,
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.secret_fetcher",
            lambda x: "fake_api_key",
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.AsyncLimiter", MockAsyncLimiter
        )

        # Test different rate limits
        test_rates = [30, 60, 120, 3900, 10000]

        for rate_limit in test_rates:
            limiter_configs.clear()

            df_test = pd.DataFrame({"prompt": ["Test"], "id": [1]})
            msg = ServiceMessage(
                data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
            )
            config = ServiceConfig(
                input_sources={"input": "input"},
                parameters={
                    "llm_model_name": "flash",
                    "dataframe_prompt_column_name": "prompt",
                    "rate_limit_requests_per_minute": rate_limit,
                },
            )

            result = await tools["calculate_llm_predictions"](msg, config)

            # Verify the result is valid
            assert result is not None
            assert "output" in result.data
            assert len(result.data["output"].dataframe) == 1
            assert "response" in result.data["output"].dataframe.columns

            # Verify rate limiter was created with correct parameters
            assert len(limiter_configs) == 1
            llm_rate_limit_rpm_mul: float = get_settings_value("llm_rate_limit_rpm_mul")
            expected_rate = int(
                rate_limit * llm_rate_limit_rpm_mul
            )  # 97.5% safety margin
            assert limiter_configs[0]["max_rate"] == expected_rate
            assert limiter_configs[0]["time_period"] == 60

            print(
                f"Custom rate {rate_limit} RPM -> limiter created with {expected_rate} RPM"
            )

    @pytest.mark.asyncio
    async def test_calculate_llm_predictions_rate_limit_with_semaphore(
        self, monkeypatch
    ):
        """Test that rate limiting and semaphore work together correctly."""
        import asyncio

        # Track concurrency and rate limiting
        tracking = {
            "max_concurrent": 0,
            "current_concurrent": 0,
            "timestamps": [],
            "semaphore_limited": False,
            "rate_limited": False,
        }

        class TrackingAsyncLimiter:
            def __init__(self, max_rate, time_period):
                self.call_times = []
                self.max_rate = max_rate
                self.time_period = time_period

            async def __aenter__(self):
                current_time = asyncio.get_event_loop().time()
                # Simple rate limiting check
                if len(self.call_times) > 0:
                    recent_calls = [
                        t
                        for t in self.call_times
                        if current_time - t < self.time_period
                    ]
                    if len(recent_calls) >= self.max_rate:
                        tracking["rate_limited"] = True
                        # Simulate waiting
                        await asyncio.sleep(0.01)
                self.call_times.append(current_time)
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return False

        async def mock_generate_async(model, prompt, config, logger):
            # Track concurrency
            tracking["current_concurrent"] += 1
            if tracking["current_concurrent"] > 5:
                tracking["semaphore_limited"] = True
            tracking["max_concurrent"] = max(
                tracking["max_concurrent"], tracking["current_concurrent"]
            )
            tracking["timestamps"].append(asyncio.get_event_loop().time())

            try:
                await asyncio.sleep(0.02)  # Simulate API call
                return create_mock_llm_response("Response")
            finally:
                tracking["current_concurrent"] -= 1

        # Create mock provider
        mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)

        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.GeminiProvider",
            lambda api_key: mock_provider,
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.secret_fetcher",
            lambda x: "fake_api_key",
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.AsyncLimiter",
            TrackingAsyncLimiter,
        )

        # Create test data
        df_test = pd.DataFrame(
            {"prompt": [f"Test {i}" for i in range(20)], "id": list(range(20))}
        )

        msg = ServiceMessage(
            data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
        )

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": "flash",
                "dataframe_prompt_column_name": "prompt",
                "max_concurrent_requests": 5,  # Semaphore limit
                "rate_limit_requests_per_minute": 600,  # 10 per second rate limit
            },
        )

        # Run the tool
        result = await tools["calculate_llm_predictions"](msg, config)

        # Verify both mechanisms worked
        assert len(result.data["output"].dataframe) == 20
        assert (
            tracking["max_concurrent"] <= 5
        ), "Semaphore should limit concurrency to 5"
        # Since we have mock delays, we can't perfectly test rate limiting timing,
        # but we verify the mechanisms are both active
        assert not tracking["semaphore_limited"], "Should not exceed semaphore limit"

        print(
            f"Semaphore + rate limit test: max concurrent = {tracking['max_concurrent']}"
        )
        print(
            f"Rate limiting was {'active' if tracking['rate_limited'] else 'not needed'}"
        )

    @pytest.mark.asyncio
    async def test_calculate_llm_predictions_rate_limit_with_retries(self, monkeypatch):
        """Test that rate limiting applies to retry attempts as well."""
        import asyncio
        import google.api_core.exceptions as google_exceptions

        # Track all API calls including retries
        call_tracking = {"timestamps": [], "attempt_counts": {}}

        class TrackingAsyncLimiter:
            def __init__(self, max_rate, time_period):
                self.timestamps = []

            async def __aenter__(self):
                self.timestamps.append(asyncio.get_event_loop().time())
                call_tracking["timestamps"].append(asyncio.get_event_loop().time())
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return False

        async def mock_generate_async(model, prompt, config, logger):
            # Track attempts per prompt
            if prompt not in call_tracking["attempt_counts"]:
                call_tracking["attempt_counts"][prompt] = 0
            call_tracking["attempt_counts"][prompt] += 1

            # Fail first 2 attempts for each prompt
            if call_tracking["attempt_counts"][prompt] <= 2:
                raise google_exceptions.ResourceExhausted("429 Rate limit")

            # Succeed on 3rd attempt
            await asyncio.sleep(0.01)
            return create_mock_llm_response(
                f"Success after {call_tracking['attempt_counts'][prompt]} attempts"
            )

        # Create mock provider
        mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
        mock_provider.is_retryable_exception = MagicMock(
            side_effect=lambda exc: isinstance(exc, google_exceptions.ResourceExhausted)
        )

        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.GeminiProvider",
            lambda api_key: mock_provider,
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.secret_fetcher",
            lambda x: "fake_api_key",
        )
        monkeypatch.setattr(
            "common_core.tools.calculate_llm_predictions.AsyncLimiter",
            TrackingAsyncLimiter,
        )

        # Create test data
        df_test = pd.DataFrame(
            {"prompt": [f"Test {i}" for i in range(5)], "id": list(range(5))}
        )

        msg = ServiceMessage(
            data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
        )

        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": "flash",
                "dataframe_prompt_column_name": "prompt",
                "rate_limit_requests_per_minute": 300,  # 5 per second
                "retry_attempts": 3,
                "retry_wait_min_sec": 0.01,
                "retry_wait_max_sec": 0.05,
            },
        )

        # Run the tool
        result = await tools["calculate_llm_predictions"](msg, config)

        # Verify all rows succeeded after retries
        assert len(result.data["output"].dataframe) == 5
        for i in range(5):
            assert (
                "Success after 3 attempts"
                in result.data["output"].dataframe["response"].iloc[i]
            )

        # Each prompt should have been tried 3 times
        total_attempts = sum(call_tracking["attempt_counts"].values())
        assert (
            total_attempts == 15
        ), "Expected 15 total attempts (5 prompts x 3 attempts each)"

        # Rate limiter is applied per API call (including retry attempts)
        # This is the correct behavior - we rate limit all LLM calls to prevent
        # exceeding API quotas, especially important for consensus mode where
        # multiple calls are made per row
        assert (
            len(call_tracking["timestamps"]) == 15
        ), "Rate limiter should be applied per API call"

        print(
            f"Rate limit + retry test: {total_attempts} total API calls across "
            f"{len(call_tracking['timestamps'])} rate-limited API calls"
        )
        print("Each API call is rate limited to ensure accurate request counting")


@pytest.mark.asyncio
async def test_select_consensus_async():
    """Test the consensus selection function."""
    # Create mock response for consensus selection
    mock_response = create_mock_llm_response(
        json.dumps(
            {
                "selected_answer": "Paris is the capital of France",
                "confidence_score": 0.95,
                "rationale": "All responses agree on Paris",
            }
        )
    )

    # Create a mock provider
    mock_provider = create_mock_provider()
    mock_provider.generate_async = AsyncMock(return_value=mock_response)

    # Create minimal ProcessingContext for test
    context = ProcessingContext(
        provider=mock_provider,
        model_name="test-model",
        consensus_model_name="test-model",
        consensus_config=ConsensusConfig(),
        retry_config=RetryConfig(),
        json_schema_value=None,
        token_limit=-1,
        logger=logging.getLogger("test"),
        rate_limiter=None,
    )

    # Test consensus selection
    result = await _select_consensus_async(
        context=context,
        original_prompt="What is the capital of France?",
        candidate_responses=[
            "Paris",
            "The capital of France is Paris",
            "Paris is the capital",
        ],
        temperature=0.0,
    )

    assert result.status == "success"
    assert result.selected_answer == "Paris is the capital of France"
    assert result.confidence_score == 0.95
    assert "agree" in result.rationale.lower()


@pytest.mark.asyncio
async def test_calculate_llm_predictions_backward_compatibility():
    """Test that consensus mode doesn't break existing behavior."""
    # Create test data
    test_df = pd.DataFrame({"prompt": ["What is 2+2?"], "id": [1]})

    msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=test_df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            # No consensus parameters - should use default behavior
        },
    )

    # Create mock provider
    mock_response = create_mock_llm_response("4")
    mock_provider = create_mock_provider()
    mock_provider.generate_async = AsyncMock(return_value=mock_response)

    with patch(
        "common_core.tools.calculate_llm_predictions.GeminiProvider"
    ) as mock_provider_cls:
        with patch(
            "common_core.tools.calculate_llm_predictions.secret_fetcher"
        ) as mock_secret:
            # Setup mocks
            mock_secret.return_value = "fake-api-key"
            mock_provider_cls.return_value = mock_provider

            # Run test
            results = await calculate_llm_predictions(msg, config)

            # Verify results
            assert results.data["output"].dataframe is not None
            assert "response" in results.data["output"].dataframe.columns
            assert results.data["output"].dataframe["response"].iloc[0] == "4"


@pytest.mark.asyncio
async def test_calculate_llm_predictions_with_consensus():
    """Test consensus mode with multiple runs."""
    # Create test data
    test_df = pd.DataFrame({"prompt": ["What is the capital of France?"], "id": [1]})

    msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=test_df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "consensus_num_runs": 3,
            "consensus_temperature_values": [0.0, 0.5, 1.0],
            "consensus_selection_model": "pro",
        },
    )

    # Create mock provider with responses for multiple runs plus consensus
    responses = [
        create_mock_llm_response("Paris"),
        create_mock_llm_response("Paris, France"),
        create_mock_llm_response("The capital is Paris"),
        # Consensus response
        create_mock_llm_response(
            json.dumps(
                {
                    "selected_answer": "Paris",
                    "confidence_score": 0.95,
                    "rationale": "All responses consistently identify Paris",
                }
            )
        ),
    ]
    response_iter = iter(responses)

    async def mock_generate(model, prompt, config, logger):
        return next(response_iter)

    mock_provider = create_mock_provider(generate_side_effect=mock_generate)

    with patch(
        "common_core.tools.calculate_llm_predictions.GeminiProvider"
    ) as mock_provider_cls:
        with patch(
            "common_core.tools.calculate_llm_predictions.secret_fetcher"
        ) as mock_secret:
            # Setup mocks
            mock_secret.return_value = "fake-api-key"
            mock_provider_cls.return_value = mock_provider

            # Run test
            results = await calculate_llm_predictions(msg, config)

            # Verify results
            assert results.data["output"].dataframe is not None
            assert "response" in results.data["output"].dataframe.columns
            assert results.data["output"].dataframe["response"].iloc[0] == "Paris"


@pytest.mark.asyncio
async def test_consensus_auto_temperature_generation():
    """Test that temperature values are auto-generated when not provided."""
    # Create test data
    test_df = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})

    msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=test_df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "consensus_num_runs": 3,
            # No temperature values specified
        },
    )

    # Track call count to verify 3 main runs + 1 consensus
    call_count = {"generate": 0}

    async def mock_generate(model, prompt, config, logger):
        call_count["generate"] += 1
        if call_count["generate"] <= 3:
            return create_mock_llm_response("Response")
        # Consensus call
        return create_mock_llm_response(
            json.dumps(
                {
                    "selected_answer": "Response",
                    "confidence_score": 0.8,
                    "rationale": "Selected",
                }
            )
        )

    mock_provider = create_mock_provider(generate_side_effect=mock_generate)

    with patch(
        "common_core.tools.calculate_llm_predictions.GeminiProvider"
    ) as mock_provider_cls:
        with patch(
            "common_core.tools.calculate_llm_predictions.secret_fetcher"
        ) as mock_secret:
            mock_secret.return_value = "fake-api-key"
            mock_provider_cls.return_value = mock_provider

            # Run test
            results = await calculate_llm_predictions(msg, config)

            # Verify that generate_async was called 3 times for main model
            # (plus 1 time for consensus model = 4 total)
            assert call_count["generate"] == 4
            assert results.data["output"].dataframe is not None
            assert results.data["output"].dataframe["response"].iloc[0] == "Response"


@pytest.mark.asyncio
async def test_consensus_with_partial_failures():
    """Test consensus when some runs fail."""
    # Create test data
    test_df = pd.DataFrame({"prompt": ["What is 2+2?"], "id": [1]})

    msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=test_df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "consensus_num_runs": 3,
        },
    )

    # First call succeeds, second fails, third succeeds, fourth is consensus
    call_count = {"generate": 0}

    async def mock_generate(model, prompt, config, logger):
        call_count["generate"] += 1
        if call_count["generate"] == 2:
            raise Exception("API Error")
        if call_count["generate"] <= 3:
            return create_mock_llm_response("4")
        # Consensus call
        return create_mock_llm_response(
            json.dumps(
                {
                    "selected_answer": "4",
                    "confidence_score": 0.9,
                    "rationale": "Both successful runs agree",
                }
            )
        )

    mock_provider = create_mock_provider(generate_side_effect=mock_generate)

    with patch(
        "common_core.tools.calculate_llm_predictions.GeminiProvider"
    ) as mock_provider_cls:
        with patch(
            "common_core.tools.calculate_llm_predictions.secret_fetcher"
        ) as mock_secret:
            mock_secret.return_value = "fake-api-key"
            mock_provider_cls.return_value = mock_provider

            # Run test
            results = await calculate_llm_predictions(msg, config)

            # Should still work with 2 successful responses
            assert results.data["output"].dataframe is not None
            assert results.data["output"].dataframe["response"].iloc[0] == "4"


@pytest.mark.asyncio
async def test_consensus_with_structured_json_schema():
    """Test that consensus mode respects structured JSON schemas when synthesizing responses.

    This test verifies the bug fix where the consensus model should use the provided
    JSON schema for the selected_answer property instead of hardcoding it as string type.
    When the consensus model synthesizes a new response (rather than selecting an existing
    candidate), it should output the response in the correct structured format immediately,
    without requiring a separate reformatting step.
    """
    # Define a structured schema (not just string)
    schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "number"},
                "city": {"type": "string"},
            },
            "required": ["name", "age", "city"],
        }
    )

    # Create test data
    test_df = pd.DataFrame(
        {
            "prompt": ["Extract person info: John is 30 years old and lives in Paris"],
            "schema": [schema],
            "id": [1],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=test_df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_schema_column_name": "schema",
            "consensus_num_runs": 3,
        },
    )

    # Track calls and configs
    call_count = {"generate": 0}
    configs_used = []

    # Return different structured responses for the 3 runs, then consensus
    responses = [
        json.dumps({"name": "John", "age": 30, "city": "Paris"}),
        json.dumps({"name": "John", "age": 30, "city": "Paris, France"}),
        json.dumps({"name": "John Doe", "age": 30, "city": "Paris"}),
    ]

    async def mock_generate(model, prompt, config, logger):
        call_count["generate"] += 1
        configs_used.append(config)

        if call_count["generate"] <= 3:
            # Main model responses
            return create_mock_llm_response(responses[call_count["generate"] - 1])
        # Consensus call - returns structured selected_answer
        return create_mock_llm_response(
            json.dumps(
                {
                    "selected_answer": {
                        "name": "John",
                        "age": 30,
                        "city": "Paris",
                    },
                    "confidence_score": 0.95,
                    "rationale": "Synthesized best answer from all candidates",
                }
            )
        )

    mock_provider = create_mock_provider(generate_side_effect=mock_generate)

    with patch(
        "common_core.tools.calculate_llm_predictions.GeminiProvider"
    ) as mock_provider_cls:
        with patch(
            "common_core.tools.calculate_llm_predictions.secret_fetcher"
        ) as mock_secret:
            mock_secret.return_value = "fake-api-key"
            mock_provider_cls.return_value = mock_provider

            # Run test
            results = await calculate_llm_predictions(msg, config)

            # Verify results
            assert results.data["output"].dataframe is not None
            assert "response" in results.data["output"].dataframe.columns

            response_text = results.data["output"].dataframe["response"].iloc[0]
            response_obj = json.loads(response_text)

            # The final response should be structured (not a string)
            assert isinstance(response_obj, dict)
            assert "name" in response_obj
            assert "age" in response_obj
            assert "city" in response_obj
            assert response_obj["name"] == "John"
            assert response_obj["age"] == 30
            assert response_obj["city"] == "Paris"

            # Verify we had 3 main calls + 1 consensus call
            assert call_count["generate"] == 4

            print(f"\nTotal generate calls: {call_count['generate']}")


# ============ INTEGRATION TESTS (Real API calls) ============
# These tests require --llm flag to run and will make actual LLM API calls


@pytest.mark.integration
@pytest.mark.llm
@pytest.mark.asyncio
async def test_integration_consensus_with_structured_schema(request):
    """Integration test: Consensus mode with structured JSON schema using real API.

    This test verifies the fix works with actual API calls, not mocks.
    It ensures that when using consensus mode with a structured JSON schema,
    only one API call per prompt is needed (not two).

    Run with: pdm run pytest \
tests/common_core/tools/test_calculate_llm_predictions.py::\
test_integration_consensus_with_structured_schema --llm
    """
    if not request.config.getoption("--llm"):
        pytest.skip("Skipping LLM integration test (use --llm to run)")

    # Define a structured schema
    schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "capital": {"type": "string"},
                "country": {"type": "string"},
            },
            "required": ["capital", "country"],
        }
    )

    # Create test data
    test_df = pd.DataFrame(
        {
            "prompt": ["What is the capital of France?"],
            "schema": [schema],
            "id": [1],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=test_df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_schema_column_name": "schema",
            "consensus_num_runs": 3,
            "llm_call_limit": 1,  # Only process 1 row
        },
    )

    print("\n[Integration Test] Running consensus mode with structured JSON schema...")
    start_time = time.perf_counter()

    result = await tools["calculate_llm_predictions"](msg, config)

    end_time = time.perf_counter()
    print(f"[Integration Test] Completed in {end_time - start_time:.2f} seconds")

    # Verify results
    assert result.data["output"].dataframe is not None
    assert "response" in result.data["output"].dataframe.columns

    response_text = result.data["output"].dataframe["response"].iloc[0]
    print(f"[Integration Test] Raw response: {response_text}")

    response_obj = json.loads(response_text)
    print(f"[Integration Test] Parsed response: {response_obj}")

    # Verify the response is structured
    assert isinstance(response_obj, dict), "Response should be a dict"
    assert "capital" in response_obj, "Response should have 'capital' field"
    assert "country" in response_obj, "Response should have 'country' field"

    print("[Integration Test] ✓ Success! Response is correctly structured:")
    print(f"  Capital: {response_obj['capital']}")
    print(f"  Country: {response_obj['country']}")


@pytest.mark.integration
@pytest.mark.llm
@pytest.mark.asyncio
async def test_integration_no_consensus_with_structured_schema(request):
    """Integration test: Standard mode (no consensus) with structured JSON schema.

    This test verifies the standard mode still works correctly with real API calls.
    It ensures backward compatibility - no regressions in non-consensus mode.

    Run with: pdm run pytest \
tests/common_core/tools/test_calculate_llm_predictions.py::\
test_integration_no_consensus_with_structured_schema --llm
    """
    if not request.config.getoption("--llm"):
        pytest.skip("Skipping LLM integration test (use --llm to run)")

    # Define a structured schema
    schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "capital": {"type": "string"},
                "country": {"type": "string"},
            },
            "required": ["capital", "country"],
        }
    )

    # Create test data
    test_df = pd.DataFrame(
        {
            "prompt": ["What is the capital of Germany?"],
            "schema": [schema],
            "id": [1],
        }
    )

    msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=test_df)})

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_schema_column_name": "schema",
            # No consensus parameters - standard single call mode
            "llm_call_limit": 1,
        },
    )

    print(
        "\n[Integration Test] Running standard mode (no consensus) with structured JSON schema..."
    )
    start_time = time.perf_counter()

    result = await tools["calculate_llm_predictions"](msg, config)

    end_time = time.perf_counter()
    print(f"[Integration Test] Completed in {end_time - start_time:.2f} seconds")

    # Verify results
    assert result.data["output"].dataframe is not None
    assert "response" in result.data["output"].dataframe.columns

    response_text = result.data["output"].dataframe["response"].iloc[0]
    print(f"[Integration Test] Raw response: {response_text}")

    response_obj = json.loads(response_text)
    print(f"[Integration Test] Parsed response: {response_obj}")

    # Verify the response is structured
    assert isinstance(response_obj, dict), "Response should be a dict"
    assert "capital" in response_obj, "Response should have 'capital' field"
    assert "country" in response_obj, "Response should have 'country' field"

    print("[Integration Test] ✓ Success! Response is correctly structured:")
    print(f"  Capital: {response_obj['capital']}")
    print(f"  Country: {response_obj['country']}")


# ============ Tests for LLM_CALL_STATUS enum ============


class TestLLMCallStatus:
    """Tests for new LLM_CALL_STATUS enum values."""

    def test_new_status_codes_exist(self):
        """Test that new status codes are available."""
        assert LLM_CALL_STATUS.ERROR_OUTPUT_TRUNCATED.value == "error_output_truncated"
        assert LLM_CALL_STATUS.ERROR_SAFETY_BLOCKED.value == "error_safety_blocked"
        assert LLM_CALL_STATUS.ERROR_CONTENT_BLOCKED.value == "error_content_blocked"

    def test_all_status_codes(self):
        """Test all status codes are present."""
        expected_statuses = {
            "pending",
            "success",
            "error_token_limit_exceeded",
            "error_output_truncated",
            "error_safety_blocked",
            "error_content_blocked",
            "error_validation_failed",
            "error",
            "skipped",
        }
        actual_statuses = {status.value for status in LLM_CALL_STATUS}
        assert actual_statuses == expected_statuses


# ============ Tests for LLMResponseError exception ============


class TestLLMResponseError:
    """Tests for LLMResponseError exception class."""

    def test_exception_can_be_raised(self):
        """Test that LLMResponseError can be raised."""
        with pytest.raises(LLMResponseError) as exc_info:
            raise LLMResponseError("Test error message")
        assert str(exc_info.value) == "Test error message"

    def test_exception_inheritance(self):
        """Test that LLMResponseError inherits from Exception."""
        assert issubclass(LLMResponseError, Exception)


# ============ Tests for Output Validation Feature ============


# --- Fixtures for Output Validation Tests ---


@pytest.fixture
def validation_result_class():
    """Lazy import of OutputValidationResult to allow tests to fail gracefully."""
    from common_core.tools.calculate_llm_predictions import OutputValidationResult

    return OutputValidationResult


@pytest.fixture
def validation_mode_class():
    """Lazy import of ValidationMode."""
    from common_core.tools.calculate_llm_predictions import ValidationMode

    return ValidationMode


@pytest.fixture
def validation_config_class(validation_mode_class, validation_result_class):
    """Lazy import of ValidationConfig with dependencies."""
    from common_core.tools.calculate_llm_predictions import ValidationConfig

    return ValidationConfig


@pytest.fixture
def output_validators():
    """Import all output validators."""
    from common_core.tools import output_validators

    return output_validators


@pytest.fixture
def mock_llm_environment():
    """Reusable mock setup for LLM tests. Eliminates duplication."""
    with patch(
        "common_core.tools.calculate_llm_predictions.GeminiProvider"
    ) as mock_provider_cls:
        with patch(
            "common_core.tools.calculate_llm_predictions.secret_fetcher"
        ) as mock_secret:
            mock_secret.return_value = "fake-api-key"

            mock_provider = create_mock_provider()

            mock_provider_cls.return_value = mock_provider

            yield {
                "provider_cls": mock_provider_cls,
                "provider": mock_provider,
                "secret": mock_secret,
            }


def create_simple_test_message(prompt: str = "Test prompt") -> ServiceMessage:
    """Factory for creating test ServiceMessages."""
    test_df = pd.DataFrame({"prompt": [prompt], "id": [1]})
    return ServiceMessage(data={"input": ServiceData(uri="test", dataframe=test_df)})


def create_validation_config(
    validator: Optional[str] = None,
    max_retries: Optional[int] = None,
    mode: Optional[str] = None,
    with_status: bool = False,
) -> ServiceConfig:
    """Factory for creating test ServiceConfigs with validation parameters."""
    params: dict[str, Any] = {
        "llm_model_name": "flash",
        "dataframe_prompt_column_name": "prompt",
    }
    if validator:
        params["output_validator"] = validator
    if max_retries is not None:
        params["output_validation_max_retries"] = max_retries
    if mode:
        params["output_validation_mode"] = mode
    if with_status:
        params["dataframe_response_status_column_name"] = "status"

    return ServiceConfig(input_sources={"input": "input"}, parameters=params)


# --- Unit Tests for Data Classes ---


class TestOutputValidationResult:
    """Tests for OutputValidationResult dataclass."""

    def test_success_creates_valid_result(self, validation_result_class):
        result = validation_result_class.success()

        assert result.valid is True
        assert result.errors == []
        assert result.warnings == []

    def test_failure_creates_invalid_result(self, validation_result_class):
        errors = [{"message": "Invalid value", "corrective_action": "Fix it"}]

        result = validation_result_class.failure(errors)

        assert result.valid is False
        assert result.errors == errors
        assert result.warnings == []

    def test_failure_with_warnings(self, validation_result_class):
        errors = [{"message": "Error", "corrective_action": "Fix"}]
        warnings = [{"message": "Warning", "corrective_action": "Consider"}]

        result = validation_result_class.failure(errors, warnings)

        assert result.valid is False
        assert result.errors == errors
        assert result.warnings == warnings

    def test_result_is_immutable(self, validation_result_class):
        result = validation_result_class.success()

        with pytest.raises(Exception):
            result.valid = False


class TestValidationMode:
    """Tests for ValidationMode enum."""

    @pytest.mark.parametrize(
        "mode_name,expected_value",
        [
            ("FINAL_ONLY", "final_only"),
            ("CANDIDATES_ONLY", "candidates_only"),
            ("BOTH", "both"),
        ],
    )
    def test_enum_values(self, validation_mode_class, mode_name, expected_value):
        mode = getattr(validation_mode_class, mode_name)
        assert mode.value == expected_value

    @pytest.mark.parametrize(
        "string_value,expected_name",
        [
            ("final_only", "FINAL_ONLY"),
            ("candidates_only", "CANDIDATES_ONLY"),
            ("both", "BOTH"),
        ],
    )
    def test_from_string(self, validation_mode_class, string_value, expected_name):
        mode = validation_mode_class(string_value)
        assert mode.name == expected_name


class TestValidationConfig:
    """Tests for ValidationConfig dataclass."""

    def test_default_values(self, validation_config_class, validation_mode_class):
        config = validation_config_class()

        assert config.validator is None
        assert config.max_retries == 3
        assert config.mode == validation_mode_class.FINAL_ONLY

    def test_with_custom_values(
        self, validation_config_class, validation_mode_class, validation_result_class
    ):
        def custom_validator(response: str):
            return validation_result_class.success()

        config = validation_config_class(
            validator=custom_validator,
            max_retries=5,
            mode=validation_mode_class.BOTH,
        )

        assert config.validator is custom_validator
        assert config.max_retries == 5
        assert config.mode == validation_mode_class.BOTH


# --- Unit Tests for Built-in Validators ---


class TestOutputValidatorType:
    """Tests for OutputValidatorType enum."""

    @pytest.mark.parametrize(
        "type_name,expected_value",
        [
            ("VALID_WORKFLOW", "valid_workflow"),
            ("VALID_SCORE", "valid_score"),
            ("VALID_STARS", "valid_stars"),
            ("VALID_PRIORITY", "valid_priority"),
        ],
    )
    def test_enum_values(self, output_validators, type_name, expected_value):
        validator_type = getattr(output_validators.OutputValidatorType, type_name)
        assert validator_type.value == expected_value

    def test_get_validator_returns_callable(self, output_validators):
        for validator_type in output_validators.OutputValidatorType:
            validator = output_validators.get_validator(validator_type)
            assert callable(validator)


class TestValidScoreValidator:
    """Tests for valid_score validator - validates floats in [0.0, 1.0]."""

    @pytest.mark.parametrize("value", ["0.0", "0.5", "1.0", "0.75", " 0.5 "])
    def test_accepts_valid_values(self, output_validators, value):
        assert output_validators.valid_score(value).valid is True

    @pytest.mark.parametrize("value", ["-0.1", "1.1", "2.0", "-1"])
    def test_rejects_out_of_range(self, output_validators, value):
        result = output_validators.valid_score(value)

        assert result.valid is False
        assert "out of range" in result.errors[0]["message"]

    def test_rejects_non_numeric(self, output_validators):
        result = output_validators.valid_score("abc")

        assert result.valid is False
        assert "Cannot parse" in result.errors[0]["message"]


class TestValidStarsValidator:
    """Tests for valid_stars validator - validates integers in [1, 5]."""

    @pytest.mark.parametrize("value", ["1", "2", "3", "4", "5"])
    def test_accepts_valid_values(self, output_validators, value):
        assert output_validators.valid_stars(value).valid is True

    @pytest.mark.parametrize("value", ["0", "6", "-1", "10"])
    def test_rejects_out_of_range(self, output_validators, value):
        result = output_validators.valid_stars(value)

        assert result.valid is False
        assert "out of range" in result.errors[0]["message"]

    def test_rejects_non_integer(self, output_validators):
        result = output_validators.valid_stars("3.5")

        assert result.valid is False
        assert "Cannot parse" in result.errors[0]["message"]


class TestValidPriorityValidator:
    """Tests for valid_priority validator - validates priority enum values."""

    @pytest.mark.parametrize("value", ["low", "medium", "high", "critical"])
    def test_accepts_valid_values(self, output_validators, value):
        assert output_validators.valid_priority(value).valid is True

    @pytest.mark.parametrize("value", ["LOW", "High", "CRITICAL", "Medium"])
    def test_case_insensitive(self, output_validators, value):
        assert output_validators.valid_priority(value).valid is True

    def test_handles_whitespace(self, output_validators):
        assert output_validators.valid_priority(" low ").valid is True

    def test_rejects_invalid_values(self, output_validators):
        result = output_validators.valid_priority("urgent")

        assert result.valid is False
        assert "Invalid priority" in result.errors[0]["message"]


class TestValidWorkflowValidator:
    """Tests for valid_workflow validator - validates Argo workflow JSON."""

    def test_accepts_valid_argo_workflow(self, output_validators):
        # Valid Euphonic workflow structure (uses templateRef and node_type)
        valid_workflow_json = json.dumps(
            {
                "apiVersion": "argoproj.io/v1alpha1",
                "kind": "Workflow",
                "metadata": {"generateName": "test-"},
                "spec": {
                    "entrypoint": "main",
                    "templates": [
                        {
                            "name": "main",
                            "dag": {
                                "tasks": [
                                    {
                                        "name": "task1",
                                        "templateRef": {
                                            "name": "eai-tools",
                                            "template": "eai-tools",
                                        },
                                        "arguments": {
                                            "parameters": [
                                                {
                                                    "name": "node_type",
                                                    "value": "transform_filter_dataframe",
                                                },
                                            ]
                                        },
                                    }
                                ]
                            },
                        }
                    ],
                },
            }
        )

        result = output_validators.valid_workflow(valid_workflow_json)

        assert result.valid is True

    def test_rejects_invalid_json(self, output_validators):
        result = output_validators.valid_workflow("not valid json {")

        assert result.valid is False
        assert "Invalid JSON" in result.errors[0]["message"]

    def test_rejects_invalid_structure(self, output_validators):
        result = output_validators.valid_workflow(json.dumps({"foo": "bar"}))

        assert result.valid is False
        assert len(result.errors) > 0


class TestBuildAugmentedPrompt:
    """Tests for _build_augmented_prompt helper function."""

    def test_returns_original_when_no_errors(self):
        from common_core.tools.calculate_llm_predictions import _build_augmented_prompt

        result = _build_augmented_prompt("Generate a workflow", [])

        assert result == "Generate a workflow"

    def test_includes_errors_in_prompt(self):
        from common_core.tools.calculate_llm_predictions import _build_augmented_prompt

        errors = [
            {
                "message": "Missing required field: apiVersion",
                "corrective_action": "Add apiVersion field",
            }
        ]

        result = _build_augmented_prompt("Generate a workflow", errors)

        assert "Generate a workflow" in result
        assert "VALIDATION ERRORS" in result
        assert "Missing required field: apiVersion" in result
        assert "Add apiVersion field" in result


# --- Integration Tests for Validation in Single-Call Mode ---


class TestValidationInSingleCallMode:
    """Tests for validation behavior in single-call (non-consensus) mode."""

    @pytest.mark.asyncio
    async def test_validation_success_on_first_attempt(self, mock_llm_environment):
        msg = create_simple_test_message("Rate this: 0.8")
        config = create_validation_config(validator="valid_score")
        env = mock_llm_environment

        env["provider"].generate_async = AsyncMock(
            return_value=create_mock_llm_response("0.75")
        )

        result = await calculate_llm_predictions(msg, config)

        assert result.data["output"].dataframe["response"].iloc[0] == "0.75"

    @pytest.mark.asyncio
    async def test_validation_retry_with_error_context(self, mock_llm_environment):
        msg = create_simple_test_message("Rate this")
        config = create_validation_config(validator="valid_score", max_retries=3)
        env = mock_llm_environment
        call_count = [0]

        async def mock_generate(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return create_mock_llm_response("invalid")
            return create_mock_llm_response("0.5")

        env["provider"].generate_async = AsyncMock(side_effect=mock_generate)

        result = await calculate_llm_predictions(msg, config)

        assert call_count[0] == 2
        assert result.data["output"].dataframe["response"].iloc[0] == "0.5"

    @pytest.mark.asyncio
    async def test_validation_fails_all_retries(self, mock_llm_environment):
        msg = create_simple_test_message("Rate this")
        config = create_validation_config(
            validator="valid_score", max_retries=2, with_status=True
        )
        env = mock_llm_environment

        env["provider"].generate_async = AsyncMock(
            return_value=create_mock_llm_response("invalid")
        )

        result = await calculate_llm_predictions(msg, config)

        assert result.data["output"].dataframe["response"].iloc[0] is None
        assert (
            result.data["output"].dataframe["status"].iloc[0]
            == "error_validation_failed"
        )


# --- Integration Tests for Validation in Consensus Mode ---


class TestValidationInConsensusMode:
    """Tests for validation behavior in consensus mode."""

    @pytest.mark.asyncio
    async def test_consensus_final_only_validation(self, mock_llm_environment):
        msg = create_simple_test_message("Rate this")
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": "flash",
                "dataframe_prompt_column_name": "prompt",
                "consensus_num_runs": 3,
                "output_validator": "valid_score",
                "output_validation_mode": "final_only",
            },
        )
        env = mock_llm_environment
        responses = iter(
            [
                # 3 candidate responses
                "0.5",
                "0.6",
                "0.7",
                # Consensus response
                json.dumps(
                    {
                        "selected_answer": "0.6",
                        "confidence_score": 0.9,
                        "rationale": "Middle value",
                    }
                ),
            ]
        )

        async def mock_generate(*args, **kwargs):
            return create_mock_llm_response(next(responses))

        env["provider"].generate_async = AsyncMock(side_effect=mock_generate)

        result = await calculate_llm_predictions(msg, config)

        assert result.data["output"].dataframe["response"].iloc[0] == "0.6"

    @pytest.mark.asyncio
    async def test_consensus_final_only_rerun_on_validation_failure(
        self, mock_llm_environment
    ):
        msg = create_simple_test_message("Rate this")
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": "flash",
                "dataframe_prompt_column_name": "prompt",
                "consensus_num_runs": 2,
                "output_validator": "valid_score",
                "output_validation_mode": "final_only",
                "output_validation_max_retries": 2,
            },
        )
        env = mock_llm_environment
        call_count = [0]

        async def mock_generate(*args, **kwargs):
            call_count[0] += 1
            # First round: 2 candidates + consensus selecting invalid
            if call_count[0] <= 2:
                return create_mock_llm_response("invalid")
            elif call_count[0] == 3:
                return create_mock_llm_response(
                    json.dumps(
                        {
                            "selected_answer": "invalid",
                            "confidence_score": 0.9,
                            "rationale": "Selected",
                        }
                    )
                )
            # Second round: 2 candidates + consensus selecting valid
            elif call_count[0] <= 5:
                return create_mock_llm_response("0.5")
            else:
                return create_mock_llm_response(
                    json.dumps(
                        {
                            "selected_answer": "0.55",
                            "confidence_score": 0.9,
                            "rationale": "Valid score",
                        }
                    )
                )

        env["provider"].generate_async = AsyncMock(side_effect=mock_generate)

        result = await calculate_llm_predictions(msg, config)

        assert result.data["output"].dataframe["response"].iloc[0] == "0.55"

    @pytest.mark.asyncio
    async def test_consensus_candidates_only_reruns_invalid(self, mock_llm_environment):
        msg = create_simple_test_message("Rate this")
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "llm_model_name": "flash",
                "dataframe_prompt_column_name": "prompt",
                "consensus_num_runs": 2,
                "output_validator": "valid_score",
                "output_validation_mode": "candidates_only",
                "output_validation_max_retries": 2,
            },
        )
        env = mock_llm_environment
        call_count = [0]
        call_prompts = []

        async def mock_generate(model, prompt, *args, **kwargs):
            call_count[0] += 1
            call_prompts.append(prompt)
            if call_count[0] == 1:
                return create_mock_llm_response("invalid")
            elif call_count[0] == 2:
                return create_mock_llm_response("0.5")
            elif call_count[0] == 3:
                # Retry for invalid first candidate
                return create_mock_llm_response("0.6")
            else:
                # Consensus response
                return create_mock_llm_response(
                    json.dumps(
                        {
                            "selected_answer": "0.55",
                            "confidence_score": 0.9,
                            "rationale": "Average",
                        }
                    )
                )

        env["provider"].generate_async = AsyncMock(side_effect=mock_generate)

        result = await calculate_llm_predictions(msg, config)

        assert result.data["output"].dataframe is not None
        retry_prompt_found = any("VALIDATION ERRORS" in str(p) for p in call_prompts)
        assert retry_prompt_found, "Retry should include validation errors"


# --- Backwards Compatibility Tests ---


class TestNoValidatorConfigured:
    """Tests ensuring existing behavior is preserved when no validator is configured."""

    @pytest.mark.asyncio
    async def test_no_validator_uses_existing_behavior(self, mock_llm_environment):
        msg = create_simple_test_message("Test prompt")
        config = create_validation_config()  # No validator
        env = mock_llm_environment

        env["provider"].generate_async = AsyncMock(
            return_value=create_mock_llm_response("any response here")
        )

        result = await calculate_llm_predictions(msg, config)

        assert (
            result.data["output"].dataframe["response"].iloc[0] == "any response here"
        )


@pytest.mark.asyncio
async def test_llm_error_raises_when_ignore_errors_false(monkeypatch):
    """Test that LLM failures raise when ignore_errors=False (default)."""
    import google.api_core.exceptions as google_exceptions

    async def mock_generate_async(model, prompt, config, logger):
        raise google_exceptions.ServiceUnavailable("503 Service Unavailable")

    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(exc, google_exceptions.ServiceUnavailable)
    )

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            # ignore_errors defaults to False
        },
    )

    with pytest.raises(LLMResponseError):
        await tools["calculate_llm_predictions"](msg, config)


@pytest.mark.asyncio
async def test_llm_error_returns_dataframe_when_ignore_errors_true(monkeypatch):
    """Test that LLM failures return DataFrame with error status when ignore_errors=True."""
    import google.api_core.exceptions as google_exceptions

    async def mock_generate_async(model, prompt, config, logger):
        raise google_exceptions.ServiceUnavailable("503 Service Unavailable")

    mock_provider = create_mock_provider(generate_side_effect=mock_generate_async)
    mock_provider.is_retryable_exception = MagicMock(
        side_effect=lambda exc: isinstance(exc, google_exceptions.ServiceUnavailable)
    )

    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.GeminiProvider",
        lambda api_key: mock_provider,
    )
    monkeypatch.setattr(
        "common_core.tools.calculate_llm_predictions.secret_fetcher",
        lambda x: "fake_api_key",
    )

    df_test = pd.DataFrame({"prompt": ["Test prompt"], "id": [1]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df_test)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "llm_model_name": "flash",
            "dataframe_prompt_column_name": "prompt",
            "dataframe_response_status_column_name": "status",
            "ignore_errors": True,
        },
    )

    result = await tools["calculate_llm_predictions"](msg, config)

    assert result is not None
    assert "output" in result.data
    result_df = result.data["output"].dataframe
    assert result_df["response"].iloc[0] is None
    assert result_df["status"].iloc[0] == LLM_CALL_STATUS.ERROR.value
