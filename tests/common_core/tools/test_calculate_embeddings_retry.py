"""Unit tests for the tenacity retry around ``provider.embed_async``.

Hermetic -- no Vertex, no Postgres. Patches ``GeminiProvider`` so we
control what gets raised and observe how many attempts happen.

Verifies three behaviors that the retry config promises:

* a transient (retryable) failure followed by success → completes
  on the retry, no exception bubbles out.
* a permanent (non-retryable) failure → raised immediately, no
  retry, no wasted budget.
* persistent retryable failures → exhausts the retry budget
  (3 attempts) and re-raises.

The retry policy is configured in
``common_core.tools.calculate_embeddings``; tests don't import the
policy directly but observe its effect through call counts.
"""

# standard library
import asyncio
from typing import Iterator
from unittest.mock import AsyncMock, MagicMock

# third party
import pandas as pd
import pytest

# local
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.tools import calculate_embeddings as ce_mod
from common_core.tools.calculate_embeddings import calculate_embeddings


class _RetryableError(Exception):
    """Stand-in for a Vertex 503 / 429 / 5xx -- whatever
    ``provider.is_retryable_exception`` would classify as transient."""


class _PermanentError(Exception):
    """Stand-in for a 4xx -- bad request / auth -- never retryable."""


def _mock_provider(
    embed_side_effects: list, retryable_types: tuple = (_RetryableError,)
):
    """Build a fake GeminiProvider with controllable ``embed_async``.

    ``embed_side_effects`` is consumed one item per ``embed_async``
    call: an Exception instance is raised, anything else is returned.

    ``is_retryable_exception`` matches by isinstance against
    ``retryable_types`` -- mirrors the real provider's HTTP-status-
    aware allow-list without dragging the SDK in.
    """
    call_count = {"n": 0}
    side_iter: Iterator = iter(embed_side_effects)

    async def _embed_async(*args, **kwargs):
        call_count["n"] += 1
        try:
            nxt = next(side_iter)
        except StopIteration:
            raise AssertionError(
                "embed_async called more times than side effects provided"
            )
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    provider = MagicMock()
    provider.embed_async = AsyncMock(side_effect=_embed_async)

    def _is_retryable(exc):
        return isinstance(exc, retryable_types)

    provider.is_retryable_exception = _is_retryable
    return provider, call_count


@pytest.fixture(autouse=True)
def _force_local_secret_mode(monkeypatch):
    """Disable retries for tenacity sleep delays by making waits near-zero.

    Tenacity normally sleeps 1-10s between attempts (exponential
    backoff). For unit tests we don't want to actually wait that long
    just to exercise retry semantics. Patching ``asyncio.sleep`` is
    the cheapest way -- tenacity uses it under the hood for async
    retries.
    """
    real_sleep = asyncio.sleep

    async def _no_sleep(seconds, *args, **kwargs):
        # Always sleep ~0 in tests; preserves cooperativeness without
        # paying real wall-clock for backoff.
        return await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)


def _run_one_row(provider, monkeypatch) -> None:
    """Invoke ``calculate_embeddings`` once with the patched provider.

    Single-row input so we get exactly one batch -> one entry into
    the retry'd ``_embed_with_retry``. ``ignore_errors=False`` (the
    default) so failures propagate.
    """
    # Both GeminiProvider entry points in calculate_embeddings build
    # off the same module-level symbol -- patching the name where
    # it's used is enough.
    monkeypatch.setattr(ce_mod, "GeminiProvider", lambda *a, **kw: provider)

    df = pd.DataFrame({"text": ["hello"]})
    msg = ServiceMessage(
        data={"input": ServiceData(uri="t", dataframe=df)}, metadata={"global": {}}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_text_column_name": "text",
            "dataframe_embedding_column_name": "embedding",
            "batch_size": 1,
            "max_concurrent_requests": 1,
            "rate_limit_requests_per_minute": 6000,  # don't gate on the limiter
        },
    )
    asyncio.run(calculate_embeddings(msg=msg, config=config))


def test_retryable_then_success_completes_on_retry(monkeypatch):
    """One transient failure -> second attempt succeeds; no error escapes."""
    provider, call_count = _mock_provider([_RetryableError("503"), [[0.1] * 768]])
    _run_one_row(provider, monkeypatch)
    # Two embed_async calls: one failure, one success.
    assert call_count["n"] == 2


def test_non_retryable_failure_fails_fast(monkeypatch):
    """A 4xx-class error is not retried -- raised immediately."""
    provider, call_count = _mock_provider(
        [_PermanentError("400 bad request")],
        retryable_types=(_RetryableError,),
    )
    with pytest.raises(_PermanentError):
        _run_one_row(provider, monkeypatch)
    # Exactly one attempt -- no retry budget consumed.
    assert call_count["n"] == 1


def test_persistent_retryable_exhausts_budget_then_reraises(monkeypatch):
    """3 attempts (the configured ``stop_after_attempt``), then re-raise."""
    provider, call_count = _mock_provider(
        [
            _RetryableError("503"),
            _RetryableError("503"),
            _RetryableError("503"),
        ]
    )
    with pytest.raises(_RetryableError):
        _run_one_row(provider, monkeypatch)
    assert call_count["n"] == 3
