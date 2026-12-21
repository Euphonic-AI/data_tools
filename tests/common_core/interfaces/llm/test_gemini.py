"""Tests for GeminiProvider."""

import logging
import pytest
from unittest.mock import MagicMock, patch

from common_core.interfaces.llm.gemini import GeminiProvider
from common_core.interfaces.llm.types import LLMConfig, LLMResponse, TokenCountResult


@pytest.fixture
def test_logger():
    """Create a test logger."""
    return logging.getLogger("test")


@pytest.fixture
def llm_config():
    """Create a default LLM config."""
    return LLMConfig()


class TestGeminiProviderToLlmResponse:
    """Tests for GeminiProvider._to_llm_response method.

    Note: We use __new__ to bypass __init__ which creates a genai.Client.
    This lets us test _to_llm_response in isolation without a real API key.
    """

    def test_successful_response(self, test_logger):
        """Test converting a successful Gemini response."""
        provider = GeminiProvider.__new__(GeminiProvider)

        # Mock response with successful completion
        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = [MagicMock()]
        mock_response.candidates[0].finish_reason.name = "STOP"
        mock_response.text = "This is the response text"

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "success"
        assert result.text == "This is the response text"
        assert result.finish_reason == "STOP"
        assert result.is_success is True

    def test_blocked_prompt(self, test_logger):
        """Test handling blocked prompts."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = MagicMock()
        mock_response.prompt_feedback.block_reason = "SAFETY"

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error_content_blocked"
        assert result.text is None
        assert result.finish_reason == "SAFETY"
        assert result.is_success is False

    def test_no_candidates(self, test_logger):
        """Test handling responses with no candidates."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = None

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error"
        assert result.text is None
        assert result.is_success is False

    def test_empty_candidates_list(self, test_logger):
        """Test handling responses with empty candidates list."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = []

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error"
        assert result.text is None

    def test_safety_blocked_finish_reason(self, test_logger):
        """Test handling safety-blocked responses."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = [MagicMock()]
        mock_response.candidates[0].finish_reason.name = "SAFETY"

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error_safety_blocked"
        assert result.text is None
        assert result.finish_reason == "SAFETY"

    def test_max_tokens_finish_reason(self, test_logger):
        """Test handling truncated responses due to max tokens."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = [MagicMock()]
        mock_response.candidates[0].finish_reason.name = "MAX_TOKENS"

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error_output_truncated"
        assert result.text is None
        assert result.finish_reason == "MAX_TOKENS"

    @pytest.mark.parametrize(
        "finish_reason",
        ["RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE"],
    )
    def test_content_blocked_finish_reasons(self, test_logger, finish_reason):
        """Test handling various content blocking finish reasons."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = [MagicMock()]
        mock_response.candidates[0].finish_reason.name = finish_reason

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error_content_blocked"
        assert result.text is None
        assert result.finish_reason == finish_reason

    def test_empty_response_text(self, test_logger):
        """Test handling empty response text."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = [MagicMock()]
        mock_response.candidates[0].finish_reason.name = "STOP"
        mock_response.text = ""

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error"
        assert result.text is None

    def test_whitespace_only_response_text(self, test_logger):
        """Test handling whitespace-only response text."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = [MagicMock()]
        mock_response.candidates[0].finish_reason.name = "STOP"
        mock_response.text = "   \n\t  "

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error"
        assert result.text is None

    def test_text_extraction_error(self, test_logger):
        """Test handling errors during text extraction."""
        provider = GeminiProvider.__new__(GeminiProvider)

        mock_response = MagicMock()
        mock_response.prompt_feedback = None
        mock_response.candidates = [MagicMock()]
        mock_response.candidates[0].finish_reason.name = "STOP"
        # Make .text raise an exception
        type(mock_response).text = property(
            lambda self: (_ for _ in ()).throw(ValueError("No text"))
        )

        result = provider._to_llm_response(mock_response, test_logger)

        assert result.status == "error"
        assert result.text is None


class TestGeminiProviderIsRetryableException:
    """Tests for ``GeminiProvider.is_retryable_exception`` predicate.

    The predicate replaces the prior ``get_retryable_exceptions`` type
    tuple so the provider can apply an HTTP-status-code allow-list
    rather than retrying broad ``ClientError`` / ``ServerError`` base
    classes from the new ``google-genai`` SDK.

    Note: We use ``__new__`` to bypass ``__init__`` which creates a
    ``genai.Client``.
    """

    @staticmethod
    def _provider() -> GeminiProvider:
        return GeminiProvider.__new__(GeminiProvider)

    @staticmethod
    def _make_genai_error(cls: type[Exception], code: int, status: str) -> Exception:
        """Construct a ``google.genai.errors`` exception with the given code.

        Falls back to bypassing ``__init__`` if the SDK constructor
        signature ever changes — the assertions below only depend on
        the ``.code`` attribute being readable.
        """
        try:
            return cls(
                code,
                {"error": {"code": code, "message": "test", "status": status}},
            )
        except TypeError:
            instance = Exception.__new__(cls)
            instance.code = code  # type: ignore[attr-defined]
            return instance

    # ----- Legacy google.api_core types (always retryable) -----

    @pytest.mark.parametrize(
        "exc_cls",
        [
            "ResourceExhausted",
            "InternalServerError",
            "BadGateway",
            "ServiceUnavailable",
            "GatewayTimeout",
            "DeadlineExceeded",
            "TooManyRequests",
        ],
    )
    def test_legacy_google_api_core_types_are_retryable(self, exc_cls):
        """Each legacy ``google.api_core`` transient class must retry.

        These existed in the original implementation; verifying them
        here prevents accidental removal during future refactors.
        """
        from google.api_core import exceptions as google_exceptions

        provider = self._provider()
        cls = getattr(google_exceptions, exc_cls)
        # google.api_core exceptions take a message string.
        try:
            exc = cls("transient")
        except TypeError:
            exc = cls.__new__(cls)
        assert provider.is_retryable_exception(exc) is True

    # ----- google.genai ServerError: only 500/502/503/504 -----

    @pytest.mark.parametrize(
        "code,status",
        [
            (500, "INTERNAL"),
            (502, "BAD_GATEWAY"),
            (503, "UNAVAILABLE"),
            (504, "DEADLINE_EXCEEDED"),
        ],
    )
    def test_genai_server_error_transient_codes_are_retryable(self, code, status):
        """Regression: 5xx codes that indicate transient Google-side
        failures must be retried.

        Original bug: ``ServerError`` from the new ``google-genai`` SDK
        was not in the retryable tuple at all, so transient 503
        responses bubbled up immediately and broke production
        workflows during normal Gemini load spikes.
        """
        from google.genai import errors as genai_errors

        provider = self._provider()
        exc = self._make_genai_error(genai_errors.ServerError, code, status)
        assert provider.is_retryable_exception(exc) is True

    @pytest.mark.parametrize(
        "code,status",
        [
            (501, "NOT_IMPLEMENTED"),
            (505, "HTTP_VERSION_NOT_SUPPORTED"),
            (511, "NETWORK_AUTHENTICATION_REQUIRED"),
            (599, "UNKNOWN"),
        ],
    )
    def test_genai_server_error_permanent_codes_are_not_retryable(self, code, status):
        """5xx codes outside the transient allow-list must NOT be retried.

        Retrying 501 / 505 / 511 (and other 5xx variants) would mask
        permanent server-side configuration errors and add avoidable
        latency and load.
        """
        from google.genai import errors as genai_errors

        provider = self._provider()
        exc = self._make_genai_error(genai_errors.ServerError, code, status)
        assert provider.is_retryable_exception(exc) is False

    # ----- google.genai ClientError: only 429 -----

    def test_genai_client_error_429_is_retryable(self):
        """Regression: 429 ``RESOURCE_EXHAUSTED`` must be retried.

        This is the rate-limit signal Gemini returns under sustained
        load and is the most common transient failure in production.
        """
        from google.genai import errors as genai_errors

        provider = self._provider()
        exc = self._make_genai_error(
            genai_errors.ClientError, 429, "RESOURCE_EXHAUSTED"
        )
        assert provider.is_retryable_exception(exc) is True

    @pytest.mark.parametrize(
        "code,status",
        [
            (400, "INVALID_ARGUMENT"),
            (401, "UNAUTHENTICATED"),
            (403, "PERMISSION_DENIED"),
            (404, "NOT_FOUND"),
            (409, "ALREADY_EXISTS"),
            (422, "INVALID_ARGUMENT"),
        ],
    )
    def test_genai_client_error_other_4xx_are_not_retryable(self, code, status):
        """Permanent 4xx client errors must NOT be retried.

        Retrying 400/401/403/404 etc. would silently mask bugs in our
        prompt construction, credentials, or quota configuration —
        bugs that should fail loudly on the first call.
        """
        from google.genai import errors as genai_errors

        provider = self._provider()
        exc = self._make_genai_error(genai_errors.ClientError, code, status)
        assert provider.is_retryable_exception(exc) is False

    # ----- Other exceptions: never retried -----

    def test_unrelated_exception_is_not_retryable(self):
        """Generic exceptions must not trigger retries by default."""
        provider = self._provider()
        assert provider.is_retryable_exception(ValueError("nope")) is False
        assert provider.is_retryable_exception(RuntimeError("nope")) is False

    def test_genai_api_error_base_alone_is_not_retryable(self):
        """Regression: a bare ``APIError`` (neither Client nor Server)
        must NOT be retried.

        ``APIError`` is the common base of ``ClientError`` and
        ``ServerError``. The retry decision should be made on the
        concrete subclass + HTTP code, never the base class alone.
        """
        from google.genai import errors as genai_errors

        provider = self._provider()
        exc = self._make_genai_error(genai_errors.APIError, 599, "UNKNOWN")
        assert provider.is_retryable_exception(exc) is False


class TestLLMResponseDataClass:
    """Tests for LLMResponse dataclass."""

    def test_success_status(self):
        """Test is_success property with success status."""
        response = LLMResponse(text="Hello", status="success")
        assert response.is_success is True

    def test_error_status(self):
        """Test is_success property with error status."""
        response = LLMResponse(text=None, status="error")
        assert response.is_success is False

    def test_error_content_blocked_status(self):
        """Test is_success property with content blocked status."""
        response = LLMResponse(
            text=None, status="error_content_blocked", finish_reason="SAFETY"
        )
        assert response.is_success is False

    def test_immutability(self):
        """Test that LLMResponse is immutable (frozen dataclass)."""
        response = LLMResponse(text="Hello", status="success")
        with pytest.raises(Exception):  # FrozenInstanceError
            response.text = "Modified"


class TestLLMConfig:
    """Tests for LLMConfig dataclass."""

    def test_default_values(self):
        """Test default values."""
        config = LLMConfig()
        assert config.temperature == 0.0
        assert config.response_mime_type == "application/json"
        assert config.response_schema is None
        assert config.max_output_tokens is None

    def test_custom_values(self):
        """Test custom values."""
        schema = {"type": "object"}
        config = LLMConfig(
            temperature=0.7,
            response_mime_type="text/plain",
            response_schema=schema,
            max_output_tokens=1000,
        )
        assert config.temperature == 0.7
        assert config.response_mime_type == "text/plain"
        assert config.response_schema == schema
        assert config.max_output_tokens == 1000


class TestTokenCountResult:
    """Tests for TokenCountResult dataclass."""

    def test_creation(self):
        """Test creating TokenCountResult."""
        result = TokenCountResult(total_tokens=100)
        assert result.total_tokens == 100

    def test_immutability(self):
        """Test that TokenCountResult is immutable (frozen dataclass)."""
        result = TokenCountResult(total_tokens=100)
        with pytest.raises(Exception):  # FrozenInstanceError
            result.total_tokens = 200


class TestGeminiProviderInit:
    """Tests for GeminiProvider.__init__ dispatch between API-key and Vertex modes."""

    def test_api_key_mode_builds_single_client(self):
        """API-key mode has exactly one logical region at the global endpoint.

        ``vertexai=False`` is passed explicitly so the SDK can't silently
        flip into Vertex Express when ``GOOGLE_GENAI_USE_VERTEXAI=true``
        is in the process env (set by the ADK agent).
        """
        with patch("common_core.interfaces.llm.gemini.genai.Client") as mock_client_cls:
            mock_client_cls.return_value = MagicMock()
            provider = GeminiProvider(api_key="test-key")
            provider._rotator.client_for("api-key")

        mock_client_cls.assert_called_once_with(vertexai=False, api_key="test-key")
        assert provider._rotator.regions == ["api-key"]

    def test_vertex_mode_builds_one_client_per_region(self):
        """Vertex mode pins one lazily-built client per configured region."""
        with patch("common_core.interfaces.llm.gemini.genai.Client") as mock_client_cls:
            mock_client_cls.return_value = MagicMock()
            regions = ["us-central1", "us-east5", "europe-west4"]
            provider = GeminiProvider(
                vertex_project="my-project", vertex_regions=regions
            )
            assert mock_client_cls.call_count == 0  # clients are lazy
            for region in regions:
                provider._rotator.client_for(region)

        assert mock_client_cls.call_count == 3
        for call, region in zip(mock_client_cls.call_args_list, regions):
            assert call.kwargs == {
                "vertexai": True,
                "project": "my-project",
                "location": region,
            }
        assert provider._rotator.regions == regions

    def test_vertex_express_mode_is_one_logical_region(self):
        """Express mode ignores per-region pinning at the SDK level, so N
        region entries would be N aliases of the same endpoint — it must
        collapse to a single logical region for failover to be honest."""
        with patch("common_core.interfaces.llm.gemini.genai.Client") as mock_client_cls:
            mock_client_cls.return_value = MagicMock()
            provider = GeminiProvider(
                vertex_api_key="vk", vertex_regions=["us-central1", "us-east5"]
            )

        assert provider._rotator.regions == ["vertex-express"]

    def test_rejects_both_modes(self):
        """Passing both api_key and vertex params is a configuration error."""
        with pytest.raises(ValueError, match="exactly one of"):
            GeminiProvider(
                api_key="k", vertex_project="p", vertex_regions=["us-central1"]
            )

    def test_rejects_neither_mode(self):
        """Passing no configuration at all is a configuration error."""
        with pytest.raises(ValueError, match="exactly one of"):
            GeminiProvider()

    def test_rejects_all_three_modes(self):
        """Passing all three auth knobs is a configuration error."""
        with pytest.raises(ValueError, match="exactly one of"):
            GeminiProvider(
                api_key="k",
                vertex_project="p",
                vertex_regions=["us-central1"],
                vertex_api_key="vk",
            )

    def test_rejects_empty_vertex_regions(self):
        """Vertex mode with an empty region list is a configuration error."""
        with pytest.raises(ValueError, match="vertex_regions must be"):
            GeminiProvider(vertex_project="p", vertex_regions=[])

    def test_rejects_vertex_api_key_with_empty_regions(self):
        """Vertex Express mode also requires a non-empty regions list."""
        with pytest.raises(ValueError, match="vertex_regions must be"):
            GeminiProvider(vertex_api_key="vk", vertex_regions=[])


class TestGeminiProviderRegionRoundRobin:
    """Round-robin region selection in Vertex mode (via the rotation core)."""

    def test_attempt_order_cycles_through_regions(self):
        """Successive calls start from successive regions (proactive rotation)."""
        with patch("common_core.interfaces.llm.gemini.genai.Client") as mock_client_cls:
            client_instances = [MagicMock(name=f"c{i}") for i in range(3)]
            mock_client_cls.side_effect = client_instances
            provider = GeminiProvider(
                vertex_project="p",
                vertex_regions=["us-central1", "us-east5", "europe-west4"],
            )

        first_regions = [provider._rotator.attempt_order()[0] for _ in range(7)]
        assert first_regions == [
            "us-central1",
            "us-east5",
            "europe-west4",
            "us-central1",
            "us-east5",
            "europe-west4",
            "us-central1",
        ]

    def test_api_key_mode_returns_same_client(self):
        """API-key mode (single client) always returns the same client."""
        with patch("common_core.interfaces.llm.gemini.genai.Client") as mock_client_cls:
            mock_client_cls.return_value = MagicMock()
            provider = GeminiProvider(api_key="k")
            (r1,) = provider._rotator.attempt_order()
            (r2,) = provider._rotator.attempt_order()
            c1 = provider._rotator.client_for(r1)
            c2 = provider._rotator.client_for(r2)
        assert c1 is c2
        assert r1 == r2 == "api-key"


class TestGeminiProviderReactiveFailover:
    """Reactive failover-on-429 within a single generate_async call."""

    @staticmethod
    def _mock_success_response():
        response = MagicMock()
        response.prompt_feedback = None
        response.candidates = [MagicMock()]
        response.candidates[0].finish_reason.name = "STOP"
        response.text = "answer"
        return response

    @staticmethod
    def _make_429():
        from google.genai import errors as genai_errors

        return genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "quota",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    @pytest.mark.asyncio
    async def test_429_fails_over_to_next_region(self, test_logger, llm_config):
        """A 429 in the first region retries the same request in the next."""
        from unittest.mock import AsyncMock

        with patch("common_core.interfaces.llm.gemini.genai.Client") as mock_client_cls:
            failing, healthy = MagicMock(name="failing"), MagicMock(name="healthy")
            failing.aio.models.generate_content = AsyncMock(
                side_effect=self._make_429()
            )
            healthy.aio.models.generate_content = AsyncMock(
                return_value=self._mock_success_response()
            )
            mock_client_cls.side_effect = [failing, healthy]
            provider = GeminiProvider(
                vertex_project="p", vertex_regions=["global", "asia-southeast1"]
            )
            # Clients build lazily inside the call, so stay in the patch.
            result = await provider.generate_async(
                "gemini-test", "hi", llm_config, test_logger
            )

        assert result.status == "success"
        assert result.text == "answer"
        failing.aio.models.generate_content.assert_awaited_once()
        healthy.aio.models.generate_content.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_429_in_all_regions_raises_last_error(self, test_logger, llm_config):
        """When every region 429s, the last 429 surfaces to the caller."""
        from unittest.mock import AsyncMock

        from google.genai import errors as genai_errors

        with patch("common_core.interfaces.llm.gemini.genai.Client") as mock_client_cls:
            clients = [MagicMock(name=f"c{i}") for i in range(2)]
            for client in clients:
                client.aio.models.generate_content = AsyncMock(
                    side_effect=self._make_429()
                )
            mock_client_cls.side_effect = clients
            provider = GeminiProvider(
                vertex_project="p", vertex_regions=["global", "asia-southeast1"]
            )
            # Clients build lazily inside the call, so stay in the patch.
            with pytest.raises(genai_errors.ClientError):
                await provider.generate_async(
                    "gemini-test", "hi", llm_config, test_logger
                )
        for client in clients:
            client.aio.models.generate_content.assert_awaited_once()
