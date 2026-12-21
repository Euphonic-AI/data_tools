"""Google Gemini implementation of LLMProvider."""

from logging import Logger
from typing import Any, cast

from google import genai
from google.genai import types

from common_core.interfaces.llm.region_rotation import (
    RegionRotator,
    is_transient_llm_error,
)
from common_core.interfaces.llm.types import LLMConfig, LLMResponse, TokenCountResult
from common_core.interfaces.llm.provider import LLMProvider


class GeminiProvider(LLMProvider):
    """Google Gemini implementation of LLMProvider.

    Encapsulates all google-genai SDK usage. When Google deprecates
    this SDK, only this file needs to change.

    Supports three modes:
      * **Public API-key mode** — calls the global ``generativelanguage.googleapis.com``
        endpoint with an API key. Constructed via ``GeminiProvider(api_key=...)``.
      * **Vertex AI ADC mode** — calls regional ``{region}-aiplatform.googleapis.com``
        endpoints using Application Default Credentials. Constructed via
        ``GeminiProvider(vertex_project=..., vertex_regions=[...])``. Production
        default. Calls round-robin across regions proactively AND fail over
        to the next region reactively on transient 429/5xx errors;
        a region that 404s (model not served there) sleeps for that model
        for a while instead of being retried every call.
      * **Vertex AI Express mode** — calls regional Vertex AI endpoints using
        an API key restricted to ``roles/aiplatform.user``. Constructed via
        ``GeminiProvider(vertex_api_key=..., vertex_regions=[...])``. Same
        vector space as ADC mode without the ADC plumbing — used by CI and
        any env that doesn't have ADC set up.
    """

    def __init__(
        self,
        api_key: str | None = None,
        vertex_project: str | None = None,
        vertex_regions: list[str] | None = None,
        vertex_api_key: str | None = None,
    ):
        """Initialize provider in one of three auth modes.

        Exactly one mode must be selected:
          * **Public API-key mode.** Pass ``api_key`` only. Calls the public
            ``generativelanguage.googleapis.com`` endpoint with an API key.
          * **Vertex ADC mode.** Pass ``vertex_project`` + a non-empty
            ``vertex_regions`` list. Calls regional Vertex AI endpoints using
            Application Default Credentials. Production default.
          * **Vertex Express mode.** Pass ``vertex_api_key`` + a non-empty
            ``vertex_regions`` list. Calls Vertex AI endpoints with an API
            key restricted to ``roles/aiplatform.user`` -- the same vector
            space as ADC mode without the ADC plumbing. Used by CI and any
            env that doesn't have ADC set up.

        Args:
            api_key: Public Gemini API key.
            vertex_project: GCP project ID for ADC mode.
            vertex_regions: Vertex AI regions to round-robin across (both
                Vertex modes).
            vertex_api_key: Vertex-scoped API key for Express mode.

        Raises:
            ValueError: If zero or multiple modes are configured, or if
                ``vertex_regions`` is empty for either Vertex mode.
        """
        modes_set = sum(bool(x) for x in (api_key, vertex_project, vertex_api_key))
        if modes_set != 1:
            raise ValueError(
                "GeminiProvider: exactly one of api_key, vertex_project, "
                "vertex_api_key must be set."
            )

        # All region selection and failover state lives in the shared
        # rotation core; this class contributes only the
        # per-auth-mode client factory.
        self._rotator: RegionRotator

        if vertex_api_key:
            if not vertex_regions:
                raise ValueError(
                    "GeminiProvider: vertex_regions must be a non-empty list "
                    "when using vertex_api_key (Vertex Express mode)."
                )
            # SDK rejects ``location=`` alongside ``api_key=`` with
            # "Project/location and API key are mutually exclusive": Vertex
            # Express mode uses Google's global routing regardless of the
            # regions list, so every "region" client would hit the same
            # endpoint. Model that honestly as ONE logical region — N
            # aliases of the same endpoint would make failover retry the
            # identical call N times and let one 404 sleep them all.
            # ``vertex_regions`` stays required so the constructor contract
            # is uniform with ADC mode.
            self._rotator = RegionRotator(
                ["vertex-express"],
                lambda region: genai.Client(vertexai=True, api_key=vertex_api_key),
            )
        elif api_key:
            self._rotator = RegionRotator(
                ["api-key"],
                lambda region: genai.Client(vertexai=False, api_key=api_key),
            )
        else:
            if not vertex_regions:
                raise ValueError(
                    "GeminiProvider: vertex_regions must be a non-empty list."
                )
            self._rotator = RegionRotator(
                list(vertex_regions),
                lambda region: genai.Client(
                    vertexai=True, project=vertex_project, location=region
                ),
            )

    async def generate_async(
        self,
        model: str,
        prompt: str,
        config: LLMConfig,
        logger: Logger,
    ) -> LLMResponse:
        """Generate content using Gemini.

        Args:
            model: The model identifier (e.g., "gemini-2.5-flash")
            prompt: The input prompt
            config: Generation configuration
            logger: Logger instance for debugging

        Returns:
            LLMResponse with unified status handling
        """
        gen_config = types.GenerateContentConfig(
            temperature=config.temperature,
            response_mime_type=config.response_mime_type,
            response_schema=config.response_schema,
            max_output_tokens=config.max_output_tokens,
        )

        response = await self._rotator.run_async(
            lambda client: client.aio.models.generate_content(
                model=model,
                contents=prompt,
                config=gen_config,
            ),
            model=model,
            logger=logger,
        )

        return self._to_llm_response(response, logger)

    async def embed_async(
        self,
        model: str,
        texts: list[str],
        output_dimensionality: int = 768,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Generate embeddings for a batch of texts using Gemini.

        Args:
            model: The embedding model identifier (e.g., "gemini-embedding-001").
            texts: Batch of strings to embed. Vertex's embed endpoint accepts
                up to 250 inputs per call.
            output_dimensionality: Matryoshka truncation target. Default 768 —
                gives most of full-3072's recall at a fraction of the storage.
            task_type: Embedding task type. Use ``RETRIEVAL_DOCUMENT`` for the
                indexed corpus and ``RETRIEVAL_QUERY`` for the query at lookup
                time — these are asymmetric and mixing them costs recall.

        Returns:
            List of embedding vectors, one per input text in the same order.
        """
        config = types.EmbedContentConfig(
            output_dimensionality=output_dimensionality,
            task_type=task_type,
        )
        # ``contents`` accepts ``list[str]`` at runtime but the SDK's stubs
        # type it as a wide union that doesn't quite include the plain list
        # form -- cast through ``Any`` to bypass the false negative.
        response = await self._rotator.run_async(
            lambda client: client.aio.models.embed_content(
                model=model,
                contents=cast(Any, texts),
                config=config,
            ),
            model=model,
        )
        # SDK returns a list of ContentEmbedding objects with a .values field
        # typed as ``list[float] | None`` for SDK forward-compat, but in
        # practice a successful Vertex embed_content response always has
        # ``values`` populated -- per Google's API spec
        # (https://ai.google.dev/api/embeddings#ContentEmbedding) the field
        # is the embedding vector and is the entire point of the response.
        # A None here is a real anomaly (truncation, server-side hiccup) so
        # raise rather than silently returning ``[]`` and embedding junk.
        embeddings = response.embeddings or []
        out: list[list[float]] = []
        for i, e in enumerate(embeddings):
            if e.values is None:
                raise RuntimeError(
                    f"embed_content returned a ContentEmbedding with values=None "
                    f"at index {i} (model={model}). Surfacing as an error -- the "
                    f"Gemini embedding API normally guarantees a populated values "
                    f"field on success."
                )
            out.append(list(e.values))
        return out

    async def count_tokens_async(
        self,
        model: str,
        prompt: str,
    ) -> TokenCountResult:
        """Count tokens using Gemini.

        Args:
            model: The model identifier
            prompt: The input to count tokens for

        Returns:
            TokenCountResult with total_tokens
        """
        result = await self._rotator.run_async(
            lambda client: client.aio.models.count_tokens(
                model=model,
                contents=prompt,
            ),
            model=model,
        )
        return TokenCountResult(total_tokens=result.total_tokens or 0)

    def is_retryable_exception(self, exc: BaseException) -> bool:
        """Return True if the exception represents a transient failure.

        Delegates to the shared rotation-core policy
        (``region_rotation.is_transient_llm_error``) so callers that
        layer their own retries (tenacity predicates in the embedding
        and prediction tools) can't drift from the failover policy the
        provider applies internally. See that function for the exact
        HTTP-status-code allow-list rationale.
        """
        return is_transient_llm_error(exc)

    def _to_llm_response(self, response: Any, logger: Logger) -> LLMResponse:
        """Convert Gemini response to our LLMResponse.

        Validates the response and maps Gemini-specific statuses to our
        unified LLMResponse format.

        Args:
            response: Raw response from Gemini API
            logger: Logger for warning messages

        Returns:
            LLMResponse with appropriate status
        """
        # Check for blocked prompt
        if response.prompt_feedback and response.prompt_feedback.block_reason:
            logger.warning(f"Prompt blocked: {response.prompt_feedback.block_reason}")
            return LLMResponse(
                text=None,
                status="error_content_blocked",
                finish_reason=str(response.prompt_feedback.block_reason),
            )

        # Check if candidates exist
        candidates = getattr(response, "candidates", None)
        if not candidates:
            logger.warning("No candidates in response")
            return LLMResponse(text=None, status="error")

        candidate = candidates[0]
        finish_reason = getattr(
            candidate.finish_reason, "name", str(candidate.finish_reason)
        )

        # Check finish reason for safety blocking
        if finish_reason == "SAFETY":
            logger.warning("Response blocked by safety filter")
            return LLMResponse(
                text=None, status="error_safety_blocked", finish_reason=finish_reason
            )

        # Check finish reason for truncation
        if finish_reason == "MAX_TOKENS":
            logger.warning("Response truncated due to max tokens")
            return LLMResponse(
                text=None, status="error_output_truncated", finish_reason=finish_reason
            )

        # Check finish reason for content blocking
        if finish_reason in (
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "LANGUAGE",
        ):
            logger.warning(f"Response blocked: {finish_reason}")
            return LLMResponse(
                text=None, status="error_content_blocked", finish_reason=finish_reason
            )

        # Extract text
        try:
            text = response.text
        except (ValueError, AttributeError) as e:
            logger.warning(f"Failed to extract response text: {e}")
            return LLMResponse(text=None, status="error")

        # Check for empty response
        if not text or not text.strip():
            logger.warning("Empty response received")
            return LLMResponse(text=None, status="error")

        return LLMResponse(text=text, status="success", finish_reason=finish_reason)
