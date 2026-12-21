"""Generate vector embeddings for a DataFrame text column via Gemini / Vertex.

Companion to ``calculate_llm_predictions`` -- same auth, same provider, same
concurrency/rate-limit knobs, different Google API endpoint
(``models.embed_content`` instead of ``models.generate_content``).

Used by:
    * ``scripts/data/embed_data_map.py`` (indexing the knowledge_store.data_map corpus)
    * ``common_core.tools.find_relevant_data_objects`` (embedding the user
      query at lookup time)
"""

# standard libraries
import asyncio
import os
from logging import Logger

# third-party libraries
import pandas as pd
from aiolimiter import AsyncLimiter
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

# local libraries
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.global_config.settings import get_settings_value
from common_core.interfaces.llm.gemini import GeminiProvider
from common_core.tools.tool_decorator import define_tool
from common_core.tools.tool_utilities import (
    check_column_name,
    get_logger,
    secret_fetcher,
)


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_text_column_name"],
    optional_parameters=[
        "embedding_model_name",
        "dataframe_embedding_column_name",
        "dataframe_status_column_name",
        "output_dimensionality",
        "task_type",
        "batch_size",
        "max_concurrent_requests",
        "rate_limit_requests_per_minute",
        "ignore_errors",
    ],
    category="calculate",
    display_name="Calculate Embeddings",
    parameter_types={
        "dataframe_text_column_name": "str",
        "embedding_model_name": "str",
        "dataframe_embedding_column_name": "str",
        "dataframe_status_column_name": "str",
        "output_dimensionality": "int",
        "task_type": "str",
        "batch_size": "int",
        "max_concurrent_requests": "int",
        "rate_limit_requests_per_minute": "int",
        "ignore_errors": "bool",
    },
    parameter_enums={
        # task_type tells Gemini which downstream operation the embedding is
        # for; the model emits a vector tuned for that operation. The full
        # set comes from Google's Gemini embedding API spec
        # (https://ai.google.dev/api/embeddings#TaskType) -- exposing every
        # value (not just the two we use today) so future callers don't have
        # to round-trip a code change to pick a different mode. See the
        # docstring below for the per-value semantics + when to choose each.
        "task_type": [
            "RETRIEVAL_DOCUMENT",
            "RETRIEVAL_QUERY",
            "SEMANTIC_SIMILARITY",
            "CLASSIFICATION",
            "CLUSTERING",
            "QUESTION_ANSWERING",
            "FACT_VERIFICATION",
            "CODE_RETRIEVAL_QUERY",
        ],
    },
    internal=True,
)
async def calculate_embeddings(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_embeddings"),
) -> ServiceMessage:
    r"""Generate Gemini embeddings for the text in one DataFrame column.

    ## Function Description
    For each row in the input DataFrame, embeds the text in the column named
    by ``dataframe_text_column_name`` and stores the resulting ``list[float]``
    in the column named by ``dataframe_embedding_column_name`` (default
    ``"embedding"``). Vertex AI's embed endpoint accepts batched input; rows
    are sent in batches of ``batch_size`` (default 250, Vertex's per-call max)
    with up to ``max_concurrent_requests`` batches in flight at once, throttled
    to ``rate_limit_requests_per_minute``.

    Auth follows the same path as ``calculate_llm_predictions``: Vertex AI by
    default (``LLM_USE_VERTEX=true``), falling back to API-key mode when set
    to false.

    ### Required Input Sources:
    - **input**: DataFrame with the text column to embed.

    ### Required Parameters:
    - **dataframe_text_column_name**: Column containing the text to embed.

    ### Optional Parameters:
    - **embedding_model_name**: Model id. Default ``"gemini-embedding-001"``.
    - **dataframe_embedding_column_name**: Output column. Default ``"embedding"``.
    - **dataframe_status_column_name**: When set, populates a status column
      with ``"success"`` or an error tag per row. Useful for ``ignore_errors``
      mode.
    - **output_dimensionality**: Matryoshka-truncated output size. Default
      ``768``. The full ``gemini-embedding-001`` is 3072 dims; 768 retains
      most of the retrieval quality at a quarter of the storage and ANN time.
    - **task_type**: Tells Gemini which downstream operation the embedding
      is for. The model produces a vector specialized for that operation, so
      picking the right type measurably improves quality vs. using a generic
      embedding. Default ``"RETRIEVAL_DOCUMENT"``. Supported values (from
      Google's Gemini embedding API spec):

        * ``RETRIEVAL_DOCUMENT`` -- text being indexed for later retrieval
          (i.e. the corpus side of a search index). Default for this tool.
        * ``RETRIEVAL_QUERY`` -- a user query being matched against a
          ``RETRIEVAL_DOCUMENT`` corpus. Asymmetric to the document type;
          mixing the two (e.g. embedding queries as DOCUMENT) costs
          measurable recall. Use this at lookup time.
        * ``SEMANTIC_SIMILARITY`` -- generic symmetric similarity between
          two short texts (e.g. paraphrase detection, deduplication). Use
          when both sides of the comparison are the same kind of object.
        * ``CLASSIFICATION`` -- feeding the embedding into a downstream
          classifier (logistic regression, MLP, etc.). Tuned to make class
          boundaries linearly separable in the embedding space.
        * ``CLUSTERING`` -- feeding the embedding into a clustering
          algorithm (k-means, HDBSCAN). Tuned for tight in-cluster cohesion.
        * ``QUESTION_ANSWERING`` -- embedding a question for retrieval over
          an answer-shaped corpus. Distinct from ``RETRIEVAL_QUERY`` because
          QA passages have different semantic structure than general docs.
        * ``FACT_VERIFICATION`` -- embedding a claim to retrieve supporting
          or refuting evidence.
        * ``CODE_RETRIEVAL_QUERY`` -- embedding a natural-language query
          against a code corpus. Tuned for the cross-modal NL ↔ code gap.

      The full set is exposed (not just the two we use) so callers can pick
      the right one without a code change. For the ``data_map`` corpus we
      use ``RETRIEVAL_DOCUMENT`` at index time and ``RETRIEVAL_QUERY`` at
      lookup time.
    - **batch_size**: Texts per Vertex call (max 250). Default ``250``.
    - **max_concurrent_requests**: In-flight batches. Default ``10``.
    - **rate_limit_requests_per_minute**: Hard ceiling on calls. Default ``1000``.
    - **ignore_errors**: If True, record the error in the status column
      instead of raising. Default ``False``.

    ### Returns:
        ServiceMessage with a DataFrame in ``output`` containing the input
        columns plus the embedding column (and optionally the status column).

    ## Node Usage Example:
    ```json
    {
        "input_sources": {"input": "build-rows.output"},
        "parameters": {
            "dataframe_text_column_name": "passage",
            "dataframe_embedding_column_name": "embedding",
            "output_dimensionality": 768,
            "task_type": "RETRIEVAL_DOCUMENT"
        }
    }
    ```
    """
    # Resolve the model name. The "lite"/"flash" aliases that calculate_llm_predictions
    # supports do not apply here -- pass the full embedding model id directly.
    model_name = config.parameters.get("embedding_model_name", "gemini-embedding-001")
    output_dim: int = config.parameters.get("output_dimensionality", 768)
    task_type: str = config.parameters.get("task_type", "RETRIEVAL_DOCUMENT")
    batch_size: int = config.parameters.get("batch_size", 250)
    max_concurrent: int = config.parameters.get("max_concurrent_requests", 10)
    rate_limit_rpm: int = config.parameters.get("rate_limit_requests_per_minute", 1000)
    ignore_errors: bool = config.parameters.get("ignore_errors", False)

    # Parameter validation. AsyncLimiter(0, ...) raises at construction; catch
    # that and similar bad inputs up front with a clear message.
    if rate_limit_rpm <= 0:
        raise ValueError(
            f"rate_limit_requests_per_minute must be > 0, got {rate_limit_rpm}."
        )
    if max_concurrent <= 0:
        raise ValueError(f"max_concurrent_requests must be > 0, got {max_concurrent}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}.")

    text_col: str = config.parameters["dataframe_text_column_name"]
    df: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe.copy()
    output_col = check_column_name(
        df, config.parameters.get("dataframe_embedding_column_name", "embedding")
    )
    status_col_param = config.parameters.get("dataframe_status_column_name")
    status_col = check_column_name(df, status_col_param) if status_col_param else None

    # Empty input is a valid no-op.
    df[output_col] = None
    if status_col:
        df[status_col] = None
    if len(df) == 0:
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )

    # Provider construction mirrors calculate_llm_predictions, with one
    # addition: when LLM_USE_VERTEX=true AND VERTEX_API_KEY is set in env,
    # we use Vertex Express mode (API-key auth against the Vertex endpoint)
    # instead of ADC. This is what CI uses -- the org's VERTEX_API_KEY is
    # scoped to roles/aiplatform.user and the public Gemini API rejects it.
    provider: GeminiProvider
    if get_settings_value("llm_use_vertex"):
        vertex_regions = get_settings_value("llm_vertex_regions")
        if not vertex_regions:
            raise ValueError("LLM_USE_VERTEX=true but LLM_VERTEX_REGIONS is empty.")
        vertex_api_key = os.getenv("VERTEX_API_KEY")
        if vertex_api_key:
            logger.info(
                f"Gemini provider: Vertex Express mode (API key), "
                f"regions={vertex_regions}"
            )
            provider = GeminiProvider(
                vertex_api_key=vertex_api_key,
                vertex_regions=vertex_regions,
            )
        else:
            vertex_project = get_settings_value("google_project")
            if not vertex_project:
                raise ValueError(
                    "LLM_USE_VERTEX=true but neither VERTEX_API_KEY nor "
                    "GOOGLE_PROJECT is set. Set one of them, or opt out via "
                    "LLM_USE_VERTEX=false."
                )
            logger.info(
                f"Gemini provider: Vertex AI ADC mode, project={vertex_project}, "
                f"regions={vertex_regions}"
            )
            provider = GeminiProvider(
                vertex_project=vertex_project,
                vertex_regions=vertex_regions,
            )
    else:
        api_key = await asyncio.to_thread(
            secret_fetcher, get_settings_value("llm_api_key_name")
        )
        if not api_key:
            raise ValueError("LLM_API_KEY not found in secrets.")
        logger.info("Gemini provider: API-key mode (global endpoint)")
        provider = GeminiProvider(api_key=api_key)

    sem = asyncio.Semaphore(max_concurrent)
    limiter = AsyncLimiter(rate_limit_rpm, 60)

    # Build the list of (df_position, text) pairs to actually embed. NaN /
    # None / empty-string cells are excluded -- we don't want to send the
    # literal "nan" or "" to Vertex and pollute retrieval with junk vectors.
    # Skipped rows get embedding=None + status="error_empty_input".
    df_pos_and_text: list[tuple[int, str]] = []
    skipped_positions: list[int] = []
    for pos, raw in enumerate(df[text_col].tolist()):
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            skipped_positions.append(pos)
            continue
        s = str(raw)
        if not s.strip():
            skipped_positions.append(pos)
            continue
        df_pos_and_text.append((pos, s))

    if status_col:
        for pos in skipped_positions:
            df.at[df.index[pos], status_col] = "error_empty_input"

    # Retry transient Vertex / genai-SDK failures (503s, rate-limit, 5xx).
    # ``provider.is_retryable_exception`` does HTTP-status-aware
    # allow-listing so 4xx ("bad request") errors fail fast instead of
    # consuming our retry budget. Mirrors the pattern in
    # ``calculate_llm_predictions`` and ``make_http_request``. Permanent
    # failures (bad input, auth) propagate to ``embed_batch`` immediately
    # and either raise or get logged-and-skipped per ``ignore_errors``.
    #
    # Both ``sem`` (concurrency gate) and ``limiter`` (RPM gate) are
    # acquired INSIDE the retried function so each retry attempt
    # re-acquires both. Acquiring outside the retry would:
    #  * hold the rate-limit token across exponential backoff sleeps,
    #    letting a retried batch count only once against the configured
    #    RPM and risking a thundering-herd overshoot on the next wave.
    #  * hold the concurrency slot across backoff sleeps, so during a
    #    partial upstream outage every in-flight batch parks on its
    #    sleep holding a slot -- effective concurrency collapses to
    #    zero until backoffs clear, just when we'd want other batches
    #    to keep making progress.
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception(provider.is_retryable_exception),
        reraise=True,
    )
    async def _embed_with_retry(batch_texts: list[str]) -> list[list[float]]:
        async with sem, limiter:
            return await provider.embed_async(
                model=model_name,
                texts=batch_texts,
                output_dimensionality=output_dim,
                task_type=task_type,
            )

    async def embed_batch(
        batch_positions: list[int],
        batch_texts: list[str],
    ) -> tuple[list[int], list]:
        try:
            vectors = await _embed_with_retry(batch_texts)
            return (batch_positions, vectors)
        except Exception as e:  # pylint: disable=broad-except
            if not ignore_errors:
                raise
            logger.warning(
                f"embed batch of {len(batch_texts)} rows failed: "
                f"{type(e).__name__}: {e}"
            )
            return (batch_positions, [None] * len(batch_texts))

    tasks = []
    for start in range(0, len(df_pos_and_text), batch_size):
        end = start + batch_size
        chunk = df_pos_and_text[start:end]
        tasks.append(embed_batch([p for p, _ in chunk], [t for _, t in chunk]))

    # ``return_exceptions=True`` so one transient Vertex 5xx in strict mode
    # doesn't tear down every other in-flight batch. We re-raise the first
    # exception below after the rest have settled.
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)
    first_exc: BaseException | None = None
    for raw in raw_results:
        if isinstance(raw, BaseException):
            first_exc = first_exc or raw
            continue
        batch_positions, vectors = raw
        for pos, vec in zip(batch_positions, vectors):
            df.at[df.index[pos], output_col] = vec
            if status_col:
                df.at[df.index[pos], status_col] = (
                    "success" if vec is not None else "error"
                )
    if first_exc is not None:
        # Strict mode: at least one batch raised after the gather completed
        # waiting on the others. Surface the first exception so callers see
        # the real cause.
        raise first_exc

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=df)},
    )
