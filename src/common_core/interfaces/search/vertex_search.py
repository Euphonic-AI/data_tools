"""Vertex AI Search retrieval client for Discovery Engine."""

from dataclasses import dataclass, field
from logging import Logger, getLogger
from typing import Optional

from google.cloud import discoveryengine_v1 as discoveryengine  # type: ignore[attr-defined]


@dataclass(frozen=True)
class SearchResult:
    """A single search result with content and metadata."""

    document_id: str
    content: str
    relevance_score: float
    metadata: dict[str, str] = field(default_factory=dict)


def _extract_content(document: discoveryengine.Document) -> str:
    """Extract readable content from a Discovery Engine document.

    Tries extractive answers first, then snippets, then raw content.
    """
    # Try derived_struct_data for extractive answers and snippets
    derived = document.derived_struct_data
    if derived:
        # Extractive answers (preferred - most relevant excerpts)
        extractive_answers = derived.get("extractive_answers", [])
        if extractive_answers:
            return "\n\n".join(
                a.get("content", "") for a in extractive_answers if a.get("content")
            )

        # Snippets (fallback)
        snippets = derived.get("snippets", [])
        if snippets:
            return "\n\n".join(
                s.get("snippet", "") for s in snippets if s.get("snippet")
            )

    # Fall back to raw document content
    if document.content and document.content.raw_bytes:
        return document.content.raw_bytes.decode("utf-8", errors="replace")

    return ""


def _extract_relevance_score(
    result: discoveryengine.SearchResponse.SearchResult,
) -> float:
    """Extract the best available relevance score from a search result.

    Tries rank_signals.semantic_similarity_score first (normalized 0-1),
    then falls back to model_scores if available.
    """
    if result.rank_signals:
        score = result.rank_signals.semantic_similarity_score
        if score is not None:
            return score
    if result.model_scores:
        for _model_name, score_list in result.model_scores.items():
            if score_list.values:
                return score_list.values[0]
    return 0.0


def _extract_metadata(document: discoveryengine.Document) -> dict[str, str]:
    """Extract struct_data metadata fields from a Discovery Engine document."""
    metadata = {}
    if document.struct_data:
        for key, value in document.struct_data.items():
            metadata[key] = str(value)
    return metadata


def search_datastore(
    serving_config: str,
    query: str,
    max_results: int = 5,
    logger: Optional[Logger] = None,
) -> list[SearchResult]:
    """Search a Vertex AI Search datastore and return relevant snippets.

    Args:
        serving_config: Full resource path to the serving config.
        query: The search query.
        max_results: Maximum number of results to return.
        logger: Optional logger for debug/error output.

    Returns:
        List of SearchResult with content snippets. Returns empty list on failure.
    """
    if logger is None:
        logger = getLogger(__name__)

    try:
        client = discoveryengine.SearchServiceClient()

        request = discoveryengine.SearchRequest(
            serving_config=serving_config,
            query=query,
            page_size=max_results,
            content_search_spec=discoveryengine.SearchRequest.ContentSearchSpec(
                snippet_spec=discoveryengine.SearchRequest.ContentSearchSpec.SnippetSpec(
                    return_snippet=True,
                ),
                extractive_content_spec=discoveryengine.SearchRequest.ContentSearchSpec.ExtractiveContentSpec(
                    max_extractive_answer_count=1,
                ),
            ),
        )

        response = client.search(request)

        results = []
        for result in response.results:
            doc = result.document
            content = _extract_content(doc)
            if content:
                results.append(
                    SearchResult(
                        document_id=doc.id,
                        content=content,
                        relevance_score=_extract_relevance_score(result),
                        metadata=_extract_metadata(doc),
                    )
                )

        logger.debug(
            f"Vertex AI Search returned {len(results)} results for query: {query[:100]}"
        )
        return results

    except Exception as e:
        logger.warning(f"Vertex AI Search failed: {e}")
        return []
